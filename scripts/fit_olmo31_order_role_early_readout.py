"""Write the source-selected earlier role direction through its true downstream Jacobian."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_order_role_depth as depth
from scripts import eval_olmo31_order_role_balanced_transport as evaluation
from scripts.ifeval_run import sha, write_json

study, REPORT, WORK = depth.study, depth.REPORT.parent, depth.WORK.parent
LOCK = REPORT / "early_readout_protocol.json"
ROLE = "early_teacher_role"
OUT = REPORT / f"{ROLE}_candidate.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    study_plan = study.freeze()
    depth_plan = depth.freeze()
    layer_result = depth.REPORT / "layer_pairs.json"
    selected = study.leases.pinned(layer_result)
    layer = selected["selected_from_source"]["return"]
    refs = (Path(__file__), layer_result, Path(selected["axes"]), Path(depth_plan["source"]),
            depth.LOCK, study.LOCK, evaluation.LOCK)
    plan = {"pins": {str(p): sha(p) for p in refs}, "batch": 4, "layer": layer, "source": depth_plan["source"],
            "base": study_plan["models"]["fixed_masked"], "axes": selected["axes"], "scan_penalty": 3.,
            "ridge": .035, "target_margin": .25, "matrix_budgets": [.005, .015, .03, .045, .06],
            "scope": "One analytical Jacobian capture on the balanced source. The source-fold-selected earlier "
                     "teacher axis stays fixed. Solve a regularized linear inverse for the output side with "
                     "scan preservation. Re-evaluate the actual BF16 rank-one update on all source anchors, "
                     "choose the best no-loss source dose, then evaluate the frozen checkpoint. No blind "
                     "cases supply gradients, constraints, or model selection."}
    write_json(LOCK, plan)
    return plan


def inputs_for(model, cases):
    width = max(len(q["input_ids"]) for q in cases)
    missing = [width - len(q["input_ids"]) for q in cases]
    ids = [[model.config.pad_token_id] * size + q["input_ids"] for size, q in zip(missing, cases, strict=True)]
    mask = [[0] * size + [1] * len(q["input_ids"]) for size, q in zip(missing, cases, strict=True)]
    inputs = torch.tensor(ids, device=model.device)
    attention = torch.tensor(mask, device=model.device)
    positions = attention.cumsum(1) - 1
    positions.masked_fill_(attention == 0, 1)
    return {"input_ids": inputs, "attention_mask": attention, "position_ids": positions, "use_cache": False}


def jacobian_batch(model, rows, layer, axis):
    delta = torch.zeros((len(rows), model.config.hidden_size), device=model.device, requires_grad=True)

    def apply(_, args, projected):
        loading = torch.nn.functional.linear(args[0].float(), axis[None]).detach()
        return (projected.float() + loading * delta[:, None]).bfloat16()

    hook = layer.register_forward_hook(apply)
    try:
        logits = model(**inputs_for(model, rows), logits_to_keep=1).logits[:, -1, :].float()
    finally:
        hook.remove()
    top = logits.argmax(1)
    want = torch.tensor([q["choice_ids"][q["mode"] == "scan"] for q in rows], device=model.device)
    indices = torch.arange(len(rows), device=model.device)
    safe = logits.detach().clone()
    safe[indices, want] = -torch.inf
    foil = safe.argmax(1)
    margin = logits[indices, want] - logits[indices, foil]
    derivative = torch.autograd.grad(margin.sum(), delta)[0]
    return top.detach().tolist(), margin.detach().double(), derivative.detach().double()


def solve_writeback(grad, margin, modes, spec):
    role_index = torch.tensor([mode == "index" for mode in modes], device=grad.device)
    need = (spec["target_margin"] - margin).clamp_min(0)
    desired = torch.where(role_index, need, torch.zeros_like(need))
    weight = torch.where(role_index, 1., spec["scan_penalty"]).sqrt()
    operator = weight[:, None] * grad
    target = weight * desired
    gram = operator @ operator.T
    ridge = gram.diag().mean() * spec["ridge"]
    coeff = torch.linalg.solve(gram + ridge * torch.eye(len(gram), device=grad.device, dtype=grad.dtype), target)
    return operator.T @ coeff, role_index


@torch.inference_mode()
def native_rows(model, cases, batch, stops):
    result = []
    for i in range(0, len(cases), batch):
        actions, _ = depth.native.probe(model, cases[i:i + batch], stops)
        result.extend(actions)
    return result


@torch.inference_mode()
def physical_test(model, rows, down, axis, output, native, all_stops, plan):
    weight = down.weight.detach().clone()
    base = weight.float()
    direction = output.float()[:, None] * axis
    direction *= base.norm() / direction.norm()
    trials, winning = [], None
    try:
        for ratio in plan["matrix_budgets"]:
            proposed = (base + ratio * direction).bfloat16()
            down.weight.copy_(proposed)
            actual = native_rows(model, rows, plan["batch"], all_stops)
            edit = float((proposed.float() - base).norm() / base.norm())
            new = [v["id"] for u, v in zip(native, actual, strict=True) if v["strict_choice"] and not u["strict_choice"]]
            lost = [u["id"] for u, v in zip(native, actual, strict=True) if u["strict_choice"] and not v["strict_choice"]]
            record = {"budget": ratio, "relative_F": edit, "gains": new, "losses": lost,
                      "index": sum(q["strict_choice"] for q in actual if q["mode"] == "index"),
                      "scan": sum(q["strict_choice"] for q in actual if q["mode"] == "scan")}
            trials.append(record)
            if new and not lost:
                score = (len(new), -edit)
                if winning is None or score > winning[0]:
                    winning = score, proposed.cpu(), record
            print("native", round(edit, 6), record["index"], record["scan"], len(new), len(lost), flush=True)
    finally:
        down.weight.copy_(weight)
    return trials, winning


def fit_readout(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    spec, plan = freeze(), study.freeze()
    cases = study.READ(Path(spec["source"]))
    cached = study.leases.pinned(depth.fit.capture.capture_path("fixed_masked"))
    if [q["id"] for q in cases] != [q["id"] for q in cached["rows"]]:
        raise ValueError("Source identities differ from the baseline capture")
    refs = [LOCK, depth.fit.capture.capture_path("fixed_masked")]
    with np.load(spec["axes"], allow_pickle=False) as bank:
        selected = torch.from_numpy(bank[f"{spec['layer']}_return"]).float()
        selected = selected / selected.norm()
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(plan, "fixed_masked", device)
        model.requires_grad_(False)
        down = model.model.layers[spec["layer"]].mlp.down_proj
        axis = selected.to(device)
        gradients, margins, observed = [], [], []
        with olmo_layer_rope(model):
            for i in range(0, len(cases), spec["batch"]):
                run = cases[i:i + spec["batch"]]
                pred, margin, grad = jacobian_batch(model, run, down, axis)
                observed.extend(pred)
                margins.append(margin)
                gradients.append(grad)
            grad, margin = torch.cat(gradients), torch.cat(margins)
            agreement = sum(p == q["native"] for p, q in zip(observed, cached["rows"], strict=True))
            print("analytical/native source agreement", agreement, "of", len(observed), flush=True)
            output, role = solve_writeback(grad, margin, [q["mode"] for q in cases], spec)
            first_order = (grad @ output).abs()
            trials, chosen = physical_test(model, cases, down, axis, output, cached["rows"], plan["stops"], spec)
        outcome = {"role": ROLE, "gpu": gpu, "layer": spec["layer"], "agreement": agreement, "trials": trials,
                   "median_gradient_response": {"index": float(first_order[role].median()),
                                                "scan": float(first_order[~role].median())},
                   "source_positions": len(cases), "input_tokens_per_sweep": sum(len(q["input_ids"]) for q in cases),
                   "forward_sweeps": 1 + len(trials), "jacobian_rows": len(cases), "eligible": chosen is not None}
        if chosen is not None:
            outcome["selected"] = chosen[2]
            tensor = f"model.layers.{spec['layer']}.mlp.down_proj.weight"
            outcome["model"] = depth.fit.old.gate.prior.export(spec["base"], tensor, chosen[1], (WORK / ROLE).resolve())
    outcome["pins"] = {str(p): sha(p) for p in refs}
    write_json(OUT, outcome)
    return outcome


@torch.inference_mode()
def evaluate(panels, gpu):
    spec, plan, physical = evaluation.freeze(), study.freeze(), study.leases.pinned(OUT)
    if not physical["eligible"]:
        raise ValueError("The earlier writeback did not pass both native source-role obligations")
    configured = plan | {"models": plan["models"] | {ROLE: physical["model"]}}
    refs = (OUT, LOCK, evaluation.LOCK, study.LOCK)
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(configured, ROLE, device)
        for panel in panels:
            path = evaluation.path(ROLE, panel)
            if path.exists():
                study.leases.pinned(path)
                continue
            rows, cases = evaluation.collect_panel(model, tok, panel, plan["stops"], spec)
            write_json(path, {"pins": {str(p): sha(p) for p in (*refs, cases)}, "panel": panel,
                              "role": ROLE, "gpu": gpu, "results": rows})
            print(ROLE, panel, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "fit", "evaluate"))
    cli.add_argument("--panels", nargs="+", choices=evaluation.PANELS, default=["source"])
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    if options.action == "freeze":
        freeze()
    elif options.action == "fit":
        fit_readout(options.gpu)
    else:
        evaluate(options.panels, options.gpu)
