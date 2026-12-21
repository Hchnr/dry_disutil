"""Allocate anchor interpolation by student-observed input groups, without extra parameters."""

import argparse
import fcntl
import hashlib
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch
from torch.nn import functional as F

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_think_panel_students as reference
from scripts import olmo3_align_think_blend_vocab as earlier

panel, closed = earlier.base.panel, earlier.base.closed
io, trial, native = reference.io, reference.trial, reference.native
REPORT = panel.REPORT / "groupwise_endpoint_fusion"
WORK = panel.WORK / "groupwise_endpoint_fusion"
LOCK = REPORT / "protocol.json"
WIDTH = 128
PENALTY = 4.0
TRUST = 0.0125
ROLES = ("groupwise", "uniform_same_dose")
MODULES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def priority(row):
    return hashlib.sha256(f"20261220/olmo3/input-groups/{row['id']}".encode()).hexdigest()


def calibration_positions(prompt_count, trajectory_count):
    # Include early template decisions and distributed positions through the original continuation.
    from numpy import linspace
    positions = sorted(set(range(prompt_count-1, prompt_count+7)) |
                       {int(x) for x in linspace(prompt_count+7, trajectory_count-1, 33)})
    check = [x for i, x in enumerate(positions) if i % 5 == 4]
    train = [x for i, x in enumerate(positions) if i % 5 != 4]
    return train, check


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        for path, digest in p["pins"].items():
            io.verify(path, digest)
        return p
    primary = panel.freeze()
    code = closed.freeze(primary)
    anchor = reference.freeze()["roles"]["anchor"]
    start_receipt = earlier.REPORT / "interpolate_75.json"
    start = trial.read(start_receipt)
    io.verify(earlier.LOCK, start["protocol_sha256"])
    math_archive = reference.WORK / "anchor_math.json"
    code_archive = earlier.WORK / "interpolate_75_code.json"
    io.verify(math_archive, trial.read(reference.REPORT / "anchor.json")["domains"]["math"]["raw_sha256"])
    io.verify(code_archive, trial.read(earlier.REPORT / "interpolate_75_scores.json")["scores"]["code"]["raw_sha256"])
    rows = []
    for domain, available, archive in (("math", primary["rows"]["math"], math_archive), ("code", code["rows"], code_archive)):
        generated = {r["id"]: r for r in trial.read(archive)["rows"]}
        cases = sorted((r for r in available if generated[r["id"]]["strict"] and len(generated[r["id"]]["tokens"]) >= 32),
                       key=priority)[:4]
        if len(cases) != 4:
            raise ValueError(f"Not enough observed positive trajectories in {domain}")
        for case in cases:
            prompt = case["input_ids"]
            words = generated[case["id"]]["tokens"]
            sample, check = calibration_positions(len(prompt), len(prompt) + len(words))
            rows.append({"id": case["id"], "domain": domain, "prompt": prompt, "history": words,
                         "sample_positions": sample, "check_positions": check})
    pins = (Path(__file__), earlier.LOCK, start_receipt, panel.LOCK, closed.LOCK, reference.LOCK,
            math_archive, code_archive, Path("src/drydistill/olmo_decode.py"))
    plan = {"pins": {str(p): io.sha(p) for p in pins}, "parameters": primary["params"], "start": start["model"],
            "anchor": anchor, "rows": rows, "modules": MODULES, "group_width": WIDTH, "code_penalty": PENALTY,
            "matrix_relative_cap": TRUST, "recipe": "At each native progressive student layer, record the actual "
            "inputs of six projections. Choose one convex anchor fraction for every contiguous input group. Solve "
            "the full block Gram objective to approach raw anchor response on chosen math inputs and keep starting "
            "response on code inputs. Equalize per-domain scale by the original local response energy. Global matrix "
            "dose clipped against physical BF16 weight norm; same schedule in flat interpolation as control. No "
            "teacher forward, no gradient, no extra parameters or runtime state. Evaluate old exposed items only, "
            "split calibrated from unfitted items. No reading or choice from the previous reserved panel."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def input_points(plan, device):
    def point(kind, domain):
        seq = [(i, j) for i, row in enumerate(plan["rows"]) if row["domain"] == domain for j in row[kind]]
        a = torch.tensor(seq, device=device)
        return a[:, 0], a[:, 1]
    return {family: {d: point(family, d) for d in ("math", "code")} for family in ("sample_positions", "check_positions")}


def grams(x, w, delta):
    groups = w.shape[1] // WIDTH
    grouped_delta = delta.view(w.shape[0], groups, WIDTH).permute(1, 2, 0).contiguous()
    features = x.reshape(len(x), groups, WIDTH).transpose(0, 1).contiguous()
    effects = torch.bmm(features, grouped_delta).flatten(1)
    energy = F.linear(x, w).square().sum().clamp_min(1e-6)
    return (effects @ effects.T) / energy


def choose(g_a, g_c):
    system = g_a + PENALTY*g_c
    diagonal = torch.diag(system).mean().clamp_min(1e-9) * 0.01
    system = system + diagonal * torch.eye(len(system), device=system.device)
    endpoint = g_a.sum(dim=-1)
    top = torch.linalg.eigvalsh(system)[-1].clamp_min(1e-8)
    x = torch.zeros_like(endpoint)
    momentum = x
    for k in range(64):
        update = (momentum - (system @ momentum - endpoint) / top).clamp(0, 1)
        momentum = update + (k / (k + 3)) * (update - x)
        x = update
    return x


@torch.inference_mode()
def fit(plan, device):
    model, _ = native.load_model(plan["start"], device)
    anchor_path = Path(plan["anchor"]["path"]) / "model.safetensors"
    io.verify(anchor_path, plan["anchor"]["shards"][anchor_path.name])
    points = input_points(plan, device)
    measure, changed = {}, {}

    def hook(name, anchor):
        def update(module, args):
            if name in measure:
                raise ValueError(f"Module unexpectedly visited twice: {name}")
            w = module.weight.detach().float()
            a = anchor.get_tensor(name).to(device=device, dtype=torch.float32)
            delta = a - w
            state = args[0]
            x_math, x_code = [state[points["sample_positions"][d]].float() for d in ("math", "code")]
            coeff = choose(grams(x_math, w, delta), grams(x_code, w, delta)).repeat_interleave(WIDTH)
            change = delta * coeff
            before = w.norm()
            fraction = (TRUST * before / change.norm().clamp_min(1e-8)).clamp(max=1)
            new = (w + change * fraction).bfloat16()
            check_a, check_c = [state[points["check_positions"][d]] for d in ("math", "code")]
            goal = F.linear(check_a, a.bfloat16()).float()
            old = F.linear(check_a, module.weight).float()
            improved = F.linear(check_a, new).float()
            seen = F.linear(check_c, module.weight).float()
            changed_code = F.linear(check_c, new).float()
            measure[name] = {"actual_weight_delta": float((new.float()-w).norm()), "weight_before_norm": float(before),
                             "poly_blocks": int(len(coeff) // WIDTH), "selected_scale_min_median_max":
                                 torch.quantile((coeff * fraction)[::WIDTH], coeff.new_tensor([0, .5, 1])).tolist(),
                             "math_anchor_residual_before": float((goal-old).norm()),
                             "math_anchor_residual_after": float((goal-improved).norm()),
                             "code_output_drift_relative": float((seen-changed_code).norm()/seen.norm().clamp_min(1e-6)),
                             "code_held_positions": len(check_c), "math_held_positions": len(check_a)}
            module.weight.copy_(new)
            changed[name] = module.weight.detach().cpu()
        return update

    with safe_open(anchor_path, framework="pt", device="cpu") as anchor:
        handles = []
        try:
            for i, layer in enumerate(model.model.layers):
                for module in MODULES:
                    name = f"model.layers.{i}.{module}.weight"
                    handles.append(layer.get_submodule(module).register_forward_pre_hook(hook(name, anchor)))
            prompts = [x["prompt"] + x["history"] for x in plan["rows"]]
            ctx = (max(map(len,prompts)) + 127)//128*128
            with decoder_layer_rope():
                decoder = Decoder(model, batch=len(prompts), context=ctx, graph=False)
                decoder.prefill(prompts, list(range(len(prompts))))
        finally:
            for handle in handles:
                handle.remove()
    if len(measure) != 32*len(MODULES):
        raise ValueError("The full native layer schedule was not used")
    fit_record = {"protocol_sha256": io.sha(LOCK), "matrices": measure,
                  "actual_prompt_tokens": sum(len(x["prompt"]) for x in plan["rows"]),
                  "actual_archived_history_tokens": sum(len(x["history"]) for x in plan["rows"]),
                  "fitted_cases": [x["id"] for x in plan["rows"]]}
    io.write_json(REPORT / "fit.json", fit_record)
    print("progressive grouped column solve", len(measure), fit_record["actual_prompt_tokens"],
          fit_record["actual_archived_history_tokens"], flush=True)
    with patch.multiple(trial, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        trial.physical_copy("groupwise", plan["start"], changed, fit_record)


@torch.inference_mode()
def uniform(plan, device):
    start = plan["start"]
    anchor = plan["anchor"]
    initial = trial.read(REPORT / "fit.json")
    io.verify(LOCK, initial["protocol_sha256"])
    changed, measurement = {}, {}
    with ExitStack() as stack:
        refs = {}
        for r, spec in (("start", start), ("anchor", anchor)):
            opened = [stack.enter_context(safe_open(Path(spec["path"])/k, framework="pt", device="cpu")) for k in spec["shards"]]
            refs[r] = {k:v for v in opened for k in v.keys()}
        for name, target in initial["matrices"].items():
            s = refs["start"][name].get_tensor(name).to(device).float()
            a = refs["anchor"][name].get_tensor(name).to(device).float()
            delta = a - s
            desired = target["actual_weight_delta"]
            fraction = min(1, desired / max(float(delta.norm()), 1e-8))
            for _ in range(4):
                value = (s + fraction*delta).bfloat16()
                norm = float((value.float() - s).norm())
                if abs(norm - desired) <= max(0.01, 0.004 * desired) or norm == 0:
                    break
                fraction = min(1, fraction*desired/norm)
            changed[name] = value.cpu()
            measurement[name] = {"target": desired, "actual": norm, "flat_interpolation": fraction}
    details = {"protocol_sha256": io.sha(LOCK), "matrices": measurement}
    io.write_json(REPORT / "uniform_dose.json", details)
    print("matched uniform weight dose", len(measurement), max(abs(x["actual"]-x["target"])/max(1,x["target"]) for x in measurement.values()), flush=True)
    with patch.multiple(trial, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        trial.physical_copy("uniform_same_dose", start, changed, details)


if __name__ == "__main__":
    from contextlib import ExitStack
    from scripts import olmo3_think_row_transport as notional_evaluator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "fit", "uniform", "evaluate"))
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=ROLES)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    print("frozen groupwise interpolation", io.sha(LOCK), flush=True)
    if args.operation != "freeze":
        with (panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.operation == "fit":
                fit(plan, device)
            elif args.operation == "uniform":
                uniform(plan, device)
            else:
                with patch.multiple(notional_evaluator, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
                    for role in args.roles:
                        notional_evaluator.evaluate(plan, role, device)
