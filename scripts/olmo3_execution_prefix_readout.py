"""Write causally verified execution-prefix decisions into existing BF16 output rows."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
from scipy.optimize import minimize
from tokenizers import Tokenizer
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_execution_prefix_oracle as oracle
from scripts import olmo_code_execution_forks as previous
from scripts.ifeval_run import sha, verify, write_json


core = oracle.parent.core
REPORT, WORK = oracle.REPORT, oracle.WORK
LOCK = REPORT / "readout_protocol.json"
ROLES = ("causal_readout", "opposite_readout")
READOUT = "lm_head.weight"
GUARD_POSITIONS = 12
FIT_GUARD = 6
MARGIN = 0.25
RIDGE = 1e-5
RIVALS = 4


def freeze():
    read = core.panel.read
    if LOCK.exists():
        plan = read(LOCK)
        for f, digest in plan["pins"].items():
            verify(Path(f), digest)
        return plan
    before = oracle.freeze()
    receipt = read(oracle.ROLLOUTS)
    verify(oracle.LOCK, receipt["protocol_sha256"])
    pilot = Path(receipt["raw"])
    verify(pilot, receipt["raw_sha256"])
    source = read(pilot)
    verify(oracle.LOCK, source["protocol_sha256"])
    wins = {key: row["winning"] | {"natural": row["natural"]} for key, row in source["outcomes"].items()
            if "winning" in row and row["winning"]["competitive_steps"] and not row["natural"]["strict"]}
    if not wins:
        raise ValueError("No strict self-release recovery, so there is no causally supported fit")
    upstream = (Path(__file__), Path(oracle.__file__), Path(previous.__file__), oracle.LOCK, oracle.ROLLOUTS, pilot)
    plan = {
        "pins": {str(f): sha(f) for f in upstream}, "model": before["model"],
        "wins": wins, "compressed_parameters": before["model"]["parameters"],
        "guards": before["guards"], "guard_fit_per_domain": FIT_GUARD, "guard_positions_per_case": GUARD_POSITIONS,
        "margin_target_nat": MARGIN, "ridge_fraction": RIDGE, "rivals_per_step": RIVALS,
        "expected_build_gpu": receipt["gpu"],
        "objective": "Only positions where the unchanged model needed external intervention on a proven "
                     "passing self-release path. Replay the same cached decoder and reconstruct exact hidden "
                     "states and competitors. Move the existing output rows by the minimum regularized "
                     "Frobenius-norm change that gives the desired actions an absolute competitive margin. "
                     "Remove the span of the frozen old passing math and code guard states. Evaluate all "
                     "changes after native BF16 rounding. Keep all other physical weights and parameters fixed.",
        "control": "Reverse the projected direction on the same output rows, matching realized BF16 "
                   "squared displacement per row using bisection.",
    }
    write_json(LOCK, plan)
    return plan


def fit_guards(net, plan):
    fit, check = [], {}
    with olmo_layer_rope(net):
        for domain, group in plan["guards"].items():
            for i, case in enumerate(group):
                a, b = case["input_ids"], case["generated"]
                positions = np.unique(np.linspace(0, len(b)-1, plan["guard_positions_per_case"], dtype=int))
                ids = torch.tensor(a+b, device=net.device)[None, :]
                feature = net.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(a)-1+positions]
                if i < plan["guard_fit_per_domain"]:
                    fit.append(feature.float().cpu())
                else:
                    check[case["id"]] = {"domain": domain, "features": feature.float().cpu(),
                                         "tokens": [b[j] for j in positions]}
    fit = torch.cat(fit)
    return previous.row_basis(fit), check, fit.shape[0]


def cached_events(net, tok, plan, source):
    recovered = []
    for case in source["targets"]:
        key = case["id"]
        if key not in plan["wins"]:
            continue
        frozen = plan["wins"][key]
        selected = {x["generated_index"]: x for x in frozen["competitive_steps"]}
        patcher = oracle.BranchPatch(case["input_ids"], frozen["natural"]["tokens"], frozen["branch_words"],
                                     frozen["first_different"], frozen["forced_count"])
        staged, sequence_index = {}, 0

        def tap(_module, args, output):
            nonlocal sequence_index
            if sequence_index in selected:
                feature = args[0].reshape(-1, net.config.hidden_size)[-1].float().cpu()
                logits = output.reshape(-1, output.shape[-1])[-1].float().cpu()
                staged[sequence_index] = feature, logits
            sequence_index += 1

        handle = net.lm_head.register_forward_hook(tap)
        try:
            actual = oracle.generate(net, tok, case, source, branch=patcher)[0]
        finally:
            handle.remove()
        if actual != frozen["generated"] or patcher.steps != frozen["competitive_steps"] or staged.keys() != selected.keys():
            raise ValueError(f"Cached fitting state is not same-run reproducible for {key}")
        for step, event in selected.items():
            feature, logits = staged[step]
            if abs(float(logits[event["target"]]-logits[event["rival"]])-event["target_minus_rival"]) > 1e-6:
                raise ValueError("The hook observed a different BF16 decision margin")
            recovered.append({"id": key, "position": step, "state": feature, "logits": logits} | event)
        print(key, "replayed exact strict branch", len(selected), "fit decisions", flush=True)
    return recovered


def solve_projected(guards, events, plan):
    # A row-wise margin constraint is a target row minus a competing row, so the
    # Gram of these sparse constraints is a product of two small Gram matrices.
    target = np.array([x["target"] for x in events for _ in range(plan["rivals_per_step"])])
    state_indices = np.repeat(np.arange(len(events)), plan["rivals_per_step"])
    competitors, native = [], []
    states = torch.stack([e["state"] for e in events])
    protected = previous.project(states, guards)
    for event in events:
        logits = event["logits"].clone()
        logits[event["target"]] = -torch.inf
        rivals = torch.topk(logits, plan["rivals_per_step"]).indices.tolist()
        competitors += rivals
        native += [float(event["logits"][event["target"]] - event["logits"][r]) for r in rivals]
    rival = np.asarray(competitors)
    states = protected.double().numpy()[state_indices]
    incidence = ((target[:, None] == target) + (rival[:, None] == rival).astype(int)
                 - (target[:, None] == rival) - (rival[:, None] == target))
    gram = (states @ states.T) * incidence
    scale = float(np.mean(np.diag(gram)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The guard span leaves no usable end-to-end response")
    ridge = np.eye(len(target))*plan["ridge_fraction"]*scale
    hessian = gram+ridge
    rhs = plan["margin_target_nat"] - np.array(native)

    def dual(alpha):
        gradient = hessian @ alpha - rhs
        return float(alpha @ (gradient - rhs)*0.5), gradient

    fit = minimize(dual, np.zeros(len(target)), jac=True, method="L-BFGS-B",
                   bounds=[(0, None)]*len(target), options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 5000})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Projected margin dual did not converge: {fit.message}")
    ids = np.unique(np.r_[target, rival])
    direction = np.zeros((len(ids), protected.shape[-1]), dtype=np.float64)
    np.add.at(direction, np.searchsorted(ids, target), fit.x[:, None]*states)
    np.add.at(direction, np.searchsorted(ids, rival), -fit.x[:, None]*states)
    constraints = {"n": len(target), "optim_iterations": int(fit.nit),
                   "nonzero_duals": int((fit.x > 1e-9).sum()), "guard_rank": int(len(guards)),
                   "native_margin_nat": np.array(native).tolist(),
                   "ideal_margin_nat": (np.asarray(native) + gram @ fit.x).tolist(),
                   "rowwise_positive_or_competitor_ids": ids.tolist()}
    return torch.tensor(ids), torch.tensor(direction, dtype=torch.float32), constraints


@torch.no_grad()
def measure(net, ids, arms, events, protect):
    device = net.device
    changes = ids.to(device)
    anchor = net.lm_head.weight[changes].float()
    full = net.lm_head.weight.detach().clone()
    metrics = {}
    for name, tests in (("fit_actions", events), ("guard_check", list(protect.values()))):
        features = torch.stack([x["state"] for x in tests]) if name == "fit_actions" else torch.cat(
            [x["features"] for x in tests])
        correct = [e["target"] for e in tests] if name == "fit_actions" else [
            token for e in tests for token in e["tokens"]]
        target = torch.tensor(correct, device=device)
        calc = features.to(device).bfloat16()
        starting = net.lm_head(calc).float()
        init = starting.argmax(-1)
        checks = {}
        for role, weights in arms.items():
            delta = weights.to(device).float()-anchor
            full.index_copy_(0, changes, weights.to(device))
            updated = torch.nn.functional.linear(calc, full).float()
            preserved = updated.argmax(-1)
            margin = updated.gather(1, target[:, None])[:, 0] - updated.scatter(1, target[:, None], -torch.inf).amax(1)
            checks[role] = {"positions": target.numel(), "target_top1": int((preserved == target).sum()),
                            "unchanged_top1": int((preserved == init).sum()),
                            "mean_target_margin": float(margin.mean()),
                            "changed_row_response_rms": float((calc.float()@delta.T).square().mean().sqrt())}
        metrics[name] = checks
    return metrics


def export(plan, ids, arms):
    start = Path(plan["model"]["path"])
    physical = load_file(start / "model.safetensors")
    parents = [load_file(start / n) for n in core.AUX]
    config = core.panel.read(start / "config.json")
    mapping = core.panel.read(start / "mapping.json")
    for role in ROLES:
        state = dict(physical)
        projected = physical[READOUT].clone()
        projected.index_copy_(0, ids, arms[role])
        state[READOUT] = projected
        metadata = {"changed_tensors": [READOUT], "changed_readout_rows": ids.tolist(),
                    "fit_sha256": sha(REPORT / "fit_margin.json"), "oracle_receipt_sha256": sha(oracle.ROLLOUTS),
                    "guard_updates": 0, "gradient_updates": 0,
                    "archived_validation_used_for_selection": False}
        with patch.multiple(core, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            core.record_package(role, state, parents, config, mapping, start, metadata, plan)


@torch.inference_mode()
def build(plan, device):
    if device.index != plan["expected_build_gpu"]:
        raise ValueError("Replay the previously verified causal intervention on its original device")
    source = oracle.freeze()
    net = oracle.parent.open_model(plan["model"], device)
    tok = Tokenizer.from_file(str(Path(plan["model"]["path"]) / "tokenizer.json"))
    guards, check, n_guards = fit_guards(net, plan)
    events = cached_events(net, tok, plan, source)
    ids, delta, stats = solve_projected(guards, events, plan)
    anchor = net.lm_head.weight[ids.to(device)].cpu()
    forward, dose = previous.actual(anchor, delta, 1.0)
    backward, inverse = previous.matched(anchor, -delta, dose)
    ratio = float((dose-inverse).abs().sum()/dose.sum())
    if not np.isfinite(ratio) or ratio > 0.03:
        raise ValueError(f"The BF16 direction control could not match weight displacement ({ratio})")
    arms = dict(zip((*ROLES, oracle.BASE), (forward, backward, anchor), strict=True))
    after = measure(net, ids, arms, events, check)
    ids_in_measure = [x["id"] for x in events]
    write_json(REPORT/"fit_margin.json", {"protocol_sha256": sha(LOCK), "solve": stats, "fit_cases": dict(Counter(ids_in_measure)),
                                        "guard_fit_positions": n_guards, "readout_rows": len(ids),
                                        "bf16_displacement_squared": dict(zip(ROLES, (float(dose.sum()), float(inverse.sum())), strict=True)),
                                        "relative_matched_dose_absolute_error": ratio, "checks": after})
    print("physical controls ready", after, flush=True)
    del net
    export(plan, ids, arms)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    with (core.panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        build(plan, gpu)
