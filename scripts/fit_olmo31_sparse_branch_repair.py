"""Fold experimentally supported token branches into a small subset of BF16 output rows."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from scripts import eval_olmo31_guarded_code_readout as baseline
from scripts import eval_olmo31_sparse_branch_repair as trial
from scripts.ifeval_run import sha, verify, write_json
from scripts.query_layered_frontier import write_student


def project(rows, guard):
    return rows - (rows @ guard.T) @ guard


def fit_direction(states, guard, incidence, gaps, ridge):
    """Solve the minimum-norm regularized token margins using one small Gram matrix."""
    projected = project(states, guard)
    kernel = (projected @ projected.T) * (incidence @ incidence.T)
    scale = kernel.diag().mean()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("The branch states are entirely inside the protected span")
    diagonal = ridge * scale * torch.eye(len(states), device=states.device)
    return (incidence * torch.linalg.solve(kernel + diagonal, gaps)[:, None]).T @ projected


def energy(rows):
    return rows.double().square().sum(dim=1, keepdim=True)


def equal_energy_control(anchor, repair, guard):
    generator = torch.Generator().manual_seed(20261219)
    direction = torch.randn(anchor.shape, generator=generator).to(anchor.device)
    direction = F.normalize(project(direction, guard), dim=1)
    original = anchor.float()
    goal = energy(repair.float() - original)
    lower, upper = torch.zeros_like(goal), 2 * goal.sqrt()
    best, best_error = anchor.clone(), goal.clone()
    for _ in range(26):
        midpoint = (lower + upper) * 0.5
        candidate = (original + midpoint.float() * direction).to(anchor.dtype)
        realized = energy(candidate.float() - original)
        error = (realized - goal).abs()
        best = torch.where(error < best_error, candidate, best)
        best_error = torch.minimum(best_error, error)
        lower = torch.where(realized < goal, midpoint, lower)
        upper = torch.where(realized < goal, upper, midpoint)
    return best


def math_guard(plan, device):
    evidence, prior = trial.read(trial.prior.PROBE), trial.read(trial.prior.LOCK)
    verify(trial.prior.LOCK, evidence["protocol_sha256"])
    if prior["models"]["fixed_masked"] != plan["models"]["compact"]:
        raise ValueError("The protected math states refer to another checkpoint")
    path = Path(plan["guard"])
    verify(path, evidence["captures"]["fixed_masked"])
    payload = torch.load(path, map_location="cpu", weights_only=True)
    verify(trial.prior.LOCK, payload["protocol_sha256"])
    cases = prior["cases"]
    fit = baseline.stack(payload, cases, "math", "fit", "states").to(device).float()
    shadow = baseline.stack(payload, cases, "math", "shadow", "states").to(device)
    labels = baseline.stack(payload, cases, "math", "shadow", "targets").to(device)
    _, singular, directions = torch.linalg.svd(F.normalize(fit, dim=1), full_matrices=False)
    return directions[singular > singular[0] * 1e-5], shadow, labels


def save_checkpoint(handle, base, rows, update, parameters, role):
    state = {key: handle.get_tensor(key) for key in handle.keys()}
    if sum(tensor.numel() for tensor in state.values()) != parameters:
        raise ValueError("Unexpected parameter count")
    state[trial.HEAD] = state[trial.HEAD].clone()
    state[trial.HEAD][rows] = update.cpu()
    path = trial.WORK / role
    digest = write_student(state, trial.read(base / "config.json"), base, path)
    (path / "config.json").write_bytes((base / "config.json").read_bytes())
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as result:
        if set(result.keys()) != set(state):
            raise ValueError("Saved tensor set differs")
        for name, expected in state.items():
            if not torch.equal(result.get_tensor(name), expected):
                raise ValueError(f"Saved weights differ in {name}")
    return {"path": str(path), "weights_sha256": digest, "parameters": parameters}


@torch.inference_mode()
def build(device):
    plan = trial.checked()
    if trial.PROBE.exists():
        raise FileExistsError(trial.PROBE)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    source = trial.read(trial.FIT_FORKS)
    base, digest, parameters = trial.specification(plan, "compact")
    verify(trial.LOCK, source["protocol_sha256"])
    if source["weights_sha256"] != digest:
        raise ValueError("Captured branch states refer to another checkpoint")
    for role, checksum in source["sources"].items():
        verify(trial.WORK / f"fit_{role}.json", checksum)
    supported = [row for row in source["rows"] if row["supported"]]
    report = {
        "protocol_sha256": sha(trial.LOCK), "forks_sha256": sha(trial.FIT_FORKS),
        "fit_pass_patterns": source["fit_pass_patterns"], "forks": source["rows"],
        "supported_forks": len(supported), "eligible_forks": len(source["rows"]),
    }
    settings = plan["fit"]
    if len(supported) < settings["min_branches"]:
        write_json(trial.PROBE, report | {"gate_passed": False, "reason": "Insufficient causal support"})
        print(report, flush=True)
        return
    feature_path = trial.WORK / "fit_forks.pt"
    verify(feature_path, source["features_sha256"])
    features = torch.load(feature_path, map_location="cpu", weights_only=True)
    if set(features) != {row["id"] for row in supported}:
        raise ValueError("The captured branch support changed")
    inputs = torch.stack([features[row["id"]] for row in supported]).to(device)
    guard, shadow, labels = math_guard(plan, device)
    old = torch.tensor([row["compact_token"] for row in supported], device=device)
    target = torch.tensor([row["dense_token"] for row in supported], device=device)
    rows = torch.cat((old, target)).unique(sorted=True)
    index = torch.arange(len(supported), device=device)
    incidence = torch.zeros((len(supported), len(rows)), device=device)
    incidence[index, torch.searchsorted(rows, old)] = -1
    incidence[index, torch.searchsorted(rows, target)] = 1
    verify(base / "model.safetensors", digest)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as handle:
        original = handle.get_tensor(trial.HEAD).to(device)
        anchor = original[rows]
        before = F.linear(inputs, original).float()
        gap = before[index, old] - before[index, target]
        archived_gap = gap.new_tensor([row["pre_repair_gap"] for row in supported])
        if not torch.equal(before.argmax(dim=1), old) or not torch.allclose(gap, archived_gap, atol=0.063, rtol=0):
            raise ValueError("Captured states cannot reproduce the native BF16 branch decision")
        direction = fit_direction(inputs.float(), guard, incidence, gap + settings["gap_bonus"], settings["ridge"])
        limit = settings["max_relative_row_l2"] * anchor.float().norm(dim=1)
        scale = (limit / direction.norm(dim=1).clamp_min(1e-20)).clamp_max(1)
        repair = (anchor.float() + scale[:, None] * direction).to(anchor.dtype)
        variants = {"repair": repair, "control": equal_energy_control(anchor, repair, guard)}
        measured, energies = {}, {}
        for role, update in variants.items():
            head = original.clone()
            head[rows] = update
            logits = F.linear(inputs, head).float()
            displacement = update.float() - anchor.float()
            energies[role] = energy(displacement)
            metrics = baseline.logit_metrics(shadow, shadow, labels, original, head)
            measured[role] = {
                "target_top1": int((logits.argmax(dim=1) == target).sum()),
                "target_minus_old": (logits[index, target] - logits[index, old]).tolist(),
                "bf16_squared_l2": float(energies[role].sum()),
                "changed_coordinates": int(displacement.count_nonzero()),
                "max_row_relative_l2": float((displacement.norm(dim=1) / anchor.float().norm(dim=1)).max()),
                "math_guard_overlap": float((displacement @ guard.T).norm() / displacement.norm().clamp_min(1e-16)),
                "math_shadow": metrics,
            }
            del head
        dose_delta = (energies["control"] - energies["repair"]).abs()
        max_row_error = float((dose_delta / energies["repair"].clamp_min(1e-16)).max())
        total_error = float((energies["control"].sum() / energies["repair"].sum().clamp_min(1e-16) - 1).abs())
        passed = (
            measured["repair"]["target_top1"] >= (len(supported) + 1) // 2
            and max_row_error <= 0.05 and total_error <= 0.025
            and all(row["math_shadow"]["candidate_nll"] - row["math_shadow"]["anchor_nll"]
                    <= settings["math_shadow_nll_allowance"] for row in measured.values())
        )
        report |= {
            "arms": measured, "gate_passed": passed, "rows": rows.tolist(), "guard_rank": len(guard),
            "max_control_row_energy_relative_error": max_row_error, "total_control_energy_relative_error": total_error,
        }
        write_json(trial.PROBE, report)
        print(report, flush=True)
        if not passed:
            return
        models = {role: save_checkpoint(handle, base, rows.cpu(), update, parameters, role)
                  for role, update in variants.items()}
    write_json(trial.RECEIPTS, {
        "protocol_sha256": sha(trial.LOCK), "fit_probe_sha256": sha(trial.PROBE), "models": models,
        "tensor_data_audited": True, "modified_tensors": [trial.HEAD],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    build(parser.parse_args().device)
