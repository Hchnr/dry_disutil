"""Fit matched paired-layout readouts and audit their response after BF16 writeback."""

import argparse
import fcntl
import math
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import fit_olmo3_prefix_posterior_readout as belief
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts import olmo3_shape_projected_readout as shape
from scripts.ifeval_run import sha, verify, write_json

LOCK = shape.REPORT / "fit_protocol.json"


def freeze():
    source = shape.freeze()
    if LOCK.exists():
        lock = shape.READ(LOCK)
        for name, digest in lock["pins"].items():
            verify(Path(name), digest)
        return lock
    files = (Path(__file__), shape.LOCK, exp.LOCK, belief.LOCK, Path(belief.__file__))
    p = {"pins": {str(f): sha(f) for f in files}, "relative_row_limit": belief.ROW_LIMIT,
         "target": "For the same native token history, center and clip the teacher posterior log "
                   "probability minus the mean of the captured B1/B8 student log probabilities. Use the "
                   "union of the previous support and the top 48 native logits in both layouts.",
         "fit": "Question-weighted ridge in each arm. The design is the average readout input "
                "across layouts, projected orthogonally off every nonzero shape-difference direction "
                "in the second arm. Never read monitor hidden differences when constructing nullspace. "
                "Match physical BF16 readout dose and bound per-row changes identically.",
         "square_dose_ceiling": source["prior_squared_dose"],
         "tolerance_relative_for_shape_span": shape.RANK_TOL}
    write_json(LOCK, p)
    return p


def load_layouts(stack):
    store = {}
    for batch in shape.SHAPES:
        path, receipt = shape.captures(batch)
        p = shape.READ(receipt)
        verify(shape.LOCK, p["protocol_sha256"])
        verify(path, p["tape_sha256"])
        if p["batch"] != batch:
            raise ValueError("Batch identity changed after capture")
        store[batch] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
    return store


def path_tables(row, layouts, tapes, aliases, device):
    name = row["path_id"]
    _, _, prior_targets, labels, support, _ = belief.path_targets(row, tapes, aliases, device)
    h, z = [], []
    for batch in shape.SHAPES:
        h.append(layouts[batch].get_tensor(f"{name}.hidden").to(device))
        logits = belief.log_probabilities(layouts[batch].get_tensor(f"{name}.logits").to(device), aliases)
        z.append(logits)
        support.scatter_(1, logits.topk(exp.TOP, dim=1).indices, True)
    if not (z[0].shape == z[1].shape == prior_targets["posterior"].shape and h[0].shape == h[1].shape):
        raise ValueError("The two native caches no longer share the frozen prefix indices")
    delta = belief.residual(prior_targets["posterior"], (z[0] + z[1]) * .5, support)
    return h, z, delta, labels


def fit_tables(rows, layouts, tapes, aliases, device):
    fit_rows = [r for r in rows if r["cohort"] == "fit"]
    count = Counter(r["case_id"] for r in fit_rows)
    mean, difference, labels, weights = [], [], [], []
    for item in fit_rows:
        h, _, residual, _ = path_tables(item, layouts, tapes, aliases, device)
        mean.append((h[0].double() + h[1].double()) / 2)
        difference.append(h[1].double() - h[0].double())
        labels.append(residual)
        weights.append(torch.full((len(h[0]),), 1 / (count[item["case_id"]] * len(h[0])), device=device))
    return torch.cat(mean), torch.cat(difference), torch.cat(weights), torch.cat(labels)


def remove_directions(hidden, basis):
    return hidden - (hidden @ basis.T) @ basis


def layout_basis(difference, weights, tolerance):
    scaling = (weights / weights.mean()).sqrt()[:, None].double()
    _, spectrum, basis = torch.linalg.svd(difference * scaling, full_matrices=False)
    keep = spectrum > tolerance * spectrum[0]
    return basis[keep], spectrum


def solve(hidden, weights, residual):
    coeff = (weights / weights.mean()).sqrt()[:, None].double()
    x = hidden * coeff
    gram = x @ x.T
    ridge = exp.RIDGE * gram.diag().mean()
    gram.diagonal().add_(ridge)
    small = torch.cholesky_solve(x, torch.linalg.cholesky(gram))
    return (residual.double() * coeff).T @ small, float(ridge)


@torch.inference_mode()
def construct(p, gpu):
    source = shape.freeze()
    if shape.OUT.exists():
        receipt = shape.READ(shape.OUT)
        verify(LOCK, receipt["fit_protocol_sha256"])
        for artifact in receipt["artifacts"].values():
            for f, expected in artifact["shards"].items():
                verify(Path(artifact["path"]) / f, expected)
        return
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    aliases = torch.tensor(source["unsupported_alias_ids"], device=device, dtype=torch.long)
    rows = shape.READ(exp.CASES)
    with ExitStack() as stack:
        lease = stack.enter_context((shape.WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        tape = belief.load_tapes(exp.freeze(), stack)
        layouts = load_layouts(stack)
        base = exp.base.reference.Checkpoint(stack, source["base"])
        original = base.tensor(exp.READOUT)
        mean, diff, weights, labels = fit_tables(rows, layouts, tape, aliases, device)
        basis, spectrum = layout_basis(diff, weights, p["tolerance_relative_for_shape_span"])
        projection = remove_directions(mean, basis)
        active = labels.ne(0.).any(0)
        active_cpu = active.cpu()
        y = labels[:, active].contiguous()
        del labels
        unchanged = original[active_cpu].to(device).double()
        deltas = {}
        ridges = {}
        print("fitting", len(mean), "states", len(basis), "layout directions", int(active.sum()), "rows", flush=True)
        for role, hidden in zip(shape.ROLES, (mean, projection), strict=True):
            direction, ridges[role] = solve(hidden, weights, y)
            deltas[role] = belief.row_bound(direction, unchanged)
        proposals = {r: belief.rounded_dose(unchanged, delta, 1)[1] for r, delta in deltas.items()}
        budget = min(p["square_dose_ceiling"], *proposals.values())
        if budget <= 0:
            raise ValueError("At least one finite-lattice update vanished")
        outputs, measured = {}, {}
        total_norm_sq = sum(float(w.double().square().sum()) for w in original.split(4096))
        for role, delta in deltas.items():
            values, dose, scale = belief.match_dose(unchanged, delta, budget)
            actual = values.double() - unchanged
            residual_shape = diff @ actual.T
            preserved_shape = diff @ (delta * scale).T
            changed = values.view(torch.int16) != unchanged.bfloat16().view(torch.int16)
            measured[role] = {"scale": scale, "unit_squared_dose": proposals[role], "squared_dose": dose,
                              "relative_head_norm": math.sqrt(dose / total_norm_sq),
                              "physical_changed_count": int(changed.sum()),
                              "changed_rows": int(changed.any(1).sum()),
                              "float64_shape_disagreement_rms": float(preserved_shape.square().mean().sqrt()),
                              "stored_bf16_shape_disagreement_rms": float(residual_shape.square().mean().sqrt())}
            weight = original.clone()
            weight[active_cpu] = values.cpu()
            outputs[role] = exp.physical.write_model(base, {exp.READOUT: weight}, Path(source["base"]["path"]),
                                                      shape.MODEL_NAMES[role], source["parameters"])
        result = {"fit_protocol_sha256": sha(LOCK), "capture_protocol_sha256": sha(shape.LOCK), "states": len(mean),
                  "finite_layout_span": len(basis), "eligible_readout_rows": int(active.sum()), "ridge": ridges,
                  "layout_hidden_rms": float(diff.square().mean().sqrt()),
                  "mean_feature_norm_fraction_retained": float(projection.norm() / mean.norm()),
                  "singular_values": spectrum.tolist(), "matched_physical_squared_dose": budget,
                  "metrics": measured, "artifacts": outputs}
        write_json(shape.OUT, result)
        for role, spec in outputs.items():
            write_json(shape.REPORT / f"{role}_model_receipt.json", {"construction_sha256": sha(shape.OUT),
                       "model": {k: spec[k] for k in ("path", "shards")}, "parameters": spec["parameters"]})
        print("stored physical readouts", measured, flush=True)


@torch.inference_mode()
def audit(p, gpu):
    receipt = shape.READ(shape.OUT)
    verify(LOCK, receipt["fit_protocol_sha256"])
    source = shape.freeze()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    # Evaluate the response of the physically stored edit itself. Full greedy
    # runs with native BF16 arithmetic are measured in the separate evaluator.
    paths = shape.READ(exp.CASES)
    with ExitStack() as stack:
        lease = stack.enter_context((shape.WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        layouts = load_layouts(stack)
        base = exp.base.reference.Checkpoint(stack, source["base"])
        old = base.tensor(exp.READOUT)
        deltas = {}
        for role, spec in receipt["artifacts"].items():
            model = exp.base.reference.Checkpoint(stack, spec)
            modified = model.tensor(exp.READOUT)
            selected = modified.view(torch.int16).ne(old.view(torch.int16)).any(1)
            deltas[role] = (modified[selected].to(device).double() - old[selected].to(device).double()).T
        per_path = []
        for row in paths:
            key = row["path_id"]
            h = [layouts[b].get_tensor(key + ".hidden").to(device).double() for b in shape.SHAPES]
            z = [layouts[b].get_tensor(key + ".logits") for b in shape.SHAPES]
            target = (h[0] + h[1]) / 2
            noise = h[1] - h[0]
            values = {}
            for role, delta in deltas.items():
                change = noise @ delta
                normal = target @ delta
                values[role] = {"shape_disagreement_squared_sum": float(change.square().sum()),
                                "average_view_response_squared_sum": float(normal.square().sum()),
                                "max_abs_shape_disagreement": float(change.abs().max()),
                                "projection_elements": change.numel()}
            per_path.append({"path_id": key, "case_id": row["case_id"], "cohort": row["cohort"],
                             "domain": row["domain"], "positions": len(h[0]),
                             "baseline_native_top1_flip": int(z[0].argmax(1).ne(z[1].argmax(1)).sum()),
                             "layout_hidden_difference_squared_sum": float(noise.square().sum()),
                             "layout_hidden_elements": noise.numel(), "edits": values})
    grouped = {}
    for cohort in ("fit", "monitor"):
        grouped[cohort] = {}
        for domain in exp.DOMAIN_NAMES:
            subset = [r for r in per_path if r["cohort"] == cohort and r["domain"] == domain]
            grouped[cohort][domain] = {
                "positions": sum(r["positions"] for r in subset),
                "baseline_native_top1_flip": sum(r["baseline_native_top1_flip"] for r in subset),
                "layout_hidden_difference_rms": math.sqrt(
                    sum(r["layout_hidden_difference_squared_sum"] for r in subset) /
                    sum(r["layout_hidden_elements"] for r in subset)),
                "signal_to_layout_noise": {
                    role: math.sqrt(sum(r["edits"][role]["average_view_response_squared_sum"] for r in subset)
                                    / max(1e-40, sum(r["edits"][role]["shape_disagreement_squared_sum"] for r in subset)))
                    for role in shape.ROLES},
                "shape_disagreement_rms": {
                    role: math.sqrt(sum(r["edits"][role]["shape_disagreement_squared_sum"] for r in subset)
                                    / sum(r["edits"][role]["projection_elements"] for r in subset))
                    for role in shape.ROLES}}
    result = {"fit_protocol_sha256": sha(LOCK), "construction_sha256": sha(shape.OUT),
              "scope": "The float64 response of the actual rounded edit on actual native BF16 hidden states "
                       "is separate from rounding the complete pre-existing logit plus edit back to BF16.",
              "groups": grouped, "paths": per_path}
    write_json(shape.REPORT / "physical_shape_response.json", result)
    print(grouped, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "fit", "audit"))
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    p = freeze()
    if args.action in ("fit", "audit") and args.gpu is None:
        cli.error("--gpu is required for fit/audit")
    if args.action == "fit":
        construct(p, args.gpu)
    elif args.action == "audit":
        audit(p, args.gpu)
