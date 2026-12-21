"""Spend part of one smaller shared basis on non-copy posterior-weighted responses."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_rare_output_joint_complement as previous
import torch

anchors, witnesses, first = previous.anchors, previous.witnesses, previous.first
base, shared = previous.base, previous.shared
REPORT = anchors.REPORT / "conditional_basis_1024"
OUT = anchors.OUT / "conditional_basis_1024"
ROLES = ("common_pca", "conditional_first_use")
RANK, PROTECTED, PEAKS = 1024, 768, 8


def freeze(devices):
    target = REPORT / "protocol.json"
    if target.exists():
        metadata = base.read(target)
        if metadata["devices"] != list(map(str, devices)):
            raise ValueError("Use the scored CUDA split in the lock")
        for path, mark in metadata["source_sha256"].items():
            if shared.sha256(Path(path)) != mark:
                raise ValueError(f"Frozen source changed {path}")
        return metadata
    old, _ = anchors.freeze()
    candidate = previous.OUT / previous.ROLES[0] / first.accepted.MANIFEST
    admitted = previous.REPORT / previous.ROLES[0]
    last = base.read(candidate)
    hold = base.read(admitted / "holdout.json")
    formal = base.read(admitted / "original_utility/quality_gate_decisions.json")
    if len(hold) != 3 or not all(t["passes_2pct"] for t in hold.values()) or formal[previous.ROLES[0]]["qualification"] != "pass":
        raise ValueError("The fixed larger reference has not passed the complete language and utility suite")
    old_full = base.read(first.PARENT / first.accepted.MANIFEST)
    released = (previous.RANK - RANK) * (previous.common.WIDTH + len(old["tail"]))
    refs = {
        "qualified_rank1515": admitted,
        "qualified_rank1732": previous.common.REPORT / previous.common.ROLE,
        "old_global253": anchors.REPORT / "transferred_input_ancestors",
        "old_small_hybrid": previous.reference.reference.REPORT / previous.reference.reference.ROLES[0],
    }
    paths = {
        Path(__file__), Path(previous.__file__), Path(previous.reference.__file__), Path(witnesses.__file__),
        Path(anchors.__file__), Path(first.__file__), Path(first.multi.__file__), Path(shared.__file__),
        Path(previous.reference.reference.__file__), Path(__file__).with_name("score_olmo32b_vocab_branch_general.py"),
        previous.REPORT / "construction.json", previous.REPORT / "protocol.json", candidate,
        admitted / "holdout.json", admitted / "original_utility/quality_gate_decisions.json",
        first.PARENT / first.accepted.MANIFEST, first.PARENT / "tokenizer.json",
        anchors.REPORT / "protocol.json", witnesses.PARENT / first.accepted.MANIFEST,
        shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
        first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
    }
    for directory in refs.values():
        paths |= {directory / "development" / f"{task}.jsonl" for task in shared.TASKS}
        paths.add(directory / "fresh_c4.jsonl")
    plan = {
        "source_sha256": {str(path): shared.sha256(path) for path in sorted(paths)}, "devices": list(map(str, devices)),
        "roles": list(ROLES), "parameters": last["physical_parameters"] - released, "parameters_freed": released,
        "full_output_parent_parameters": old_full["physical_parameters"], "old_rank": previous.RANK,
        "rank": RANK, "protected_directions": PROTECTED, "risk_directions": RANK-PROTECTED,
        "rank_choice": "A fixed 1024 shared rank for both physical arms, preserving a 768-axis common "
                       "subspace and putting the remaining quarter under direct conditional directional cost.",
        "rare_ids": old["tail"], "fit": old["fit"], "check": old["check"],
        "fit_old_tokens": 8192, "fit_old_causal_rows": 8188, "check_old_tokens": 8192,
        "new_calibration_tokens": 0, "synthetic_tokens": 0, "peaks_per_domain_per_row": PEAKS,
        "construct": "Whiten the exact teacher weight minus its existing four retained BF16 reference "
                     "components using the old centered two-domain covariance plus one-quarter trace ridge. "
                     "Use a single full ordinary PCA. Pure PCA keeps the largest 1024 directions. Conditional "
                     "arm keeps the same strongest 768 and replaces only the last 256. Neither changes any "
                     "token mask, reference IDs/gains, input representation, or body weights.",
        "conditional_objective": "In each FIT domain for every tail row, take the 8 positions of largest "
                                 "complete-head posterior for which this ID has not appeared in the prefix of "
                                 "that actual registered window. Center hidden states by domain, represent "
                                 "them as L^(-1) h, and project weights and states into the complement of "
                                 "the common 768. With r_i the residual weight and z_ij one such state, use "
                                 "e_ij = r_i dot z_ij. Set w proportional to sqrt(p) normalized independently "
                                 "per domain. H = sym(sum w*e*r_i*z_ij^T) forecasts the first-order reduction "
                                 "in conditional squared error of a direction. Average the two domains. "
                                 "In shared complement find 256 dominant directions of "
                                 "0.75*R^T R / Frobenius(R^T R) + 0.25*H / Frobenius(H).",
        "rounded_fit": "Both arms solve the same least squares coefficients against their actual rounded "
                       "BF16 basis, with the same covariance and original training probability-mass bias.",
        "comparison": "Real CHECK uses the same prospective no-copy top-p diagnostic. The actual archived "
                      "40 target IDs, all development and held-out observations enter no fit or selection.",
        "references": {name: str(directory) for name, directory in refs.items()}, "gates": old["gate"],
        "continuation": "Original real PG-19, C4 development and de-duplicated 96 C4 must each pass +2% "
                        "before the three original independent panels. Whole original utility after all three.",
    }
    if released != 6_536_192 or len(old["tail"]) != 8192:
        raise ValueError("Incorrect prescribed larger physical savings")
    shared.save(target, plan)
    return plan


def complement(rows, orthogonal):
    return rows - (rows @ orthogonal) @ orthogonal.T


def highest_noncopy(model, tail, states, windows):
    count = len(tail)
    top_p = torch.zeros((PEAKS, count), device=tail.device)
    top_j = torch.zeros((PEAKS, count), dtype=torch.long, device=tail.device)
    length = 0
    vocab = model.lm_head.weight.shape[0]
    for context in windows:
        tokens = torch.tensor(context["ids"], device=tail.device)
        first_position = torch.full((vocab,), len(tokens), dtype=torch.long, device=tail.device)
        first_position.scatter_reduce_(0, tokens, torch.arange(len(tokens), device=tail.device),
                                       reduce="amin", include_self=True)
        no_copy_interval = first_position[tail]
        window_h = states[length:length + len(tokens)-1]
        for lo, block in enumerate(window_h.split(256)):
            logits = model.lm_head(block).float()
            posterior = (logits[:, tail] - logits.logsumexp(1, keepdim=True)).exp()
            index = lo * 256 + torch.arange(len(block), device=tail.device)
            posterior.masked_fill_(index[:, None] >= no_copy_interval, 0.0)
            peak, local = posterior.topk(PEAKS, dim=0)
            combined = torch.cat((top_p, peak), dim=0)
            at = torch.cat((top_j, length + lo*256 + local), dim=0)
            top_p, order = combined.topk(PEAKS, dim=0)
            top_j = at.gather(0, order)
        length += len(tokens) - 1
    if length != len(states) or not torch.all(top_p.sum(0) > 0):
        raise ValueError("A non-copy posterior witness does not match its registered window")
    return top_j.T.contiguous(), top_p.T.contiguous()


def conditional_covariance(model, tail, frames, plan, factor, whitened, protected):
    residual = complement(whitened, protected)
    ordinary = residual.T @ residual
    pilot = torch.zeros_like(ordinary)
    traces = {}
    for domain, states in frames.items():
        chosen, probability = highest_noncopy(model, tail, states, plan["fit"][domain])
        centered = states.float() - states.float().mean(0)
        white_states = torch.linalg.solve_triangular(factor, centered.T.contiguous(), upper=False).T
        white_states = complement(white_states, protected)
        weights = probability.sqrt()
        weights /= weights.sum()
        gradient = torch.empty_like(residual)
        for offset, (r, index, w) in enumerate(zip(residual.split(256), chosen.split(256), weights.split(256), strict=True)):
            sample = white_states[index]
            response = (r[:, None, :] * sample).sum(-1)
            gradient[offset*256:offset*256 + len(r)] = ((w * response)[:, :, None] * sample).sum(1)
        operand = residual.T @ gradient
        pilot.add_((operand + operand.T) * (0.5 / len(frames)))
        per_row = weights.sum(1)
        traces[domain] = {"states": len(states), "noncopy_highest_p_at_least_0.001": int((probability >= .001).sum()),
                          "effective_row_count": float(per_row.square().sum().reciprocal()),
                          "total_selected_probability": float(probability.sum())}
    healthy = all(x.isfinite().all() and x.norm() > 0 for x in (ordinary, pilot))
    if not healthy:
        raise ValueError("Invalid or zero first-order conditional covariance")
    combined = 0.75 * ordinary / ordinary.norm() + 0.25 * pilot / pilot.norm()
    return (combined + combined.T)*.5, traces


def factors(white, factor, directions):
    basis = torch.linalg.solve_triangular(factor.T.contiguous(), directions, upper=True).T.bfloat16().contiguous()
    kept = basis.float() @ factor
    normal = torch.linalg.cholesky(kept @ kept.T)
    coefficients = torch.cholesky_solve((white @ kept.T).T, normal).T.bfloat16().contiguous()
    err = (white - coefficients.float() @ kept).square().sum(1)
    return basis, coefficients, {"weighted_fraction_unexplained": float(err.sum() / white.square().sum()),
                                 "per_row_error_p99": float(err.quantile(.99)),
                                 "per_row_error_max": float(err.max())}


def check_complement(model, heads, tail, states, windows):
    result = {}
    for domain, value in states.items():
        selected, probability = highest_noncopy(model, tail, value, windows[domain])
        indices = torch.arange(len(tail), device=tail.device)[:, None].expand_as(selected)
        weights = probability.sqrt()
        weights /= weights.sum()
        errors = {name: [] for name in heads}
        for h in value.split(256):
            exact = model.lm_head(h).float().index_select(-1, tail)
            for name, head in heads.items():
                errors[name].append(exact - head(h).float().index_select(-1, tail))
        result[domain] = {"noncopy_p_at_least_0.001": int((probability >= .001).sum()), "arms": {}}
        for name, pieces in errors.items():
            errors_here = torch.cat(pieces)
            responses = errors_here[selected, indices]
            result[domain]["arms"][name] = {"conditional_sqrt_p_weighted_mse": float((responses.square() * weights).sum()),
                                            "conditional_sqrt_p_weighted_mae": float((responses.abs() * weights).sum()),
                                            "absolute_error_all_state_rows": float(errors_here.abs().mean())}
    return result


def build(plan, model, device):
    start = monotonic()
    old = witnesses.stored_head(witnesses.PARENT, device)
    tail = torch.tensor(plan["rare_ids"], device=device)
    if not old.logical_rows.argsort()[-len(tail):].equal(tail):
        raise ValueError("The common exact references and matched rows changed")
    frames, _ = first.capture(model, plan["fit"])
    if sum(map(len, frames.values())) != plan["fit_old_causal_rows"]:
        raise ValueError("Changed historical real input count")
    _, z = first.posterior(frames, model.lm_head.weight)
    truth = model.lm_head.weight[tail]
    factor = torch.linalg.cholesky(anchors.metric(frames))
    excluded = (old.weight[old.ancestors].float() * old.anchor_gains.float()[:, :, None]).sum(1)
    residual = (truth.float() - excluded) @ factor
    del excluded
    normal = residual.T @ residual
    _, eigenvectors = torch.linalg.eigh((normal+normal.T)*.5)
    shared_basis = eigenvectors[:, -PROTECTED:].contiguous()
    score, profile = conditional_covariance(model, tail, frames, plan, factor, residual, shared_basis)
    print("Non-copy native FIT candidate witness coverage", profile, flush=True)
    vals, dirs = torch.linalg.eigh(score)
    lower_directions = complement(dirs[:, -(RANK-PROTECTED):].T.contiguous(), shared_basis).T.contiguous()
    lower_directions = torch.linalg.qr(lower_directions, mode="reduced").Q
    revised = torch.cat((shared_basis, lower_directions), 1).contiguous()
    if vals[-(RANK-PROTECTED)].item() <= 0 or float((shared_basis.T @ lower_directions).abs().max()) > 1e-4:
        raise ValueError("Invalid selected conditional subspace")
    choices = {ROLES[0]: eigenvectors[:, -RANK:].contiguous(), ROLES[1]: revised}
    full = base.read(first.PARENT / first.accepted.MANIFEST)
    built, heads = {}, {}
    for role, directions in choices.items():
        basis, coef, geometry = factors(residual, factor, directions)
        values = {"lm_head.weight": old.weight, "lm_head.basis": basis, "lm_head.coefficients": coef,
                  "lm_head.anchor_gains": old.anchor_gains.detach(), "lm_head.bias": torch.zeros_like(old.bias)}
        tmp = anchors.AnchoredReadout(values, old.logical_rows, old.ancestors)
        moments = anchors.moments(frames, z, truth, tmp)
        values["lm_head.bias"] = first.correction(moments)[first.ROLES[1]]
        installed = full["physical_parameters"] - model.lm_head.weight.numel() + sum(t.numel() for t in values.values())
        if installed != plan["parameters"] or any(t.dtype != torch.bfloat16 or not t.isfinite().all() for t in values.values()):
            raise ValueError("Incorrect physical budget or invalid BF16 direction")
        with patch.object(first, "OUT", OUT):
            files = first.export(role, full, values, torch.cat((old.logical_rows, old.ancestors.flatten())).int(), installed)
        head = witnesses.stored_head(OUT / role, device)
        if any(not getattr(head, name).equal(getattr(old, name))
               for name in ("weight", "logical_rows", "ancestors", "anchor_gains")):
            raise ValueError("Canonical exact BF16 anchors or layout changed")
        heads[role] = head
        built[role] = {"manifest": files, "parameters": installed, "weight_geometry": geometry,
                       "safetensors_bytes": sum(p.stat().st_size for p in (OUT / role).glob("*.safetensors"))}
        print("Materialized native conditional basis", role, built[role], flush=True)
        del moments
    checked, _ = first.capture(model, plan["check"])
    independent = check_complement(model, heads, tail, checked, plan["check"])
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                "fit_noncopy": profile, "roles": built, "check_noncopy": independent,
                "runtime_build_seconds": monotonic() - start})
    print("Same-budget independent first-use condition", independent, flush=True)


def run(plan, devices):
    with patch.multiple(previous, REPORT=REPORT, OUT=OUT, ROLES=ROLES, build=build):
        previous.run(plan, devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--devices", type=int, nargs=2, default=(1, 3))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Two distinct devices are required")
    devices = [torch.device(f"cuda:{i}") for i in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        fcntl.flock(locks.enter_context((REPORT / "run.lock").open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(devices)
        print("Frozen risk-weighted 1024 basis", shared.sha256(REPORT / "protocol.json"), flush=True)
        if args.stage == "run":
            for index in sorted(args.devices):
                lease = locks.enter_context((base.ROOT.parent / f"cuda{index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)


if __name__ == "__main__":
    main()
