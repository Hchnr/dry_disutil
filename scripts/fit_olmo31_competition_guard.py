"""Learn static BF16 output rows under row-specific native arithmetic risk."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from scripts import fit_olmo31_program_margins as program
from scripts import olmo31_program_margin_compact as compact
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = program.REPORT / "competition_guard", program.WORK / "competition_guard"
LOCK = REPORT / "protocol.json"
CAPTURE = REPORT / "source"
GROUPS = ("math_canonical", "math_reordered")
ROLES = ("program_expanded_euclidean", "program_competition_guard")
READ, SAVE = program.READ, program.SAVE
solver, guard = program.solver, program.guard


def freeze():
    source, prior = program.freeze()
    records = {group: READ(CAPTURE / f"{group}_capture.json") for group in GROUPS}
    for record in records.values():
        verify(CAPTURE / "protocol.json", record["protocol_sha256"])
        verify(record["bundle"], record["bundle_sha256"])
        verify(record["raw"], record["raw_sha256"])
    files = [Path(__file__), program.LOCK, program.BUILD, program.WEIGHTS,
             CAPTURE / "protocol.json", *(CAPTURE / f"{g}_capture.json" for g in GROUPS)]
    settings = dict(prior)
    settings.update(rounds=24, active_code_per_round=64, active_math_per_round=96,
                    max_relative_row_norm=.075, metric_strength=32., gap_scale=.5,
                    minimum_strict_natural_trajectories=8)
    settings.update(pins={str(path): sha(path) for path in files}, capture=records,
                    roles=list(ROLES), source_code_anchor=READ(program.BUILD)["source_scores"][program.ROLES[0]],
                    scope="The two arms use the same old code source, native arithmetic states and hard BF16 floors. "
                    "Each risk metric uses distance between one editable row and its best distinct old rival. "
                    "Arithmetic trajectories contribute equal sample mass within each archived collection. "
                    "Fresh code and arithmetic scores are excluded from construction and admission.")
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != settings:
                raise ValueError("The frozen risk experiment changed")
        else:
            write_json(LOCK, settings)
    return source, settings


def trace_weights(spans, device):
    return torch.cat([torch.full((span["states"],), 1. / span["states"], device=device) for span in spans])


def arithmetic_states(plan, device):
    original, _ = guard.load_trace({"data": plan["archived_math"]}, device)
    original_spans = [span for group in guard.track.GROUPS for span in plan["archived_math"][group]["spans"]]
    weights = [trace_weights(original_spans, device)]
    if len(original) != len(weights[0]):
        raise ValueError("Archived arithmetic states are incomplete")
    hard = [torch.ones(len(original), device=device, dtype=torch.bool)]
    states, spans, witnesses = [original], [], []
    for group in GROUPS:
        record = plan["capture"][group]
        with safe_open(record["bundle"], framework="pt", device="cpu") as values:
            data = values.get_tensor("hidden").to(device)
            witnesses.append(values.get_tensor("related").to(device))
        group_spans = record["spans"]
        mass = trace_weights(group_spans, device)
        if data.dtype != original.dtype or len(mass) != len(data) or data.shape[1:] != original.shape[1:]:
            raise ValueError("New arithmetic capture changed the physical hidden representation")
        states.append(data)
        weights.append(mass)
        hard.append(torch.tensor([bool(span["strict"]) for span in group_spans
                                  for _ in range(span["states"])], device=device))
        spans.extend(group_spans)
    if sum(span["strict"] for span in spans) < plan["minimum_strict_natural_trajectories"]:
        raise ValueError("Too few completed source arithmetic trajectories for the hard guard")
    return torch.cat(states), torch.cat(weights), torch.cat(hard), spans, torch.cat(witnesses)


def competition_factors(states, base_logits, sample_mass, scale, strength):
    """Per-row precision I plus weighted covariance of native hidden directions."""
    unit = torch.nn.functional.normalize(states.float(), dim=1)
    top, order = base_logits.float().topk(2, dim=1)
    factors, summaries = [], []
    for row in range(base_logits.shape[1] - 1):
        opponent = torch.where(order[:, 0] == row, top[:, 1], top[:, 0])
        gap = (base_logits[:, row].float() - opponent).abs()
        mass = sample_mass / (1. + (gap / scale).square())
        weighted = unit * (strength * mass / mass.sum().clamp_min(1.)).sqrt()[:, None]
        precision = weighted.T @ weighted
        precision.diagonal().add_(1.)
        factors.append(torch.linalg.cholesky(precision))
        summaries.append({"effective_trajectories": float(mass.sum()), "within_half_logit": int((gap <= scale).sum()),
                          "precision_trace_over_identity": float(precision.diagonal().sum() - precision.shape[0])})
    return factors, summaries


def row_metric_update(active, states, factors, ridge):
    indices = torch.tensor([position for position, _ in active], device=states.device)
    features = states.index_select(0, indices).float()
    norms = features.norm(dim=1)
    unit = features / norms[:, None]
    directions = torch.stack([pair for pair, _ in active.values()])
    pair_norm = directions.norm(dim=1)
    directions = directions / pair_norm[:, None]
    rhs = torch.tensor([bound for _, bound in active.values()], device=states.device).double() / (norms * pair_norm)
    size = len(active)
    gram = torch.zeros((size, size), dtype=torch.float64, device=states.device)
    blocks = {}
    for row, factor in enumerate(factors):
        indices = torch.where(directions[:, row] != 0)[0]
        if len(indices):
            projected = torch.linalg.solve_triangular(factor, (unit[indices] * directions[indices, row, None]).T,
                                                      upper=False).double()
            gram[indices[:, None], indices[None, :]] += projected.T @ projected
            blocks[row] = (indices, projected)
    gram.diagonal().add_(ridge * gram.diagonal().mean())
    upper = torch.linalg.cholesky(gram).T.cpu().numpy()
    moved = solve_triangular(upper.T, rhs.cpu().numpy(), lower=True, check_finite=True)
    dual = torch.from_numpy(nnls(upper, moved, maxiter=20 * size)[0]).to(states.device)
    update = torch.zeros((len(factors), states.shape[1]), device=states.device)
    for row, (indices, projected) in blocks.items():
        projected_dual = (projected @ dual[indices]).float()
        update[row] = torch.linalg.solve_triangular(factors[row].T, projected_dual[:, None], upper=True).flatten()
    return update


def fit_rows(plan, states, n_code, code_edits, hard, head, rows, baseline, ids, desired, floor, factors):
    positions = ids.eq(desired[:, None]).int().argmax(1)
    if not torch.equal(ids.gather(1, positions[:, None]).flatten(), desired):
        raise ValueError("An action does not belong to the editable rows and best immutable competitor")
    old = head[rows].clone()
    slots = {token: i for i, token in enumerate(rows.tolist())}
    norm = float(old.float().norm())
    delta = torch.zeros_like(old, dtype=torch.float32)
    active, records = {}, []
    for iteration in range(plan["rounds"] + 1):
        current = (old.float() + delta).bfloat16()
        head[rows] = current
        piece = solver.shared_scores(states, head, rows, baseline)
        gap, rival, wrong = guard.competing(piece, ids, desired, positions)
        violation = hard & (wrong | (gap < floor))
        ratio = float((current.float() - old.float()).norm()) / norm
        log = {"step": iteration, "body_not_satisfied": int(violation[:n_code][code_edits].sum()),
               "code_guard_changed": int(wrong[:n_code][~code_edits].sum()),
               "hard_math_changed": int(violation[n_code:].sum()), "all_math_changed": int(wrong[n_code:].sum()),
               "relative_BF16_row_norm": ratio, "active_constraints": len(active)}
        print(log, flush=True)
        records.append(log)
        if not violation.any():
            return (current if ratio <= plan["max_relative_row_norm"] else None), records
        if iteration < plan["rounds"]:
            solver.take_constraints(active, violation, rival, desired, ids, slots, states, delta, floor, gap, n_code, plan)
            delta = (row_metric_update(active, states, factors, plan["ridge"]) if factors
                     else solver.solve(active, states, plan["ridge"])[0])
    return None, records


def observed_risk(states, math_mass, base, ids, candidate, rows, scale):
    n = len(states)
    base, ids = base[-n:], ids[-n:]
    top, order = base.float().topk(2, dim=1)
    applied = solver.shared_scores(states, candidate, rows, base)
    response = applied[:, :-1].float() - base[:, :-1].float()
    opponent = torch.where(order[:, :1] == torch.arange(len(rows), device=rows.device), top[:, 1:], top[:, :1])
    gap = (base[:, :-1].float() - opponent).abs()
    mass = math_mass[:, None] / (1. + (gap / scale).square())
    return {"weighted_response_rms": float(((mass * response.square()).sum() / mass.sum()).sqrt()),
            "near_margin_abs_change_p95": float(torch.quantile(response.abs()[gap <= scale], .95)),
            "argmax_changes": int((solver.winner_positions(base, ids) != solver.winner_positions(applied, ids)).sum())}


@torch.inference_mode()
def fit(source, plan, device, role):
    result = REPORT / f"{role}.json"
    if result.exists():
        verify(LOCK, READ(result)["protocol_sha256"])
        return
    cases, archive, verified, _ = program.source_records()
    examples, expected, interventions = program.code_targets(plan, cases, archive, verified)
    model, tok = program.branch.load(source, device)
    code, needed, changes, support = program.code_states(model, source, examples, expected, interventions)
    math, mass, hard_math, spans, arithmetic_witness = arithmetic_states(plan, device)
    rows = torch.tensor(support, device=device)
    all_states = torch.cat((code, math))
    head = model.lm_head.weight
    logits, ids = solver.full_competition(all_states, head, rows)
    winners = solver.winner_positions(logits, ids)
    if not torch.equal(winners[:len(code)][~changes], needed[~changes]):
        raise ValueError("The native source code guard differs from the original top choices")
    new_start = len(all_states) - len(arithmetic_witness)
    if (arithmetic_witness.shape[1] != len(support) + 4
            or not torch.equal(logits[new_start:, :-1], arithmetic_witness[:, :-4])
            or not torch.equal(ids[new_start:, -1], arithmetic_witness[:, -2].long())
            or not torch.equal(logits[new_start:, -1], arithmetic_witness[:, -1])
            or not torch.equal(winners[new_start:], arithmetic_witness[:, -4].long())):
        raise ValueError("Recomputed B8 logits do not reproduce the freshly captured native competitors")
    desired = torch.cat((needed, winners[len(code):]))
    hard = torch.cat((torch.ones_like(changes), hard_math))
    floor = torch.zeros(len(all_states), device=device)
    floor[:len(code)][changes] = plan["target_body_margin"]
    factors, metrics = None, None
    if role == ROLES[1]:
        factors, metrics = competition_factors(math, logits[len(code):], mass, plan["gap_scale"], plan["metric_strength"])
    candidate, trials = fit_rows(plan, all_states, len(code), changes, hard, head, rows,
                                 logits, ids, desired, floor, factors)
    summary = {"protocol_sha256": sha(LOCK), "role": role, "admitted": False, "trials": trials,
               "body_choices": int(changes.sum()), "protected_code": int((~changes).sum()),
               "hard_math": int(hard_math.sum()), "all_math": len(math), "new_strict_arithmetic": sum(s["strict"] for s in spans),
               "support": support, "competition_factors": metrics, "new_native_B8_states_exact": len(arithmetic_witness)}
    if candidate is not None:
        path = WORK / f"{role}.safetensors"
        save_file({"row_ids": rows.cpu(), "rows": candidate.cpu()}, str(path), metadata={"protocol_sha256": sha(LOCK)})
        risk = observed_risk(math, mass, logits, ids, head, rows, plan["gap_scale"])
        saved = program.READ(program.BUILD)
        verify(program.WEIGHTS, saved["weights_sha256"])
        with safe_open(program.WEIGHTS, framework="pt", device="cpu") as prior:
            if not torch.equal(prior.get_tensor("row_ids"), rows.cpu()):
                raise ValueError("Initial and protected models have different row support")
            head[rows] = prior.get_tensor(program.ROLES[0]).to(device)
        prior_risk = observed_risk(math, mass, logits, ids, head, rows, plan["gap_scale"])
        head[rows] = candidate
        scores, native = program.evaluate_source(model, tok, source, cases, archive)
        count = sum(s["after"] for s in scores.values())
        accepted = count >= 14 and not any(s["losses"] for s in scores.values())
        raw = WORK / f"{role}_free_source.json"
        SAVE(raw, native)
        summary |= {"admitted": accepted, "source_code": scores, "weights": str(path), "weights_sha256": sha(path),
                    "arithmetic_risk": risk, "original_program_arithmetic_risk": prior_risk,
                    "source_code_raw": str(raw), "source_code_raw_sha256": sha(raw)}
        print(role, count, accepted, risk, prior_risk, flush=True)
    write_json(result, summary)


def export(role):
    trial = REPORT / f"{role}.json"
    proof = READ(trial)
    verify(LOCK, proof["protocol_sha256"])
    if not proof["admitted"]:
        raise ValueError("The fit did not pass unforced development code and native arithmetic guards")
    verify(proof["weights"], proof["weights_sha256"])
    dense_parent = READ(program.branch.fitted.SOURCE)
    with safe_open(proof["weights"], framework="pt", device="cpu") as tensor:
        row_ids, values = tensor.get_tensor("row_ids"), tensor.get_tensor("rows")
    dense = program.sparse.publish_sparse(dense_parent["path"], WORK / role,
                                          dense_parent["shards"] | dense_parent["sidecars"],
                                          row_ids, values, dense_parent["parameters"])
    parent = READ(compact.parent.REPORT / "physical_audit.json")
    verify(compact.parent.LOCK, parent["protocol_sha256"])
    plan = {"old_compact": {"checkpoint": parent["checkpoint"], "model_sha256": parent["model_sha256"],
                            "physical_parameters": parent["physical_parameters"], "files": parent["model_and_tokenizer_files"]},
            "dense_static": dense | {"source_path": dense_parent["path"]}, "row_ids": row_ids.tolist(),
            "tokenizer_sha256": dense_parent["sidecars"]["tokenizer.json"]}
    target, folder = WORK / f"{role}_compact", REPORT / role
    folder.mkdir(exist_ok=True)
    with patch.multiple(compact.native, REPORT=folder, WORK=WORK, LOCK=LOCK, DEST=target):
        compact.native.materialize(plan)
    packed = target / compact.native.MODEL
    dense_file = Path(dense["path"]) / dense["rewritten_shard"]
    start, stop, shape, _ = compact.native.head_extent(packed)
    other_start, other_stop, other_shape, _ = compact.native.head_extent(dense_file)
    if shape != other_shape or stop - start != other_stop - other_start:
        raise ValueError("The transported head shapes differ")
    compact_record = READ(folder / "physical_audit.json")
    head_sha = compact.native.verify_heads(packed, start, dense_file, other_start, stop - start)
    receipt = {"protocol_sha256": sha(LOCK), "construction_sha256": sha(trial), "identical_full_head_sha256": head_sha,
               "models": {role: dense, f"{role}_compact": {"path": str(target),
                           "parameters": compact_record["physical_parameters"],
                           "shards": {packed.name: compact_record["model_sha256"]}}}}
    path = folder / "checkpoints.json"
    if path.exists() and READ(path) != receipt:
        raise ValueError("Checkpoint identity changed under a registered role")
    write_json(path, receipt)
    print(path, sha(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "export"))
    parser.add_argument("--role", choices=ROLES, default=ROLES[1])
    parser.add_argument("--gpu", type=int, default=4)
    args = parser.parse_args()
    source, plan = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.stage == "export":
        export(args.role)
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", args.gpu)
        torch.cuda.set_device(device)
        with (program.dev.ROOT_WORK / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fit(source, plan, device, args.role)


if __name__ == "__main__":
    main()
