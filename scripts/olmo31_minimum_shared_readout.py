"""Reconstruct only the shared-row edit required by native code and math competition."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.ffn_margin_floor import margin_floor_update
from scripts import fit_olmo31_long_math_guard as long
from scripts.ifeval_run import sha, verify, write_json

REPORT = long.REPORT / "minimum_shared_readout"
WORK = long.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "construction.json"
MODELS = REPORT / "physical.json"
BUNDLE = WORK / "rows.safetensors"
SHARED = (369, 422, 2860)
ROLES = ("minimum_shared", "collinear_shared")


def freeze():
    base, plan, source = long.freeze()
    built = long.READ(long.BUILD)
    if not built["admitted"]:
        raise ValueError("The long-trajectory construction must already be admitted")
    verify(long.BUNDLE, built["tensor_bundle_sha256"])
    verify(built["source_code_raw"], built["source_code_sha256"])
    paths = (Path(__file__), long.LOCK, long.BUILD, long.BUNDLE, long.parent.phase.LOCK,
             long.parent.phase.ROWS, Path(built["source_code_raw"]),
             Path("src/drydistill/ffn_margin_floor.py"))
    protocol = {
        "pins": {str(path): sha(path) for path in paths},
        "shared": list(SHARED),
        "code_margin_ceiling": .125,
        "active_code_per_round": 48,
        "active_math_per_round": 64,
        "rounds": 14,
        "ridge": 1e-6,
        "bf16_padding": .0078125,
        "maximum_norm_fraction": 1.,
        "max_row_squared_dose_error": .005,
        "dose_scale_bisection_steps": 32,
        "scope": (
            "Restore three shared rows of the original single-row Math-forward checkpoint. "
            "Keep the other 22 registered output rows at their frozen long-guard value. "
            "Reconstruct the minimum-norm three-row change that protects all source code "
            "histories (including full strict paths) and all complete successful source "
            "math histories. Use original B8 full-vocabulary competition and no new data. "
            "The collinear control keeps the prior per-row direction with the same real "
            "BF16 dose from Math-forward. Only development outcomes determine admission. "
            "No independently authored arithmetic is read by this program."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCK.exists() and long.READ(LOCK) != protocol:
        raise ValueError("The reconstructed shared readout protocol changed")
    if not LOCK.exists():
        write_json(LOCK, protocol)
    return base, plan, source, built, protocol


def pull_code_traces(model, base, built, device):
    phase_base, _ = long.parent.phase.freeze()
    inputs = long.READ(long.parent.phase.ROWS)
    outcomes = long.READ(built["source_code_raw"])
    items = []
    expected = []
    for wording, results in outcomes.items():
        prompts = {q["id"]: q["input_ids"] for q in inputs[wording]}
        for row in results:
            if row["strict"] and row["strict_format"]:
                key = (wording, row["id"])
                tokens = row["tokens"]
                items.append({
                    "key": key, "ids": prompts[row["id"]], "forced": tokens,
                    "record": set(range(len(tokens)+1)),
                })
                expected.extend(tokens)
                expected.append(None)
    captures = long.parent.trace_cases(model, phase_base["shape"]["fresh"], base["batch"], items)
    histories = torch.stack([
        captures[item["key"], position][0]
        for item in items for position in range(len(item["forced"])+1)
    ])
    if len(histories) != len(expected):
        raise ValueError("Did not capture exactly the successful code decisions and final stops")
    allowed_stops = torch.tensor(base["stops"], device=device)
    terminal = torch.tensor([i for i, v in enumerate(expected) if v is None], device=device)
    written = torch.tensor([-1 if v is None else v for v in expected], device=device)
    return histories, written, terminal, allowed_stops, len(items)


def full_competition(states, head, indices):
    mutable, fixed_scores, fixed_ids = [], [], []
    for piece in states.split(128):
        scores = long.linear_b8(piece, head)
        mutable.append(scores.index_select(1, indices))
        scores[:, indices] = -torch.inf
        best, ids = scores.max(1)
        fixed_scores.append(best)
        fixed_ids.append(ids)
    scores = torch.cat([torch.cat(mutable), torch.cat(fixed_scores)[:, None]], dim=1)
    ids = torch.cat([indices.expand(len(states), -1), torch.cat(fixed_ids)[:, None]], dim=1)
    return scores, ids


def winner_positions(scores, ids):
    best = scores.amax(dim=1, keepdim=True)
    masked = ids.masked_fill(scores != best, torch.iinfo(ids.dtype).max)
    return masked.amin(1)


def desired_rows(reference, ids, math_winner, n_code, margin_ceiling):
    desired = winner_positions(reference, ids)
    if not torch.equal(desired[n_code:], math_winner):
        raise ValueError("The long guard no longer reproduces all source math actions")
    pos = ids.eq(desired[:, None]).int().argmax(1)
    gap, _, wrong = long.competing(reference, ids, desired, pos)
    if wrong.any():
        raise ValueError("Invalid reconstructed reference competition")
    floor = torch.zeros_like(gap)
    floor[:n_code] = gap[:n_code].clamp(0, margin_ceiling)
    return desired, pos, floor


def take_constraints(active, violators, rival, desired, ids, slots, h, delta, floor, gap,
                     n_code, protocol):
    fresh = []
    for start, stop, limit in (
        (0, n_code, protocol["active_code_per_round"]),
        (n_code, len(gap), protocol["active_math_per_round"]),
    ):
        at = torch.where(violators[start:stop])[0] + start
        worst = (gap[at]-floor[at]).argsort(stable=True)
        fresh.extend(at[worst[:limit]].tolist())
    if not fresh:
        return
    for i in fresh:
        target, other = int(desired[i]), int(rival[i])
        if int((ids[i]==other).sum()) != 1:
            raise ValueError("Invalid native runner")
        direction = torch.zeros(len(slots), device=h.device)
        if target in slots:
            direction[slots[target]] += 1
        if other in slots:
            direction[slots[other]] -= 1
        if not direction.any():
            raise ValueError("A violation is unrelated to the editable rows")
        local = float((direction @ delta) @ h[i].float())
        proposed = local + float(floor[i]-gap[i]) + protocol["bf16_padding"]
        old = active.get((i, other), (None, -float("inf")))[1]
        active[i, other] = direction, max(proposed, old)


def solve(active, h, ridge):
    on = torch.tensor([key[0] for key in active], device=h.device)
    x = h.index_select(0, on).double()
    scale = x.norm(dim=1).clamp_min(1e-12)
    x = x / scale[:, None]
    directions = torch.stack([d for d, _ in active.values()])
    bounds = torch.tensor([b for _, b in active.values()], device=h.device)
    return margin_floor_update(x, x, scale, directions, bounds, ridge)


def shared_scores(h, head, rows, previous):
    changed = long.native_rows(h, head, rows)
    return torch.cat([changed, previous[:, -1:]], dim=1)


def summarize(scores, ids, desired, target_pos, floor, n_code):
    gap, rival, wrong = long.competing(scores, ids, desired, target_pos)
    violators = wrong | (gap < floor)
    stats = {
        "code_changed": int(wrong[:n_code].sum()),
        "code_floor_violations": int(violators[:n_code].sum()),
        "math_changed": int(wrong[n_code:].sum()),
        "math_floor_violations": int(violators[n_code:].sum()),
    }
    return stats, gap, rival, violators


def matched_control(original, reference, candidate, protocol):
    output, table = original.clone(), []
    tolerance = protocol["max_row_squared_dose_error"]
    for i, (o, a, c) in enumerate(zip(original, reference, candidate, strict=True)):
        baseline = o.float()
        direction = a.float()-baseline
        target = float((c.float()-baseline).square().sum())
        low, high = 0., max(1., (target/float(direction.square().sum()))**.5 * 2.)
        lo_row, hi_row = o, (baseline+high*direction).bfloat16()
        for _ in range(protocol["dose_scale_bisection_steps"] if target else 0):
            scale = (low+high)*.5
            row = (baseline+scale*direction).bfloat16()
            if float((row.float()-baseline).square().sum()) <= target:
                low, lo_row = scale, row
            else:
                high, hi_row = scale, row
        row = lo_row.clone()
        actual = float((row.float()-baseline).square().sum())
        increments = (hi_row.float()-baseline).square() - (lo_row.float()-baseline).square()
        if abs(actual-target) > tolerance*target:
            for coordinate in torch.where(increments>0)[0].tolist():
                change = float(increments[coordinate])
                if abs(actual+change-target) < abs(actual-target):
                    row[coordinate] = hi_row[coordinate]
                    actual += change
        actual = float((row.float()-baseline).square().sum())
        if abs(actual-target) > tolerance*target:
            raise ValueError(f"Cannot match BF16 dose for {SHARED[i]}: {target=} {actual=}")
        output[i] = row
        table.append({"row": SHARED[i], "candidate": target, "control": actual, "scale_below": low,
                      "scale_above": high, "lattice_ties_shifted": int((row != lo_row).sum())})
    return output, table


@torch.inference_mode()
def fit(base, plan, frozen_data, built, protocol, device):
    if RESULT.exists():
        verify(LOCK, long.READ(RESULT)["protocol_sha256"])
        return
    model, _ = long.parent.study.load(base, plan["source"], device)
    head = model.lm_head.weight
    ward, _, _, _ = long.guards(model, base)
    code, emitted, terminal, allowed, paths = pull_code_traces(model, base, built, device)
    math, archive = long.load_trace(frozen_data, device)
    hidden = torch.cat((ward, code, math))
    n_code = len(ward)+len(code)
    rows = torch.tensor(SHARED, device=device)
    offsets = [plan["support"].index(i) for i in SHARED]
    support = torch.tensor(plan["support"], device=device)
    original = head[rows].clone()
    with safe_open(long.BUNDLE, framework="pt", device="cpu") as bundle:
        if not torch.equal(bundle.get_tensor("row_ids"), support.cpu()):
            raise ValueError("The frozen long guard support changed")
        frozen = bundle.get_tensor("long_guard").to(device)
    head[support] = frozen
    reference, ids = full_competition(hidden, head, rows)
    target_math = archive[:, len(support)].long()
    desired, target_pos, floor = desired_rows(reference, ids, target_math, n_code,
                                               protocol["code_margin_ceiling"])
    program = desired[len(ward):n_code]
    if not torch.equal(program[emitted>=0], emitted[emitted>=0]) or not torch.isin(program[terminal], allowed).all():
        raise ValueError("The reference did not reproduce complete strict code paths")
    print("native trajectories", {"math": len(math), "code_decisions": len(code),
                                 "programs": paths, "other_protections": len(ward)}, flush=True)
    frozen_shared = frozen[offsets]
    code_math = {"n_code_guard": len(ward), "n_code_full": len(code), "n_code_paths": paths, "n_math": len(math)}
    norm = float((frozen_shared.float()-original.float()).norm())
    delta = torch.zeros_like(original, dtype=torch.float32)
    active, attempts, picked = {}, [], None
    for iteration in range(1+protocol["rounds"]):
        candidate = (original.float()+delta).bfloat16()
        head[rows] = candidate
        decision = shared_scores(hidden, head, rows, reference)
        stats, gap, rival, violated = summarize(decision, ids, desired, target_pos, floor, n_code)
        result_norm = float((candidate.float()-original.float()).norm())
        row_norms = (candidate.float()-original.float()).norm(dim=1).tolist()
        entry = {"iteration": iteration, **stats, "relative_norm": result_norm/norm,
                 "row_norms": row_norms, "active_before": len(active)}
        attempts.append(entry)
        print(entry, flush=True)
        if not violated.any() and result_norm <= norm*protocol["maximum_norm_fraction"]:
            picked = candidate
            break
        if iteration < protocol["rounds"] and violated.any():
            take_constraints(active, violated, rival, desired, ids,
                             {token: i for i, token in enumerate(SHARED)},
                             hidden, delta, floor, gap, n_code, protocol)
            delta, entry["positive_dual"] = solve(active, hidden, protocol["ridge"])
        else:
            break

    summary = {"protocol_sha256": sha(LOCK), "record_counts": code_math,
               "reference_shared_norm": norm, "attempts": attempts, "admitted": picked is not None}
    if picked is not None:
        save_file({"rows": picked.cpu()}, str(WORK / "frozen_fit_rows.safetensors"),
                  metadata={"protocol_sha256": sha(LOCK)})
        control, dose = matched_control(original, frozen_shared, picked, protocol)
        head[rows] = control
        scores = shared_scores(hidden, head, rows, reference)
        comparison, _, _, _ = summarize(scores, ids, desired, target_pos, floor, n_code)
        bundles = {}
        for name, payload in zip(ROLES, (picked, control), strict=True):
            arm = frozen.clone()
            arm[offsets] = payload
            bundles[name] = arm.cpu()
        save_file({"row_ids": support.cpu(), **bundles}, str(BUNDLE),
                  metadata={"protocol_sha256": sha(LOCK)})
        summary.update({"control": comparison, "dose": dose,
                        "bundle": str(BUNDLE), "bundle_sha256": sha(BUNDLE)})
    write_json(RESULT, summary)
    print(RESULT, summary["admitted"], flush=True)


def export(plan):
    result = long.READ(RESULT)
    verify(LOCK, result["protocol_sha256"])
    if not result["admitted"]:
        raise ValueError("No native reconstruction passed its development constraints")
    verify(BUNDLE, result["bundle_sha256"])
    source = long.READ(long.parent.study.transplant.REPORT / "portable_forward.json")
    written = {}
    with safe_open(BUNDLE, framework="pt", device="cpu") as rows:
        for role in ROLES:
            written[role] = long.physical.publish_sparse(
                Path(plan["source"]["path"]), WORK / f"standalone_{role}", source["shards_and_sidecars"],
                rows.get_tensor("row_ids"), rows.get_tensor(role), long.physical.PARAMETERS,
            )
    evidence = {"protocol_sha256": sha(LOCK), "construction_sha256": sha(RESULT), "models": written}
    if MODELS.exists() and long.READ(MODELS) != evidence:
        raise ValueError("The physical reconstructed checkpoints changed")
    write_json(MODELS, evidence)
    print(MODELS, sha(MODELS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "export"))
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    base, plan, data, built, protocol = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.stage == "export":
        export(plan)
    else:
        lease = long.parent.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent
        with (lease / f"cuda{args.gpu}.lease").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            fit(base, plan, data, built, protocol, device)
