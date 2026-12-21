"""Compare exposure-based and small-gap protection at equal unlabeled probe budgets."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import capture_olmo31_unlabeled_readout_probes as probes
from scripts import fit_olmo31_projected_math_margin_transport as previous
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = probes.REPORT, probes.WORK
LOCK = REPORT / "fit_protocol.json"
ROLES = ("program_unlabeled_exposure", "program_unlabeled_small_gap")
SEED = previous.REPORT / f"{previous.ROLES[0]}.json"
READ, SAVE = previous.READ, previous.SAVE
PROGRAM, SOLVER, GUARD = previous.PROGRAM, previous.SOLVER, previous.GUARD


def freeze():
    capture, _ = probes.freeze()
    source, baseline, old_projection, old_method = previous.freeze()
    seed = READ(SEED)
    verify(previous.LOCK, seed["protocol_sha256"])
    verify(seed["weights"], seed["weights_sha256"])
    verify(seed["source_code_raw"], seed["source_code_raw_sha256"])
    if not seed["admitted"] or capture["support"] != seed["support"]:
        raise ValueError("Only a verified fixed-support BF16 margin head can seed these controls")
    paths = (Path(__file__), probes.LOCK, previous.LOCK, SEED, Path(seed["weights"]),
             Path(seed["source_code_raw"]), Path(previous.__file__))
    plan = {"pins": {str(p): sha(p) for p in paths}, "roles": list(ROLES), "rounds": 32,
            "window": 384, "near_limit": .625, "margin_fraction": .5,
            "max_correction_relative_norm": .025, "max_total_relative_norm": .085,
            "rank_exposure": "largest(half_parent_gap - seed_gap); earliest (state,column) for ties",
            "rank_small_gap": "smallest(parent_gap); earliest (state,column) for ties",
            "scope": "Same admitted head, 514-axis orthogonal complement, exact historical guards, code replay, "
                     "and at most one new guard per trajectory per 384-token window. The exposure arm uses the "
                     "frozen seed's deficit toward the half-parent gap. The control ranks the same eligible "
                     "pairs by the unmodified parent gap alone. Hold the six unlabeled audit questions out of "
                     "both fits. Admit both arms independently, without reading any external benchmark."}
    with (WORK / "fit.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not LOCK.exists():
            write_json(LOCK, plan)
        if READ(LOCK) != plan:
            raise ValueError("The equal-budget probe protocol changed after freezing")
    return (source, baseline, old_projection, old_method, seed, plan)


def probe_rows(plan, head, rows, original, seed):
    arrays, receipts = [], {}
    for body, view in probes.DEVICES:
        path = REPORT / f"{body}_{view}.json"
        captured = READ(path)
        verify(probes.LOCK, captured["protocol_sha256"])
        verify(captured["bundle"], captured["bundle_sha256"])
        with safe_open(captured["bundle"], framework="pt", device="cpu") as tape:
            if tape.metadata() != {"protocol_sha256": sha(probes.LOCK), "body": body, "view": view}:
                raise ValueError("Native development prefix tape does not match its receipt")
            h, native = (tape.get_tensor(k).to(head.device) for k in ("hidden", "native"))
        head[rows] = original
        base, ids = SOLVER.full_competition(h, head, rows)
        previous.verify_tape(base, ids, native)
        target = native[:, -4].long()
        position = ids.eq(target[:, None]).int().argmax(1)
        original_gap = base.gather(1, position[:, None]) - base
        floors = previous.math_pairs(base, ids, position, len(rows), plan["near_limit"], plan["margin_fraction"])
        head[rows] = seed
        edited = SOLVER.shared_scores(h, head, rows, base)
        seed_gap = edited.gather(1, position[:, None]) - edited
        eligible = torch.isfinite(floors)
        rank = {ROLES[0]: (floors - seed_gap).masked_fill(~eligible, -torch.inf),
                ROLES[1]: (-original_gap).masked_fill(~eligible, -torch.inf)}
        picks = {r: [] for r in ROLES}
        covered = 0
        for span in captured["spans"]:
            if span["part"] != "fit":
                continue
            start, stop = span["offset"], span["offset"] + span["length"]
            for lo in range(start, stop, plan["window"]):
                hi = min(lo + plan["window"], stop)
                if not eligible[lo:hi].any():
                    continue
                covered += 1
                for role in ROLES:
                    pos = int(rank[role][lo:hi].argmax())
                    picks[role].append((lo + pos // floors.shape[1], pos % floors.shape[1]))
        if not covered or any(len(p) != covered for p in picks.values()):
            raise ValueError("The probe budgets differ across ranking methods")
        receipts[f"{body}_{view}"] = sha(path)
        arrays.append((body, view, h, base, ids, target, eligible, floors, picks, captured["spans"], seed_gap))
    head[rows] = original
    return arrays, receipts


def selected_probes(arrays, role):
    states, scores, ids, targets, bounds = [], [], [], [], []
    summaries = {}
    for body, view, h, base, all_ids, target, _, floors, picks, _, seed_gap in arrays:
        pair = torch.tensor(picks[role], device=h.device)
        i, j = pair.unbind(1)
        limited = torch.full_like(base[i], -torch.inf)
        limited[torch.arange(len(i), device=h.device), j] = floors[i, j]
        for collection, value in zip((states, scores, ids, targets, bounds),
                                     (h[i], base[i], all_ids[i], target[i], limited), strict=True):
            collection.append(value)
        summaries[f"{body}_{view}"] = {"pairs": len(i), "seed_unmet": int((floors[i, j] > seed_gap[i, j]).sum()),
                                       "selected_by_both": len(set(picks[ROLES[0]]) & set(picks[ROLES[1]]))}
    return tuple(torch.cat(x) for x in (states, scores, ids, targets, bounds)), summaries


def solve(plan, old_method, role, head, rows, original, seed, basis, states, reference, ids, desired, floors, edits):
    ncode = len(edits)
    pos = ids.eq(desired[:, None]).int().argmax(1)
    if not ids.gather(1, pos[:, None]).flatten().equal(desired):
        raise ValueError("One of the guarded winners is outside the exact token competition")
    slot = {word: number for number, word in enumerate(rows.tolist())}
    floor = torch.zeros(len(states), device=head.device)
    floor[:ncode][edits] = old_method["body_margin"]
    active, history = {}, []
    correction = torch.zeros_like(seed, dtype=torch.float32)
    original_norm = float(original.double().norm())
    anchor = len(states) - plan["selected_count"]
    for iteration in range(plan["rounds"] + 1):
        result = (seed.float() + correction).bfloat16()
        head[rows] = result
        candidate = SOLVER.shared_scores(states, head, rows, reference)
        gap, rival, wrong = GUARD.competing(candidate, ids, desired, pos)
        edge_gap = candidate.gather(1, pos[:, None]) - candidate
        missing, debt = wrong | (gap < floor), floors - edge_gap
        full = float((result.double() - original.double()).norm()) / original_norm
        relative = float((result.double() - seed.double()).norm()) / original_norm
        elapsed = {"iteration": iteration, "active": len(active), "code_unmet": int(missing[:ncode].sum()),
                   "historical_winner_unmet": int(missing[ncode:anchor].sum()),
                   "new_winner_unmet": int(missing[anchor:].sum()), "pair_unmet": int((debt > 0).sum()),
                   "new_pair_unmet": int((debt[anchor:] > 0).sum()),
                   "relative_correction": relative, "relative_total": full}
        history.append(elapsed)
        print(role, elapsed, flush=True)
        if not missing.any() and not (debt > 0).any():
            allowed = full <= plan["max_total_relative_norm"] and relative <= plan["max_correction_relative_norm"]
            return (result if allowed else None), history
        if iteration == plan["rounds"]:
            break
        extra_floor = floors.clone()
        selected = previous.focus(debt, ncode, len(states), 96)
        for lo, hi, cap in ((0, ncode, 48), (ncode, len(states), 96)):
            at = torch.where(missing[lo:hi])[0] + lo
            at = at[(gap[at] - floor[at]).argsort(stable=True)[:cap]]
            challenger = ids[at].eq(rival[at, None]).int().argmax(1)
            extra_floor[at, challenger] = torch.maximum(extra_floor[at, challenger], floor[at])
            selected.extend(zip(at.tolist(), challenger.tolist(), strict=True))
        previous.increment(active, sorted(set(selected)), states, ids, desired, edge_gap, extra_floor,
                           correction, slot, old_method["bf16_padding"])
        correction, _ = previous.projected_solve(active, states, basis, old_method["ridge"])
    return None, history


def audit_probes(arrays, head, rows, seed, learned):
    counts = {part: {"states": 0, "pairs": 0, "seed_half_gap_unmet": 0, "learned_half_gap_unmet": 0,
                     "seed_top_changed": 0, "learned_top_changed": 0, "paths": 0} for part in ("fit", "audit")}
    for _, _, hidden, base, ids, target, eligible, floors, _, spans, seed_gap in arrays:
        head[rows] = seed
        seed_winner = SOLVER.winner_positions(SOLVER.shared_scores(hidden, head, rows, base), ids)
        head[rows] = learned
        scored = SOLVER.shared_scores(hidden, head, rows, base)
        pos = ids.eq(target[:, None]).int().argmax(1)
        after = scored.gather(1, pos[:, None]) - scored
        winner = SOLVER.winner_positions(scored, ids)
        for span in spans:
            sl = slice(span["offset"], span["offset"] + span["length"])
            stat = counts[span["part"]]
            stat["paths"] += 1
            stat["states"] += span["length"]
            stat["pairs"] += int(eligible[sl].sum())
            stat["seed_half_gap_unmet"] += int((floors[sl] > seed_gap[sl]).sum())
            stat["learned_half_gap_unmet"] += int((floors[sl] > after[sl]).sum())
            stat["seed_top_changed"] += int((seed_winner[sl] != target[sl]).sum())
            stat["learned_top_changed"] += int((winner[sl] != target[sl]).sum())
    return counts


@torch.inference_mode()
def run(frozen, role, gpu):
    source, baseline, projection, old_method, seed_record, plan = frozen
    result = REPORT / f"{role}.json"
    if result.exists():
        verify(LOCK, READ(result)["protocol_sha256"])
        return
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    cases, archive, proofs, _ = PROGRAM.source_records()
    examples, choices, edits = PROGRAM.code_targets(baseline, cases, archive, proofs)
    model, tokenizer = PROGRAM.branch.load(source, device)
    code, desired_code, edits_code, support = PROGRAM.code_states(model, source, examples, choices, edits)
    if support != projection["support"] or int(edits_code.sum()) != 49:
        raise ValueError("The original required code actions changed")
    rows = torch.tensor(support, device=device)
    head = model.lm_head.weight
    original = head[rows].clone()
    with safe_open(seed_record["weights"], framework="pt", device="cpu") as sf:
        if not sf.get_tensor("row_ids").equal(rows.cpu()):
            raise ValueError("Seed has inconsistent physical row order")
        seed = sf.get_tensor("rows").to(device)
    head[rows] = seed
    prior_paths = READ(seed_record["source_code_raw"])
    h, y, protected = previous.accepted_code(model, source, cases, prior_paths)
    head[rows] = original
    code, desired_code = torch.cat((code, h)), torch.cat((desired_code, y))
    edits_code = torch.cat((edits_code, torch.zeros(len(h), device=device, dtype=torch.bool)))
    old_math, _, strict, _, _ = previous.BASELINE.arithmetic_states(baseline, device)
    basis, geometry = previous.previous.basis_for(baseline, old_math, strict)
    compact, witness, historical_pins = previous.read_extra(device)
    history = torch.cat((code, old_math[strict], compact))
    scores, ids = SOLVER.full_competition(history, head, rows)
    previous.verify_tape(scores[-len(witness):], ids[-len(witness):], witness)
    old_y = SOLVER.winner_positions(scores[len(code):], ids[len(code):])
    old_pos = ids[len(code):].eq(old_y[:, None]).int().argmax(1)
    candidate_floor = torch.full_like(scores, -torch.inf)
    candidate_floor[len(code):] = previous.math_pairs(scores[len(code):], ids[len(code):], old_pos, len(rows),
                                                      old_method["near_math_margin"], old_method["retained_margin_fraction"])
    bundles, capture_pins = probe_rows(plan, head, rows, original, seed)
    (new_h, new_r, new_ids, new_y, new_bounds), selection = selected_probes(bundles, role)
    fit_args = (torch.cat((history, new_h)), torch.cat((scores, new_r)), torch.cat((ids, new_ids)),
                torch.cat((desired_code, old_y, new_y)), torch.cat((candidate_floor, new_bounds)), edits_code)
    final, trials = solve(plan | {"selected_count": len(new_h)}, old_method, role, head, rows, original, seed,
                          basis, *fit_args)
    info = {"protocol_sha256": sha(LOCK), "role": role, "admitted": False, "trials": trials,
            "capture_sha256": capture_pins, "historical_capture": historical_pins, "basis": geometry,
            "selection": selection, "selected_pairs": len(new_h), "protected_programs": protected, "support": support}
    if final is not None:
        info["probe_audit"] = audit_probes(bundles, head, rows, seed, final)
        quality, refreshed = PROGRAM.evaluate_source(model, tokenizer, source, cases, archive)
        before = {g: {x["id"] for x in xs if x["strict"]} for g, xs in prior_paths.items()}
        after = {g: {x["id"] for x in xs if x["strict"]} for g, xs in refreshed.items()}
        weight = WORK / f"{role}.safetensors"
        save_file({"row_ids": rows.cpu(), "rows": final.cpu()}, str(weight), metadata={"protocol_sha256": sha(LOCK)})
        raw = WORK / f"{role}_development_code.json"
        SAVE(raw, refreshed)
        info |= {"admitted": all(before[g] <= after[g] for g in before) and not any(x["losses"] for x in quality.values()),
                 "weights": str(weight), "weights_sha256": sha(weight), "source_code": quality,
                 "source_code_raw": str(raw), "source_code_raw_sha256": sha(raw), "strict_code": sum(map(len, after.values()))}
        print(role, info["admitted"], info["strict_code"], info["probe_audit"], flush=True)
    write_json(result, info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "export"))
    cli.add_argument("--role", choices=ROLES, default=ROLES[0])
    cli.add_argument("--gpu", type=int, default=2)
    args = cli.parse_args()
    frozen = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.stage == "fit":
        lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease")
        with lease_path.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            run(frozen, args.role, args.gpu)
    else:
        with patch.multiple(previous, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            previous.export(args.role)
