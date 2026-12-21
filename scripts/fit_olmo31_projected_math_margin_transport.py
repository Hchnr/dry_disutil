"""Protect native pair margins while transporting an admitted projected head."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import capture_olmo31_projected_math_transport_guard as capture
from scripts import export_olmo31_projected_axes_larger_transfer as larger_export
from scripts import fit_olmo31_projected_math_axes as previous
from scripts.ifeval_run import sha, verify, write_json

BASELINE, PROGRAM, SOLVER, GUARD = previous.baseline, previous.PROGRAM, previous.SOLVER, previous.GUARD
REPORT, WORK = capture.REPORT, capture.WORK
LOCK = REPORT / "method.json"
ROLES = ("program_math_margin_transport", "program_math_hard_transport")
READ, SAVE = previous.READ, previous.SAVE


def freeze():
    source, previous_plan = previous.freeze()
    prior = READ(previous.RESULT)
    verify(previous.LOCK, prior["protocol_sha256"])
    verify(prior["weights"], prior["weights_sha256"])
    verify(prior["source_code_raw"], prior["source_code_raw_sha256"])
    captured = READ(capture.LOCK)
    for path, digest in captured["pins"].items():
        verify(path, digest)
    verify(capture.CASES, captured["cases_sha256"])
    if prior["removed_axes"] != 514 or captured["support"] != prior["support"]:
        raise ValueError("The seed and previously admitted orthogonal geometry changed")
    files = (Path(__file__), capture.LOCK, previous.LOCK, previous.RESULT, Path(prior["weights"]), Path(larger_export.__file__),
             Path(prior["source_code_raw"]), Path(SOLVER.__file__), Path("src/drydistill/ffn_margin_floor.py"))
    plan = {
        "pins": {str(path): sha(path) for path in files}, "roles": list(ROLES), "remove_axes": 514,
        "rounds": 28, "body_margin": .03125, "near_math_margin": .625, "retained_margin_fraction": .5,
        "bf16_padding": .0078125, "ridge": 2e-6, "active_code": 48, "active_math": 96, "active_pairs": 96,
        "maximum_total_relative_norm": .085, "maximum_correction_relative_norm": .040,
        "scope": "Start both arms from the exact admitted orthogonal head and keep its protected axes. "
                 "Fit only a minimal BF16 correction to the same original code actions and old strict histories, "
                 "plus strict arithmetic histories captured on frozen 0.466% and 1.612% compact backbones. "
                 "The margin arm additionally protects half the original native gap to every mutable-linked "
                 "competitor within .625 logits. Keep all previously successful development programs. "
                 "No evaluation bank is opened during construction or candidate selection.",
    }
    with (WORK / "method.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("The margin transport method or source changed after freezing")
        if not LOCK.exists():
            write_json(LOCK, plan)
    return source, previous_plan, prior, plan


def read_extra(device):
    math, witness, records = [], [], {}
    guard_plan = READ(capture.LOCK)
    for role in capture.PARENTS:
        for group in capture.GROUPS:
            path = REPORT / f"{role}_{group}_capture.json"
            receipt = READ(path)
            verify(capture.LOCK, receipt["protocol_sha256"])
            verify(receipt["bundle"], receipt["bundle_sha256"])
            verify(receipt["raw"], receipt["raw_sha256"])
            if (receipt["model"] != guard_plan["sources"][role]
                    or not all(span["strict"] and span["finish"] == "eos" for span in receipt["spans"])):
                raise ValueError("The additional native tape has a changed parent or contains non-strict states")
            with safe_open(receipt["bundle"], framework="pt", device="cpu") as frozen:
                if (frozen.metadata().get("protocol_sha256") != sha(capture.LOCK)
                        or frozen.metadata().get("role") != role or frozen.metadata().get("group") != group):
                    raise ValueError("Additional compact tape identity disagrees with its physical receipt")
                math.append(frozen.get_tensor("hidden").to(device))
                witness.append(frozen.get_tensor("related").to(device))
            if len(math[-1]) != len(witness[-1]) or len(math[-1]) != receipt["strict_states"]:
                raise ValueError("The additional compact state and score tapes are not aligned")
            records[f"{role}_{group}"] = {"receipt": str(path), "sha256": sha(path),
                                          "strict_states": receipt["strict_states"],
                                          "strict_trajectories": receipt["strict_trajectories"]}
    return torch.cat(math), torch.cat(witness), records


def accepted_code(model, source, cases, prior_paths):
    examples, expected = [], {}
    for group, items in prior_paths.items():
        by_id = {case["id"]: case for case in cases[group]}
        for item in items:
            if not item["strict"]:
                continue
            if item["interventions"] or item["finish"] != "eos":
                raise ValueError("Only naturally completed strict projected programs may become new guards")
            key, tokens = (group, item["id"]), item["tokens"]
            for t, token in enumerate(tokens):
                expected[(*key, t)] = token
            expected[(*key, len(tokens))] = None
            examples.append({"key": key, "ids": by_id[item["id"]]["input_ids"], "forced": tokens,
                             "record": set(range(len(tokens) + 1))})
    features, targets, edits, _ = PROGRAM.code_states(model, source, examples, expected, {})
    if edits.any():
        raise ValueError("The additional valid code paths must not contain substituted actions")
    return features, targets, len(examples)


def verify_tape(scores, ids, captured):
    if (not torch.equal(scores[:, :-1], captured[:, :-4])
            or not torch.equal(scores[:, -1], captured[:, -1])
            or not torch.equal(ids[:, -1], captured[:, -2].long())
            or not torch.equal(SOLVER.winner_positions(scores, ids), captured[:, -4].long())):
        raise ValueError("Recomputed B8 original top scores differ from native stored arithmetic states")


def math_pairs(scores, ids, positions, width, near, retain):
    """Prefer fixed-head pair margins only where at least one token can move."""
    desired = ids.gather(1, positions[:, None])
    incumbent = scores.gather(1, positions[:, None])
    delta = incumbent - scores
    columns = torch.arange(ids.shape[1], device=ids.device)[None, :]
    mutable = (positions[:, None] < width) | (columns < width)
    mask = mutable & (ids != desired) & (delta > 0.) & (delta <= near)
    return torch.where(mask, delta * retain, torch.full_like(delta, -float("inf")))


def increment(active, keys, states, ids, desired, edge_gap, floors, correction, slots, padding):
    for i, k in keys:
        winner, runner = int(desired[i]), int(ids[i, k])
        vector = torch.zeros(len(slots), device=states.device)
        if winner in slots:
            vector[slots[winner]] += 1.
        if runner in slots:
            vector[slots[runner]] -= 1.
        if not vector.any():
            raise ValueError("An immutable pair cannot violate the readout correction")
        applied = float((vector @ correction) @ states[i].float())
        deficit = float(floors[i, k] - edge_gap[i, k])
        key = (i, k)
        bound = max(applied + deficit + padding, active.get(key, (None, -float("inf")))[1])
        active[key] = (vector, bound)


def projected_solve(active, states, basis, ridge):
    at = torch.tensor([i for i, _ in active], device=states.device)
    x = states[at].double()
    norm = x.norm(dim=1).clamp_min(1e-12)
    x /= norm[:, None]
    pairs = torch.stack([p for p, _ in active.values()])
    bounds = torch.tensor([v for _, v in active.values()], device=states.device, dtype=torch.float64)
    result, count = SOLVER.margin_floor_update(x, previous.project(x, basis), norm, pairs, bounds, ridge)
    return previous.project(result.double(), basis).float(), count


def focus(debt, start, end, limit):
    values, positions = debt[start:end].flatten().topk(min(limit, (end - start) * debt.shape[1]))
    columns = debt.shape[1]
    return [(start + index // columns, index % columns) for index in positions[values > 0].tolist()]


def fit_rows(plan, role, states, rows, original, seed, basis, head, reference, ids, desired, code_edits):
    ncode = len(code_edits)
    slot = {word: number for number, word in enumerate(rows.tolist())}
    pos = ids.eq(desired[:, None]).int().argmax(1)
    if not ids.gather(1, pos[:, None]).flatten().equal(desired):
        raise ValueError("A required winner does not appear in the vocabulary competition state")
    pair_floor = torch.full_like(reference, -float("inf"))
    if role == ROLES[0]:
        pair_floor[ncode:] = math_pairs(reference[ncode:], ids[ncode:], pos[ncode:], len(rows),
                                      plan["near_math_margin"], plan["retained_margin_fraction"])
    correction = torch.zeros_like(seed, dtype=torch.float32)
    original_norm = float(original.double().norm())
    active, trials = {}, []
    body_floor = torch.zeros(len(states), device=head.device)
    body_floor[:ncode][code_edits] = plan["body_margin"]
    duals = 0
    for step in range(plan["rounds"] + 1):
        candidate = (seed.float() + correction).bfloat16()
        head[rows] = candidate
        scores = SOLVER.shared_scores(states, head, rows, reference)
        gap, rival, wrong = GUARD.competing(scores, ids, desired, pos)
        missing = (gap < body_floor) | wrong
        edge_gap = scores.gather(1, pos[:, None]) - scores
        debt = pair_floor - edge_gap
        tight = int((debt > 0.).sum())
        norm = float((candidate.double() - original.double()).norm()) / original_norm
        moved = float((candidate.double() - seed.double()).norm()) / original_norm
        row = {"round": step, "body_unmet": int(missing[:ncode][code_edits].sum()),
               "protected_code_changed": int(wrong[:ncode][~code_edits].sum()), "math_winner_changed": int(wrong[ncode:].sum()),
               "math_near_margin_unmet": tight, "full_relative_norm": norm, "correction_relative_norm": moved,
               "constraints": len(active), "nonzero_duals": duals}
        print(role, row, flush=True)
        trials.append(row)
        if not missing.any() and not tight:
            qualified = norm <= plan["maximum_total_relative_norm"] and moved <= plan["maximum_correction_relative_norm"]
            return (candidate if qualified else None), trials, int(torch.isfinite(pair_floor).sum())
        if step == plan["rounds"]:
            break
        selected = focus(debt, ncode, len(states), plan["active_pairs"])
        floors = pair_floor.clone()
        for start, stop, cap in ((0, ncode, plan["active_code"]), (ncode, len(states), plan["active_math"])):
            at = torch.where(missing[start:stop])[0] + start
            order = (gap[at] - body_floor[at]).argsort(stable=True)
            at = at[order[:cap]]
            competitor = ids[at].eq(rival[at, None]).int().argmax(1)
            floors[at, competitor] = torch.maximum(floors[at, competitor], body_floor[at])
            selected.extend(zip(at.tolist(), competitor.tolist(), strict=True))
        increment(active, sorted(set(selected)), states, ids, desired, edge_gap, floors,
                  correction, slot, plan["bf16_padding"])
        correction, duals = projected_solve(active, states, basis, plan["ridge"])
    return None, trials, int(torch.isfinite(pair_floor).sum())


@torch.inference_mode()
def run(source, previous_plan, prior, plan, role, gpu):
    result = REPORT / f"{role}.json"
    if result.exists():
        verify(LOCK, READ(result)["protocol_sha256"])
        return
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    cases, archive, proofs, _ = PROGRAM.source_records()
    examples, choices, edits = PROGRAM.code_targets(previous_plan, cases, archive, proofs)
    model, tokenizer = PROGRAM.branch.load(source, device)
    code, desired_code, code_edits, support = PROGRAM.code_states(model, source, examples, choices, edits)
    rows = torch.tensor(support, device=device)
    if support != prior["support"] or int(code_edits.sum()) != 49:
        raise ValueError("The original source action or editable vocabulary coordinates changed")
    head = model.lm_head.weight
    original = head[rows].clone()
    with safe_open(prior["weights"], framework="pt", device="cpu") as checkpoint:
        if not torch.equal(checkpoint.get_tensor("row_ids"), rows.cpu()):
            raise ValueError("The initial projected intervention changed its column order")
        seed = checkpoint.get_tensor("rows").to(device)
    head[rows] = seed
    prior_paths = READ(prior["source_code_raw"])
    additional_code, additional_targets, protected_programs = accepted_code(model, source, cases, prior_paths)
    head[rows] = original
    code = torch.cat((code, additional_code))
    desired_code = torch.cat((desired_code, additional_targets))
    code_edits = torch.cat((code_edits, torch.zeros(len(additional_code), device=device, dtype=torch.bool)))
    old_math, _, old_hard, _, _ = BASELINE.arithmetic_states(previous_plan, device)
    basis, geometry = previous.basis_for(previous_plan, old_math, old_hard)
    compact_math, witness, receipts = read_extra(device)
    old_strict = old_math[old_hard]
    states = torch.cat((code, old_strict, compact_math))
    reference, ids = SOLVER.full_competition(states, head, rows)
    verify_tape(reference[-len(witness):], ids[-len(witness):], witness)
    winners = SOLVER.winner_positions(reference, ids)
    desired = torch.cat((desired_code, winners[len(code):]))
    final, trials, count_pairs = fit_rows(plan, role, states, rows, original, seed, basis, head, reference, ids,
                                         desired, code_edits)
    info = {"protocol_sha256": sha(LOCK), "role": role, "admitted": False, "trials": trials,
            "capture_receipts": receipts, "math_old_strict_states": len(old_strict),
            "math_new_strict_states": len(compact_math), "protected_code": int((~code_edits).sum()),
            "previous_projected_protected_programs": protected_programs, "body_choices": int(code_edits.sum()),
            "retained_near_margin_pairs": count_pairs, "basis": geometry, "support": support}
    if final is not None:
        head[rows] = final
        scores, native = PROGRAM.evaluate_source(model, tokenizer, source, cases, archive)
        before = {group: {x["id"] for x in items if x["strict"]} for group, items in prior_paths.items()}
        after = {group: {x["id"] for x in items if x["strict"]} for group, items in native.items()}
        admitted = all(before[group] <= after[group] for group in before) and not any(x["losses"] for x in scores.values())
        delta = final.double() - seed.double()
        total = final.double() - original.double()
        weight = WORK / f"{role}.safetensors"
        save_file({"row_ids": rows.cpu(), "rows": final.cpu()}, str(weight), metadata={"protocol_sha256": sha(LOCK)})
        raw = WORK / f"{role}_development_code.json"
        SAVE(raw, native)
        info |= {"admitted": admitted, "source_code": scores, "source_code_raw": str(raw),
                 "source_code_raw_sha256": sha(raw), "source_strict": sum(map(len, after.values())),
                 "source_lost_previous_projected": sum(len(before[g] - after[g]) for g in before),
                 "weights": str(weight), "weights_sha256": sha(weight), "correction_norm": float(delta.norm()),
                 "full_delta_norm": float(total.norm()),
                 "correction_projection_leakage": float((delta @ basis).norm() / delta.norm().clamp_min(1e-20))}
        print(role, "source", info["source_strict"], "qualifies", admitted, flush=True)
    write_json(result, info)


def export(role):
    construction = REPORT / f"{role}.json"
    proof = READ(construction)
    verify(LOCK, proof["protocol_sha256"])
    if not proof["admitted"]:
        raise ValueError("Only admitted BF16 transport models can be exported")
    with patch.multiple(BASELINE, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        BASELINE.export(role)


def export_larger(role):
    parent = REPORT / role / "checkpoints.json"
    if not parent.exists():
        export(role)
    verify(LOCK, READ(parent)["protocol_sha256"])
    name = f"{role}_larger_compact"
    out, scratch = REPORT / role / "larger_transfer", WORK / f"{role}_larger_transfer"
    pins = {key: value for key, value in larger_export.PINS.items() if key != larger_export.SOURCE}
    pins[parent] = sha(parent)
    with patch.multiple(larger_export, REPORT=out, WORK=scratch, BASE_ROLE=role, ROLE=name,
                        DEST=scratch / name, SOURCE=parent, LOCK=LOCK, CONSTRUCTION=REPORT / f"{role}.json",
                        CHECKPOINTS=out / "checkpoints.json", PINS=pins):
        larger_export.publish()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "export", "export-larger", "resume-compact", "resume-larger"))
    cli.add_argument("--role", choices=ROLES, default=ROLES[0])
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    if args.stage.startswith("resume-"):
        captured = READ(capture.LOCK)
        for path, digest in captured["pins"].items():
            verify(path, digest)
        verify(capture.CASES, captured["cases_sha256"])
        role = args.stage.removeprefix("resume-")
        rows = READ(capture.CASES)
        for group in capture.GROUPS:
            with torch.inference_mode():
                capture.record(captured, role, group, rows[group])
        return
    source, original, prior, plan = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.stage == "export":
        export(args.role)
    elif args.stage == "export-larger":
        export_larger(args.role)
    else:
        lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease")
        with lease_path.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            run(source, original, prior, plan, args.role, args.gpu)


if __name__ == "__main__":
    main()
