"""Test donor-relative support for independently verified author-training unit actions."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_unit_action_support as strict
from scripts import probe_olmo31_unit_semantics as source
from scripts.ifeval_run import sha, verify, write_json

REPORT = source.REPORT / "donor_relative_action"
WORK = source.WORK / "donor_relative_action"
LOCK, OUT = REPORT / "protocol.json", REPORT / "witnesses.json"
FRAMES = WORK / "accepted_frames.pt"
HISTORICAL = source.original.REPORT.parent / "premature_rate_train" / "blind128"
HISTORICAL_RAW = source.original.WORK.parent.parent / "olmo31_gsm_train_blind128"
ARCHIVED_UNIT_CASES = {
    "gsm8k-author-train-317": "recurring_period",
    "gsm8k-author-train-6693": "recurring_period",
    "gsm8k-author-train-5914": "relative_percent",
    "gsm8k-author-train-6372": "multiple_binding",
}


def freeze():
    if LOCK.exists():
        plan = source.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    present = strict.freeze()
    author = source.read_author()
    other = source.read(HISTORICAL / "protocol.json")
    scores = source.read(HISTORICAL / "scores.json")
    archived_paths = {role: HISTORICAL_RAW / f"{role}.json" for role in source.ROLES}
    archive = {}
    for role, path in archived_paths.items():
        verify(path, scores["raw_sha256"][role])
        archive[role] = {q["id"]: q for q in source.read(path)["rows"]}
    cases = list(present["cases"])
    for q in other["cases"]:
        identifier = q["id"]
        if identifier not in ARCHIVED_UNIT_CASES:
            continue
        teachers = [r for r in source.ROLES[1:] if archive[r][identifier]["strict"]]
        i = q["author_row_index"]
        if q["question"] != author[i]["question"] or not teachers or archive["fixed_masked"][identifier]["strict"]:
            raise ValueError(f"Unverified historical unit candidate {identifier}")
        steps = []
        for expr, result in source.original.author.verified_steps(author[i]["answer"]).items():
            match = source.ATOM.fullmatch(expr)
            if match:
                a, op, b = match.groups()
                steps.append((str(Fraction(a)), op, str(Fraction(b)), result))
        cases.append({"id": identifier, "author_row_index": i, "question": q["question"], "gold": q["gold"],
                      "family": ARCHIVED_UNIT_CASES[identifier], "verified_author_steps": steps,
                      "input_ids": q["input_ids"], "strict_teachers": teachers, "archive": "blind128_author_train"})
    pins = [Path(__file__), strict.LOCK, source.LOCK, HISTORICAL / "protocol.json", HISTORICAL / "scores.json",
            *archived_paths.values()]
    plan = {"pins": {str(p): sha(p) for p in pins}, "cases": cases, "stops": present["stops"], "cap": present["cap"],
            "selection": {"max_rank": 12, "teacher_rank": 4, "donor_lift": 1.0, "recipient_gap": 6.0,
                          "max_prefix": 600, "attempts": 4},
            "scope": "Supplement the blind-hash source with four already known author-training semantic misses. "
                     "A verified intermediate numeric unit action needs a relative donor-vs-incumbent advantage "
                     "and feasible donor rank. This arm tests association with a donor and need not be chosen "
                     "by the donor on the recipient cache. Compare actual whole-answer source continuations "
                     "from an unchanged recipient prefix against a nearby competing one-token numeric action."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("relative-unit source lock", len(cases), sha(LOCK), flush=True)
    return plan


def candidate_positions(tok, case, trace, ranks, selection):
    complete = strict.PILOT.all_tokens(trace)
    decoded = tok.decode(complete, skip_special_tokens=False)
    answer = strict.ANSWER.search(decoded)
    offsets = strict.PILOT.text_offsets(tok, complete)
    semantics = strict.author_numbers(case)
    arithmetic = {}
    verifies = {strict.shared.canonical(*arc) for arc in case["verified_author_steps"]}
    for eq in strict.PILOT.operations(decoded, require_true=False):
        for a, op, b, c in verifies:
            valid = op == eq["op"] and ((a, b) == (eq["a"], eq["b"])
                                        or op in ("*", "+") and (b, a) == (eq["a"], eq["b"]))
            if valid and not eq["exact"]:
                span = strict.PILOT.literal_window(tok, offsets, complete, eq["c_span"])
                if span and len(span[1]) == 1:
                    arithmetic.setdefault(span[0], set()).add(c)
    positions = {}
    for i, incumbent in enumerate(complete[:selection["max_prefix"]]):
        value = strict.single(tok, incumbent)
        if value is None or i == 0:
            continue
        prefix = tok.decode(complete[:i], skip_special_tokens=False)
        if answer is not None and len(prefix) >= answer.start():
            break
        if i not in arithmetic and not strict.UNIT.search(prefix[-68:]):
            continue
        rank, scores = ranks[i]
        literal_candidates = [(token, strict.single(tok, token), scores[0] - score)
                              for token, score in zip(rank[:selection["max_rank"]],
                                                      scores[:selection["max_rank"]], strict=True) if token != incumbent]
        numeric = [(token, s, gap) for token, s, gap in literal_candidates
                   if s not in (None, case["gold"], value)]
        usable = []
        for token, s, gap in numeric:
            if s not in arithmetic.get(i, semantics) or gap > selection["recipient_gap"]:
                continue
            controls = [(other, abs(gap - ngap)) for other, ns, ngap in numeric if ns != s]
            if controls:
                foil, matching = min(controls, key=lambda x: x[1])
                usable.append({"offset": i, "native": incumbent, "target": token, "target_value": s,
                               "foil": foil, "gap": gap, "foil_gap_mismatch": matching,
                               "basis": "author_equation" if i in arithmetic else "author_unit_literal"})
        if usable:
            positions[i] = usable
    return positions


def donor_pool(donors, tok, case, trace, positions, selection):
    complete = strict.PILOT.all_tokens(trace)
    ids = case["input_ids"] + complete[:max(positions)]
    best = {}
    for role in case["strict_teachers"]:
        model, mtok = donors[role]
        if any(mtok.id_to_token(i) != tok.id_to_token(i) for i in set(ids)):
            continue
        idx = torch.tensor([len(case["input_ids"]) - 1 + p for p in positions], device=model.device)
        with olmo_layer_rope(model):
            logits = model(input_ids=torch.tensor([ids], device=model.device), logits_to_keep=idx,
                           use_cache=False).logits[0].float()
        for row, options in zip(logits, positions.values(), strict=True):
            for option in options:
                t, a = option["target"], option["native"]
                if mtok.id_to_token(t) != tok.id_to_token(t):
                    continue
                relative = float(row[t] - row[a]) + option["gap"]
                rank = int((row > row[t]).sum()) + 1
                key = (option["offset"], t)
                if relative >= selection["donor_lift"] and rank <= selection["teacher_rank"] and (
                    key not in best or relative > best[key]["donor_relative_lift"]
                ):
                    best[key] = option | {"teacher": role, "donor_relative_lift": relative, "donor_rank": rank}
    return sorted(best.values(), key=lambda x: (x["basis"] != "author_equation", x["donor_rank"],
                                               x["foil_gap_mismatch"], -x["donor_relative_lift"]))


@torch.inference_mode()
def run(plan, gpu):
    if OUT.exists():
        report = source.read(OUT)
        verify(LOCK, report["protocol_sha256"])
        verify(FRAMES, report["frame_sha256"])
        return report
    model_plan = source.freeze()
    retained, rows = {}, []
    with strict.BASE.models.leases.gpu_lease(gpu) as device:
        recipient, tok = strict.BASE.models.open_role(model_plan, "fixed_masked", device)
        donors = {role: strict.BASE.models.open_role(model_plan, role, device) for role in source.ROLES[1:]}
        with ExitStack() as stack:
            step = stack.enter_context(strict.NATIVE.steppable(recipient))
            donor_steps = {role: stack.enter_context(strict.NATIVE.steppable(net))
                           for role, (net, _) in donors.items()}
            for case in plan["cases"]:
                native, ranks, _ = strict.NATIVE.greedy_trace(step, tok, case, plan)
                trials, potential, id_ = [], [], case["id"]
                if not native["strict"]:
                    positions = candidate_positions(tok, case, native, ranks, plan["selection"])
                    if positions:
                        potential = donor_pool(donors, tok, case, native, positions, plan["selection"])
                    for choice in potential[:plan["selection"]["attempts"]]:
                        prefix = native["tokens"][:choice["offset"]]
                        state, bad = strict.shared.same_state_prefix(step, case, prefix, True)
                        teacher, _ = strict.shared.same_state_prefix(donor_steps[choice["teacher"]], case, prefix, False)
                        scores = teacher.logits[0, -1].float()
                        true_action, incumbent = choice["target"], choice["native"]
                        live_rank = int((scores > scores[true_action]).sum()) + 1
                        live_lift = float(scores[true_action] - scores[incumbent]) + choice["gap"]
                        choice = choice | {"live_donor_rank": live_rank, "live_donor_relative_lift": live_lift}
                        trial = {"option": choice}
                        trials.append(trial)
                        if state is None or live_rank > plan["selection"]["teacher_rank"] or (
                            live_lift < plan["selection"]["donor_lift"]
                        ):
                            trial["unverified_prefix"] = bad
                            continue
                        replay, _, _ = strict.PILOT.PROOF.branch_rollout(step, tok, case, plan, state, prefix, [])
                        if strict.PILOT.all_tokens(replay) != strict.PILOT.all_tokens(native):
                            trial["replay_changed"] = True
                            continue
                        positive, _, frames = strict.PILOT.PROOF.branch_rollout(
                            step, tok, case, plan, state, prefix, [true_action], capture=True)
                        foil, _, _ = strict.PILOT.PROOF.branch_rollout(step, tok, case, plan, state, prefix,
                                                                     [choice["foil"]])
                        trial.update(true=strict.PILOT.brief(positive), foil=strict.PILOT.brief(foil))
                        if positive["strict"] and not foil["strict"]:
                            retained[id_] = {"case": case, "prefix": prefix, "option": choice, "native": native,
                                             "release": positive, "foil": foil, "frames": frames}
                            break
                rows.append({"id": id_, "native": strict.PILOT.brief(native), "proposals": len(potential),
                             "attempts": trials})
                print(id_, rows[-1]["native"]["status"], len(potential), "qualified", id_ in retained, flush=True)
    torch.save(retained, FRAMES)
    report = {"protocol_sha256": sha(LOCK), "frame_sha256": sha(FRAMES), "gpu": gpu, "rows": rows,
              "strict_true_only_witness_ids": sorted(retained)}
    write_json(OUT, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    plan = freeze()
    if not args.freeze_only:
        run(plan, args.gpu)
