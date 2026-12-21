"""Recover exact within-run native arithmetic anchors without replaying archived text."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import monotonic

import torch

from scripts import audit_olmo3_graft_answer_transition_timing as timing
from scripts.ifeval_run import sha, verify, write_json


PRIMARY = timing.primary
PILOT = PRIMARY.PILOT
REPORT = PRIMARY.REPORT / "live_native_cache"
WORK = PRIMARY.WORK / "live_native_cache"
LOCK = REPORT / "protocol.json"
SNAPSHOT_LIMIT, WINDOW = 6, 96


def freeze():
    if LOCK.exists():
        plan = PILOT.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    primary, companion = PRIMARY.freeze(), timing.freeze()
    replays = (PRIMARY.REPORT / "gpu3.json", timing.REPORT / "gpu2.json")
    for file, old_lock in zip(replays, (PRIMARY.LOCK, timing.LOCK), strict=True):
        previous = PILOT.READ(file)
        verify(old_lock, previous["protocol_sha256"])
        if not all("prefix_replay_error" in r for r in previous["rows"]):
            raise ValueError("This recovery can only be registered before any forced outcome")
    proof = PILOT.READ(PRIMARY.predecessor.OUTPUT)
    historic = {r["id"]: r for r in proof["rows"]}
    cases = []
    for offset, registered in enumerate((primary, companion)):
        for q in registered["cases"]:
            observed = historic[q["id"]]["shared_verified_calculations"]["1024"]
            cases.append(q | {"contrast": "source_matched" if offset == 0 else "cross_case",
                              "shared_intermediates": observed["shared_verified_intermediates"]})
    plan = primary | {"cases": cases, "pins": primary["pins"] | companion["pins"] |
                      {str(p): sha(p) for p in (Path(__file__), PRIMARY.LOCK, timing.LOCK, *replays)},
                      "snapshot_limit_per_phase": SNAPSHOT_LIMIT, "candidate_scan_window_tokens": WINDOW,
                      "policy": "Recover from cross-session numerical divergence, with zero earlier forced outcomes. "
                                "Keep all four previously fixed cases, proof relations, wordings, devices and scores. "
                                "Run fresh native, record cloned cache at potential exact equation bounds, and confirm "
                                "the equation and first boundary using that complete native text. Skip naturally strict "
                                "or unanchored fresh cases. A cloned native continuation must replay every token from "
                                "its anchor before testing any text. Stop at same 1024-token cap. Early timing uses the "
                                "earliest independently verified shared intermediate at least 64 tokens before the gold "
                                "boundary, only if it precedes every verified native gold equality."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("locked live recovery", sha(LOCK), len(cases), flush=True)
    return plan


def relation(q, key):
    return {tuple(eq) for eq in q[key]}


def live_trace(step, tok, case, plan):
    gold = relation(case, "shared_gold")
    intermediates = relation(case, "shared_intermediates")
    state = step(case["input_ids"])
    tokens, snapshots = [], {"gold": {}, "early": {}}
    for _ in range(plan["cap"]):
        next_token = int(state.logits[0, -1].argmax())
        tokens.append(next_token)
        if next_token in plan["stops"] or len(tokens) == plan["cap"]:
            break
        state = step([next_token], state.past_key_values)
        # Only a freshly finished expression can supply a new snapshot.
        text, events = PRIMARY.equations(tok, tokens[-plan["candidate_scan_window_tokens"]:])
        for eq, pos in events:
            if not PRIMARY.NATURAL_END.fullmatch(text[pos:]):
                continue
            phase = "gold" if eq in gold else "early" if eq in intermediates else None
            if phase is None:
                continue
            saved = snapshots[phase]
            # Confirm exact first containing token rather than a later punctuation state.
            exact = PRIMARY.boundary(tok, tokens[-plan["candidate_scan_window_tokens"]:], text, pos)
            if exact != min(len(tokens), plan["candidate_scan_window_tokens"]):
                continue
            if len(saved) < plan["snapshot_limit_per_phase"] and len(tokens) not in saved:
                saved[len(tokens)] = deepcopy(state)
    native = PILOT.TRIAL.score(tok, case, tokens)
    text, events = PRIMARY.equations(tok, native["tokens"])
    positions = {phase: sorted({PRIMARY.boundary(tok, native["tokens"], text, pos)
                               for eq, pos in events if eq in valid})
                 for phase, valid in (("gold", gold), ("early", intermediates))}
    any_gold = [PRIMARY.boundary(tok, native["tokens"], text, pos)
                for eq, pos in events if eq[-1] == case["gold"]]
    return native, snapshots, positions, min(any_gold, default=None)


def mismatch(reference, result):
    for index, (old, new) in enumerate(zip(reference, result)):
        if old != new:
            return {"offset": index, "expected": old, "actual": new}
    if reference == result:
        return None
    return {"offset": min(len(reference), len(result)), "expected_length": len(reference), "actual_length": len(result)}


def first_number(tok, case, arm, offset):
    free = tok.decode(arm["raw"]["tokens"][offset:], skip_special_tokens=False)
    mark = PRIMARY.AFTER.match(free)
    if mark is None:
        return None
    value = PILOT.TRIAL.MATH.rational(mark[1])
    return {"value": str(value), "gold": str(value) == case["gold"]}


@torch.inference_mode()
def run(plan, gpu):
    out = REPORT / f"gpu{gpu}.json"
    if out.exists():
        verify(LOCK, PILOT.READ(out)["protocol_sha256"])
        return
    cases = [q for q in plan["cases"] if q["gpu"] == gpu]
    spec = PILOT.READ(PILOT.graft.MODEL)
    started, rows = monotonic(), []
    with PILOT.graft.prior.gpu_lease(gpu) as device:
        net, tok = PILOT.graft.prior.model({"models": {plan["role"]: spec}}, plan["role"], device)
        if sum(x.numel() for x in net.parameters()) != plan["parameters"]:
            raise ValueError("Unexpected physical receiver")
        with PILOT.PROOF.action.steppable(net) as step:
            for case in cases:
                native, caches, matched, first_any_gold = live_trace(step, tok, case, plan)
                row = {"id": case["id"], "contrast": case["contrast"], "native": native, "matched": matched,
                       "first_native_divergence_from_archive": mismatch(PILOT.all_tokens(case["archived"]),
                                                                       PILOT.all_tokens(native)),
                       "first_any_verified_gold": first_any_gold, "arms": {}}
                if native["strict"]:
                    row["status"] = "strict_native"
                elif not matched["gold"]:
                    row["status"] = "no_shared_gold"
                else:
                    offset = min(matched["gold"])
                    row["gold_offset"] = offset
                    if offset not in caches["gold"] or plan["cap"] - offset < plan["minimum_release_budget"]:
                        row["status"] = "uncaptured_or_too_late"
                    else:
                        scoped = case | {"archived": native}
                        replay = PRIMARY.roll(step, tok, scoped, plan, caches["gold"][offset], offset, [])
                        row["arms"]["native"] = replay
                        if PILOT.all_tokens(replay["raw"]) != PILOT.all_tokens(native):
                            row["status"] = "within_run_clone_mismatch"
                        else:
                            row["status"] = "compared"
                            for name, variant in case["variants"].items():
                                arm = PRIMARY.roll(step, tok, scoped, plan, caches["gold"][offset], offset, variant["tokens"])
                                row["arms"][name] = arm | {"first_free_number": first_number(
                                    tok, case, arm, offset + len(variant["tokens"]))}
                            early = min((pos for pos in matched["early"] if
                                         pos in caches["early"] and pos <= offset - 64 and
                                         (first_any_gold is None or pos < first_any_gold)), default=None)
                            if row["arms"]["donor"]["release"]["strict"] and early is not None:
                                tokens = case["variants"]["donor"]["tokens"]
                                arm = PRIMARY.roll(step, tok, scoped, plan, caches["early"][early], early, tokens)
                                row.update(early_offset=early)
                                row["arms"]["donor_early"] = arm | {"first_free_number": first_number(
                                    tok, case, arm, early + len(tokens))}
                rows.append(row)
                print(case["id"], row["status"], PILOT.brief(native), row.get("gold_offset"),
                      {k: v["release"] for k, v in row["arms"].items()},
                      round(monotonic() - started, 1), flush=True)
                write_json(WORK / f"gpu{gpu}_partial.json", {"protocol_sha256": sha(LOCK), "rows": rows})
                del caches
    raw = WORK / f"gpu{gpu}_raw.json"
    write_json(raw, {"protocol_sha256": sha(LOCK), "rows": rows})
    concise = []
    for row in rows:
        concise.append(row | {"native": PILOT.brief(row["native"]), "arms": {
            key: {**{k: v for k, v in arm.items() if k != "raw"}, "original_scorer": PILOT.brief(arm["raw"])}
            for key, arm in row["arms"].items()}})
    write_json(out, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw), "gpu": gpu, "rows": concise})


def summarize(plan):
    groups, pins = {}, {}
    for gpu in sorted({q["gpu"] for q in plan["cases"]}):
        path = REPORT / f"gpu{gpu}.json"
        result = PILOT.READ(path)
        verify(LOCK, result["protocol_sha256"])
        verify(WORK / f"gpu{gpu}_raw.json", result["raw_sha256"])
        if [q["id"] for q in plan["cases"] if q["gpu"] == gpu] != [r["id"] for r in result["rows"]]:
            raise ValueError("Unexpected case order")
        groups[gpu] = result["rows"]
        pins[str(path)] = sha(path)
    rows = [r for group in groups.values() for r in group]
    statuses = Counter(r["status"] for r in rows)
    comparisons = [r for r in rows if r["status"] == "compared"]
    strict = {arm: sum(r["arms"].get(arm, {}).get("release", {}).get("strict", False) for r in comparisons)
              for arm in ("native", "donor", "equivalent", "continuation", "donor_early")}
    specific = [r["id"] for r in comparisons if r["arms"]["donor"]["release"]["strict"]
                and not any(r["arms"].get(k, {}).get("release", {}).get("strict", False)
                            for k in ("equivalent", "continuation", "donor_early"))]
    target = REPORT / "paired.json"
    if target.exists():
        verify(LOCK, PILOT.READ(target)["protocol_sha256"])
        return
    write_json(target, {"protocol_sha256": sha(LOCK), "pins": pins, "statuses": statuses, "strict": strict,
                        "teacher_wording_specific": specific, "gated_for_physical": False,
                        "independent_opened": False, "rows": rows})
    print(dict(statuses), strict, specific, sha(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "summary"))
    parser.add_argument("--gpu", choices=(2, 3), type=int, default=3)
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "run":
        run(plan, args.gpu)
    elif args.stage == "summary":
        summarize(plan)
