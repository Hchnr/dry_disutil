"""Measure the frozen answer-entry cue in a reproducible 64-token native phase."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import monotonic

import torch

from scripts import audit_olmo3_graft_live_answer_transition as live
from scripts.ifeval_run import sha, verify, write_json


PRIMARY, PILOT = live.PRIMARY, live.PILOT
REPORT = PRIMARY.REPORT / "short_live_cache"
WORK = PRIMARY.WORK / "short_live_cache"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "paired.json"


def freeze():
    original = live.freeze()
    if LOCK.exists():
        plan = PILOT.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    gpu = 3
    budget = original["minimum_release_budget"]
    if budget != 64:
        raise ValueError("Use only the prior registered answer-release window")
    cases = [q for q in original["cases"] if q["gpu"] == gpu]
    inputs = (Path(__file__), live.LOCK, Path(live.__file__), Path(PRIMARY.__file__))
    plan = original | {"cases": cases, "gpu": gpu, "phase_budget": budget,
                       "pins": original["pins"] | {str(p): sha(p) for p in inputs},
                       "policy": "Preserve all GPU3 cases, model, exact gold equations, wording and scoring "
                                 "from the live-cache study. Freshly locate each case's first verified archived "
                                 "gold equation, with full native body at most 1024. Evaluate from the exact "
                                 "starting cache on a 64-token clock including any injected tokens. Native "
                                 "unforced continuation from the original long run's route plus two independent "
                                 "cache clones must replay all 64 tokens or matching true EOS before interventions. "
                                 "Keep the number-free six-token donor, synonym and calculation cues. Main "
                                 "score requires an exact free scalar or explicit free declaration and natural "
                                 "EOS inside the short window. No model writeback is registered."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("locked 64-token endpoint", sha(LOCK), [x["id"] for x in cases], flush=True)
    return plan


def natural_window(step, tok, case, plan):
    state = step(case["input_ids"])
    tokens, provisional, early = [], {}, {}
    gold = live.relation(case, "shared_gold")
    intermediate = live.relation(case, "shared_intermediates")
    budget = plan["phase_budget"]
    first_anchor = None
    for _ in range(plan["cap"]):
        next_token = int(state.logits[0, -1].argmax())
        tokens.append(next_token)
        if next_token in plan["stops"] or len(tokens) == plan["cap"]:
            break
        if provisional and len(tokens) >= next(iter(provisional)) + budget:
            text, checked = PRIMARY.equations(tok, tokens)
            found = [PRIMARY.boundary(tok, tokens, text, end) for eq, end in checked if eq in gold]
            if found and min(found) in provisional and len(tokens) >= min(found) + budget:
                first_anchor = min(found)
                break
            provisional = {i:s for i,s in provisional.items() if i in found or i + budget > len(tokens)}
        state = step([next_token], state.past_key_values)
        words = tokens[-plan["candidate_scan_window_tokens"]:]
        text, marks = PRIMARY.equations(tok, words)
        for eq, end in marks:
            if not PRIMARY.NATURAL_END.fullmatch(text[end:]):
                continue
            if eq in gold:
                target = provisional
            elif eq in intermediate:
                target = early
            else:
                continue
            if (len(target) < plan["snapshot_limit_per_phase"] and len(tokens) not in target and
                    PRIMARY.boundary(tok, words, text, end) == len(words)):
                target[len(tokens)] = deepcopy(state)
    if first_anchor is None and provisional:
        text, checked = PRIMARY.equations(tok, tokens)
        found = [PRIMARY.boundary(tok, tokens, text, end) for eq, end in checked if eq in gold]
        if found and min(found) in provisional:
            first_anchor = min(found)
    return tokens, first_anchor, provisional, early


def score_first_number(tok, case, arm, offset):
    return live.first_number(tok, case, arm, offset)


def run_one(step, tok, case, plan):
    tokens, offset, snapshots, early = natural_window(step, tok, case, plan)
    max_len = min(offset + plan["phase_budget"], plan["cap"]) if offset is not None else plan["cap"]
    native = PILOT.TRIAL.score(tok, case, tokens[:max_len])
    row = {"id": case["id"], "contrast": case["contrast"], "native": native, "gold_offset": offset, "arms": {}}
    if offset is None or max_len - offset < plan["phase_budget"]:
        return row | {"status": "no_clean_64_token_window"}
    local = plan | {"cap": max_len}
    subject = case | {"archived": native}
    control = [PRIMARY.roll(step, tok, subject, local, snapshots[offset], offset, []) for _ in range(2)]
    row["native_clone_difference"] = [live.mismatch(PILOT.all_tokens(native), PILOT.all_tokens(v["raw"])) for v in control]
    if any(d is not None for d in row["native_clone_difference"]):
        return row | {"status": "short_aa_mismatch"}
    row["arms"]["native"] = control[0]
    if control[0]["release"]["strict"] or native["strict"]:
        return row | {"status": "already_strict_within_window"}
    for arm, phrase in case["variants"].items():
        result = PRIMARY.roll(step, tok, subject, local, snapshots[offset], offset, phrase["tokens"])
        row["arms"][arm] = result | {"first_free_number": score_first_number(tok, case, result,
                                                                             offset + len(phrase["tokens"]))}
    early_offsets = [pos for pos in early if pos + plan["phase_budget"] <= offset]
    if row["arms"]["donor"]["release"]["strict"] and early_offsets:
        text, equations = PRIMARY.equations(tok, tokens[:offset])
        before_gold = [PRIMARY.boundary(tok, tokens[:offset], text, end) for eq, end in equations
                       if eq[-1] == case["gold"]]
        early_pos = min(early_offsets)
        if not before_gold or early_pos < min(before_gold):
            early_plan = plan | {"cap": early_pos + plan["phase_budget"]}
            early_native = PRIMARY.roll(step, tok, subject, early_plan, early[early_pos], early_pos, [])
            expected = tokens[:early_plan["cap"]]
            row["early_clone_difference"] = live.mismatch(expected, PILOT.all_tokens(early_native["raw"]))
            if row["early_clone_difference"] is None:
                cues = case["variants"]["donor"]["tokens"]
                arm = PRIMARY.roll(step, tok, subject, early_plan, early[early_pos], early_pos, cues)
                row["early_offset"] = early_pos
                row["arms"]["donor_early"] = arm | {"first_free_number": score_first_number(
                    tok, case, arm, early_pos + len(cues))}
    return row | {"status": "compared"}


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK, PILOT.READ(OUT)["protocol_sha256"])
        return
    spec = PILOT.READ(PILOT.graft.MODEL)
    started, records = monotonic(), []
    with PILOT.graft.prior.gpu_lease(plan["gpu"]) as device:
        net, tok = PILOT.graft.prior.model({"models": {plan["role"]: spec}}, plan["role"], device)
        if sum(p.numel() for p in net.parameters()) != plan["parameters"]:
            raise ValueError("Wrong receiver")
        with PILOT.PROOF.action.steppable(net) as step:
            for case in plan["cases"]:
                raw = run_one(step, tok, case, plan)
                records.append(raw)
                print(case["id"], raw["status"], raw["gold_offset"], raw.get("native_clone_difference"),
                      {k: v["release"] for k,v in raw["arms"].items()}, round(monotonic()-started, 1), flush=True)
                write_json(WORK / "partial.json", {"protocol_sha256": sha(LOCK), "rows": records})
    raw_path = WORK / "trajectories.json"
    write_json(raw_path, {"protocol_sha256": sha(LOCK), "rows": records})
    rows = [r | {"native": PILOT.brief(r["native"]), "arms": {
        arm: {**{k:v for k,v in data.items() if k != "raw"}, "original_scorer": PILOT.brief(data["raw"])}
        for arm, data in r["arms"].items()}} for r in records]
    successes = {arm: sum(r["arms"].get(arm, {}).get("release", {}).get("strict", False) for r in rows)
                 for arm in ("native", "donor", "equivalent", "continuation", "donor_early")}
    donor_only = [r["id"] for r in rows if r["status"] == "compared"
                  and r["arms"]["donor"]["release"]["strict"] and not any(
                      r["arms"].get(k, {}).get("release", {}).get("strict", False)
                      for k in ("native", "equivalent", "continuation", "donor_early"))]
    write_json(OUT, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw_path), "rows": rows,
                     "strict": successes, "donor_only": donor_only, "phase_budget": plan["phase_budget"],
                     "independent_opened": False})
    print("sealed", sha(OUT), successes, donor_only, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "run":
        run(plan)
