"""Test a fixed donor answer-entry wording across other verified arithmetic contexts."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from scripts import audit_olmo3_graft_native_answer_transition as primary
from scripts.ifeval_run import sha, verify, write_json


PILOT = primary.PILOT
REPORT = primary.REPORT / "cross_case_timing"
WORK = primary.WORK / "cross_case_timing"
LOCK = REPORT / "protocol.json"


def freeze():
    prior = primary.freeze()
    if LOCK.exists():
        plan = PILOT.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    if len(prior["cases"]) != 1:
        raise ValueError("Expected the one origin independently selected by the terminal-window gate")
    for gpu in (2, 3):
        if (primary.REPORT / f"gpu{gpu}.json").exists() or (primary.WORK / f"gpu{gpu}_partial.json").exists():
            raise ValueError("Cross-case cue control must be fixed before observing base model interventions")
    origin = prior["cases"][0]
    previous = PILOT.freeze()
    original_cases = {r["id"]: r for r in previous["cases"]}
    spec = PILOT.READ(PILOT.graft.MODEL)
    tok_path = Path(spec["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    old = PILOT.READ(primary.predecessor.OUTPUT)
    traces = {r["id"]: r["native"]
              for leaf in ("gpu3_12_sealed.json", "gpu2_shard/trajectories.json")
              for r in PILOT.READ(PILOT.WORK / leaf)["rows"]}
    cases, dropped = [], {}
    for row in old["rows"]:
        if row["id"] not in prior["exclusions"]:
            continue
        q = original_cases[row["id"]]
        archived = traces[q["id"]]
        text, results = primary.equations(tok, archived["tokens"])
        shared = {tuple(eq) for eq in row["shared_verified_calculations"]["1024"]["shared_verified_gold_equations"]}
        end = min(pos for eq, pos in results if eq in shared)
        offset = primary.boundary(tok, archived["tokens"], text, end)
        after = tok.decode(archived["tokens"][:offset], skip_special_tokens=False)[end:]
        if not primary.NATURAL_END.fullmatch(after) or prior["cap"] - offset < prior["minimum_release_budget"]:
            dropped[q["id"]] = "native verified equality lacks a clean boundary and safe release budget"
            continue
        intermediate = {tuple(eq) for eq in row["shared_verified_calculations"]["1024"]["shared_verified_intermediates"]}
        early = [primary.boundary(tok, archived["tokens"], text, pos) for proof, pos in results
                 if proof in intermediate and pos < end]
        early = max((pos for pos in early if pos <= offset - 64), default=None)
        cases.append({**q, "gpu": row["gpu"], "gold_offset": offset, "early_offset": early,
                      "source": origin["source"] | {"different_question_origin": origin["id"]},
                      "variants": origin["variants"], "archived": archived, "shared_gold": sorted(shared)})
    plan = prior | {"cases": cases, "exclusions": dropped, "origin": origin["id"],
                    "minimum_distinct_teacher_only_strict": len(cases) + 1,
                    "pins": prior["pins"] | {str(p): sha(p) for p in (Path(__file__), primary.LOCK)},
                    "policy": "After zero intervention results, fix the one qualifying source clause as a "
                              "cross-question cue. Apply to the remaining archived exact-gold capped receiver "
                              "contexts using the original per-case GPU, correct receiver arithmetic, identical "
                              "variants and clause-free release scorer. No case-specific native donor wording "
                              "claim or physical edit eligibility for this cross-question contrast."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("cross-case locked", sha(LOCK), [(q["id"], q["gpu"], q["gold_offset"], q["early_offset"])
                                         for q in cases], dropped, flush=True)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "summary"))
    parser.add_argument("--gpu", type=int, choices=(2, 3), default=3)
    args = parser.parse_args()
    config = freeze()
    primary.LOCK, primary.REPORT, primary.WORK = LOCK, REPORT, WORK
    if args.stage == "run":
        primary.run(config, args.gpu)
    elif args.stage == "summary":
        primary.summary(config)
