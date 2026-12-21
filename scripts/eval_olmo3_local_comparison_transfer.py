"""Freeze and score paired order semantics after a matched single comparison repair."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import eval_olmo3_cross_shape_public_mbpp as runner
from scripts import olmo3_compile_local_comparison as candidate
from scripts import olmo3_group_orientation_programs as author
from scripts.ifeval_run import sha, verify, write_json


prior, incumbent = candidate.prior, candidate.first
REPORT, WORK = candidate.REPORT / "paired_orientation", candidate.WORK / "paired_orientation"
LOCK, CASES, JOIN, RESULT = REPORT / "protocol.json", WORK / "cases.json", REPORT / "candidate.json", REPORT / "paired.json"
BASE, GPU, SIZE, SEED = incumbent.ROLE, 7, 20, 202612200734


def freeze():
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(CASES, plan["cases_sha256"])
        return plan
    spec = prior.READ(incumbent.MODEL)
    token_path = Path(spec["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(token_path))
    histories = [incumbent.archive.LOCK, candidate.source.panel.CASES]
    prior_cases = prior.pinned(histories[0])["cases"] + prior.READ(histories[1])
    registered = {tuple(case["input_ids"]) for case in prior_cases}
    old_functions = {case.get("function") for case in prior_cases}
    processed = []
    fence = chr(96) * 3
    for record in author.inventory():
        case = {key: value for key, value in record.items() if key != "oracle"}
        prompt = prior.OLD.prior.code_prompt(case)
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if tuple(ids) in registered or case["function"] in old_functions:
            raise ValueError("The fresh semantic task overlaps a known prompt or function")
        registered.add(tuple(ids))
        if not runner.source.panel.program_score(case, f"{fence}python\n{record['oracle']}\n{fence}")[0]:
            raise ValueError(f"The author's reference did not pass all annotations: {case['id']}")
        processed.append(case | {"prompt": prompt, "input_ids": ids})
    strata = Counter(row["stratum"] for row in processed)
    if len(processed) != SIZE or strata != {"forward": 8, "ordered": 8, "control": 4}:
        raise ValueError("Expected eight matched order pairs and four unrelated controls")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    runner.source.fixed.reserved.write_private(CASES, processed)
    files = (Path(__file__), Path(author.__file__), Path(candidate.__file__), Path(runner.__file__),
             incumbent.MODEL, incumbent.FREE, token_path, *histories)
    frozen = {"pins": {str(p): sha(p) for p in files}, "cases_sha256": sha(CASES),
              "cases": [r["id"] for r in processed], "assertions": sum(len(r["tests"]) for r in processed),
              "strata": dict(strata), "models": {BASE: spec},
              "parameters": spec["parameters"], "gpu": GPU, "shapes": [4, 1], "cap": 768,
              "stops": prior.freeze()["stops"],
              "scope": "Eight new semantic pairs have the same function and input distribution but differ "
                       "on whether distinct groups are paired once in index order or in both directions. "
                       "Four unrelated controls. No output from any arm was used to author the panel, "
                       "and this panel never enters a fit. Same native device, orders and isolated assertions."}
    write_json(LOCK, frozen)
    return frozen


def enroll(plan):
    fit, reloaded, free = (prior.pinned(path) for path in (candidate.FIT, candidate.RELOAD, candidate.FREE))
    if not (fit["published"] and reloaded["reload_pass"] and free["ready_for_public"] and
            free["short_negative_b1"]["kept_budget"] and
            all(free[s]["registered_paths"] == free[s]["exact_registered_paths"] for s in ("B1", "B4"))):
        raise ValueError("The candidate must pass independent reload and exact-group generation before admission")
    verify(candidate.MODEL, fit["pins"][str(candidate.MODEL)])
    entry = runner.register_joint(plan | {"models": plan["models"] | {prior.PARENT: plan["models"][BASE]}},
                                  candidate.MODEL)
    additional = {str(p): sha(p) for p in (candidate.FIT, candidate.RELOAD, candidate.FREE)}
    if not additional.items() <= entry["pins"].items():
        if any(runner.raw_paths(candidate.ROLE, side)[1].exists() for side in plan["shapes"]):
            raise ValueError("Refuse to modify a registration after candidate scoring")
        entry["pins"].update(additional)
        write_json(JOIN, entry)
    return entry["model"]


def summarize(plan):
    runner.summarize(plan, False)
    score = prior.pinned(RESULT)
    cases = prior.READ(CASES)
    strata = {case["id"]: case["stratum"] for case in cases}
    for role, result in score["results"].items():
        outputs = [prior.READ(runner.raw_paths(role, shape)[0])["rows"] for shape in (4, 1)]
        mask = [a["strict"] and b["strict"] for a, b in zip(*outputs, strict=True)]
        result["both_strict_by_stratum"] = dict(Counter(case["stratum"] for case, passed in zip(cases, mask, strict=True)
                                                       if passed))
        jointly_correct = Counter(case["pair"] for case, passed in zip(cases, mask, strict=True)
                                  if case["pair"] is not None and passed)
        result["matched_semantic_pairs_both_strict"] = sum(n == 2 for n in jointly_correct.values())
    edited = set(prior.pinned(candidate.REQUIREMENTS)["editable"])
    forensics = {}
    for shape in plan["shapes"]:
        old, new = (prior.READ(runner.raw_paths(role, shape)[0])["rows"] for role in (BASE, candidate.ROLE))
        hits = []
        for a, b in zip(old, new, strict=True):
            before, after = map(incumbent.tokens_of, (a, b))
            if before == after:
                continue
            index = next((i for i, (u, v) in enumerate(zip(before, after)) if u != v),
                         min(len(before), len(after)))
            actions = [words[index] if index < len(words) else None for words in (before, after)]
            hits.append({"id": a["id"], "stratum": strata[a["id"]], "offset": index,
                         "actions": actions, "touches_edited": bool(set(actions) & edited),
                         "strict": [a["strict"], b["strict"]]})
        forensics[f"B{shape}"] = hits
    score["first_changed_actions"] = forensics
    write_json(RESULT, score)
    print(score["results"], score["paired"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "baseline", "candidate", "compare"))
    args = cli.parse_args()
    protocol = freeze()
    with patch.multiple(runner, REPORT=REPORT, WORK=WORK, LOCK=LOCK, CASES=CASES, JOINT=JOIN, COUNTS=RESULT,
                        CONTROLS=(BASE,), JOINT_ROLE=candidate.ROLE, SIZE=SIZE, GPU=GPU, SEED=SEED):
        if args.stage == "baseline":
            runner.score(protocol, protocol["models"])
        elif args.stage == "candidate":
            runner.score(protocol, {candidate.ROLE: enroll(protocol)})
        elif args.stage == "compare":
            summarize(protocol)
        else:
            print("frozen", protocol["strata"], protocol["assertions"], flush=True)
