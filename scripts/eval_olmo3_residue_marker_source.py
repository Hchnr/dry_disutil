"""Freeze residue semantics and measure native student and Think source programs."""

import argparse
import ast
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_paired_loop_generalization as panel
from scripts import olmo3_reciprocal_teacher_panel as official
from scripts import olmo3_residue_marker_cases as corpus
from scripts.ifeval_run import sha, verify, write_json


prior, merge = panel.prior, panel.merge
REPORT, WORK = panel.REPORT / "residue_semantics", panel.WORK / "residue_semantics"
LOCK = REPORT / "protocol.json"
STUDENT, TEACHER = "student", "think"


def freeze():
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        for arm in ("source", "holdout"):
            verify(WORK / f"{arm}.json", plan["suites"][arm]["sha256"])
        return plan
    original = panel.freeze()
    student = prior.READ(merge.MODEL)
    teacher = prior.pinned(official.LOCK)["models"][TEACHER]
    token_files = [Path(spec["path"]) / "tokenizer.json" for spec in (student,teacher)]
    tokenizer, donor = [Tokenizer.from_file(str(f)) for f in token_files]
    scorer = panel.runner.source.panel.program_score
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    suites = {}
    seen = {r["function"] for r in prior.READ(panel.CASES)}
    fence = chr(96)*3
    for split in ("source", "holdout"):
        rows = []
        for entry in corpus.cohort(split):
            case = {k:v for k,v in entry.items() if k != "reference"}
            prompt = prior.OLD.prior.code_prompt(case)
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            if donor.encode(prompt, add_special_tokens=False).ids != ids:
                raise ValueError("Teacher and student do not share the exact prompt IDs")
            if case["function"] in seen or not all(isinstance(ast.parse(test).body[0], ast.Assert)
                                                   for test in case["tests"]):
                raise ValueError("A fixture overlaps another suite or has no executable assertion")
            if not scorer(case, f"{fence}python\n{entry['reference']}\n{fence}")[0]:
                raise ValueError(f"Independent fixture failed: {case['id']}")
            if scorer(case, f"{fence}python\n{case['heading']}\n    return None\n{fence}")[0]:
                raise ValueError("Invalid source fixture accepted an incorrect reference")
            rows.append(case | {"prompt": prompt, "input_ids": ids})
        seen.update(q["function"] for q in rows)
        path = WORK / f"{split}.json"
        panel.runner.source.fixed.reserved.write_private(path, rows)
        suites[split] = {"sha256": sha(path), "n": len(rows), "assertions": sum(len(q["tests"]) for q in rows),
                         "ids": [q["id"] for q in rows] if split == "source" else None}
    inputs = (Path(__file__), Path(corpus.__file__), merge.MODEL, merge.FREE, panel.LOCK, official.LOCK, *token_files)
    plan = {"pins": {str(f): sha(f) for f in inputs}, "suites": suites,
            "models": {STUDENT: student, TEACHER: teacher}, "stops": original["stops"], "cap": 384,
            "devices": {STUDENT: 7, TEACHER: 0}, "shapes": {STUDENT: [4, 1], TEACHER: [4]},
            "policy": "Source scoring only. Independent functions and literal/wrapped semantics fixed before scoring. "
                      "Require at least two independent shape-stable source families before weight fitting."}
    write_json(LOCK, plan)
    return plan


def run(plan, arm):
    cases = prior.READ(WORK / "source.json")
    with prior.gpu_lease(plan["devices"][arm]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = prior.model(plan, arm, device) if arm == STUDENT else official.open_role(plan, arm, device)
        for shape in plan["shapes"][arm]:
            name = f"{arm}_b{shape}.json"
            raw, receipt = WORK/name, REPORT/name
            if receipt.exists():
                verify(raw, prior.READ(receipt)["raw_sha256"])
                continue
            since = monotonic()
            rows = prior.OLD.generate(net, tok, cases, plan | {"batch": shape})
            if any(row["id"] != case["id"] or (row["finish"] == "eos") != (row["terminal"] in plan["stops"])
                   for row, case in zip(rows, cases, strict=True)):
                raise ValueError("Scoring order or EOS changed")
            panel.runner.source.fixed.reserved.write_private(raw, {"rows": rows})
            counts = {kind: sum(q["stratum"] == kind and r["strict"] for q,r in zip(cases,rows,strict=True))
                      for kind in corpus.RULES}
            write_json(receipt, {"pins": {str(LOCK): sha(LOCK)}, "raw_sha256": sha(raw), "counts": counts,
                                 "gpu": device.index, "shape": shape, "seconds": monotonic()-since})
            print(arm, shape, counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", STUDENT, TEACHER))
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print({k:(v["n"], v["assertions"]) for k,v in plan["suites"].items()}, flush=True)
    else:
        run(plan, args.stage)
