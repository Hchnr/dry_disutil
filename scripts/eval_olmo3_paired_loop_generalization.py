"""Prospective paired-direction programs under a fixed native strict evaluation."""

import argparse
import ast
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo3_cross_shape_public_mbpp as runner
from scripts import olmo3_compile_paired_loop_merge as merge
from scripts import olmo3_oriented_generalization_cases as corpus
from scripts.ifeval_run import sha, verify, write_json


prior, parent = merge.prior, merge.parent
REPORT, WORK = merge.REPORT / "prospective_orientation", merge.WORK / "prospective_orientation"
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"
JOIN, RESULT = REPORT / "candidate.json", REPORT / "outcome.json"
SEED = 202612200836


def freeze():
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(CASES, plan["cases_sha256"])
        return plan
    spec = prior.READ(parent.MODEL)
    token_path = Path(spec["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(token_path))
    earlier = (merge.original.REGISTRY, merge.source.paired.development.audited.CORRECTED)
    previous = prior.pinned(earlier[0])["cases"] + prior.READ(earlier[1])
    old_ids = {row["id"] for row in previous}
    old_names = {row.get("function") for row in previous}
    old_tokens = {tuple(row["input_ids"]) for row in previous}
    picked = []
    scorer = runner.source.panel.program_score
    fence = chr(96) * 3
    for raw in corpus.inventory():
        if raw["id"] in old_ids or raw["function"] in old_names:
            raise ValueError("A prospective function overlaps the revealed archive")
        record = {k: v for k, v in raw.items() if k != "reference"}
        prompt = prior.OLD.prior.code_prompt(record)
        tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
        if tuple(tokens) in old_tokens:
            raise ValueError("A prospective prompt overlaps the revealed archive")
        old_tokens.add(tuple(tokens))
        checks = [ast.parse(test).body for test in record["tests"]]
        if not all(len(body) == 1 and isinstance(body[0], ast.Assert) for body in checks):
            raise ValueError("Each fixture check must be one executable assert statement")
        answer = f"{fence}python\n{raw['reference']}\n{fence}"
        incorrect = f"{fence}python\n{record['heading']}\n    return None\n{fence}"
        if scorer(record, answer) != (True, "pass") or scorer(record, incorrect) != (False, "wrong"):
            raise ValueError(f"Positive/negative isolated reference check failed for {record['id']}")
        picked.append(record | {"prompt": prompt, "input_ids": tokens})
    strata = {key: sum(row["stratum"] == key for row in picked) for key in ("ordered", "forward", "control")}
    if strata != {"ordered": 10, "forward": 10, "control": 4}:
        raise ValueError("Unexpected prospective cohort sizes")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    runner.source.fixed.reserved.write_private(CASES, picked)
    files = (Path(__file__), Path(corpus.__file__), Path(runner.__file__), Path(merge.__file__), parent.MODEL,
             parent.FIT, parent.FREE, token_path, *earlier)
    plan = {"pins": {str(p): sha(p) for p in files}, "cases_sha256": sha(CASES), "cases": [r["id"] for r in picked],
            "strata": strata, "assertions": sum(len(r["tests"]) for r in picked), "reference_controls": len(picked),
            "models": {parent.ROLE: spec}, "parameters": spec["parameters"], "gpu": 7, "shapes": [4, 1],
            "cap": 512, "stops": prior.freeze()["stops"], "case_origin": "new authored semantics and controls",
            "scope": "Frozen before either arm runs on these inputs. Ten matched pairs with distinct base "
                     "functions, two orientations per pair, four unrelated controls. Additional candidate "
                     "admission requires physical cold archive acceptance and exact matched forward target "
                     "scores. No candidate selection, target repair or solver may use this panel."}
    write_json(LOCK, plan)
    return plan


def admit(plan):
    fit, reloaded, free = [prior.pinned(f) for f in (merge.FIT, merge.RELOAD, merge.FREE)]
    if not (fit["published"] and reloaded["reload_pass"] and reloaded["paired_scores_match"]
            and free["ready_for_public"]):
        raise ValueError("The candidate must pass all independently measured source archive gates")
    verify(merge.MODEL, fit["pins"][str(merge.MODEL)])
    entry = runner.register_joint(plan | {"models": plan["models"] | {prior.PARENT: plan["models"][parent.ROLE]}},
                                  merge.MODEL)
    extra = {str(path): sha(path) for path in (merge.FIT, merge.RELOAD, merge.FREE)}
    if not extra.items() <= entry["pins"].items():
        if any(runner.raw_paths(merge.ROLE, side)[1].exists() for side in plan["shapes"]):
            raise ValueError("Refuse to change phenotype enrollment after scoring")
        entry["pins"].update(extra)
        write_json(JOIN, entry)
    return entry["model"]


def paired_effects(cases, old, new):
    differences = new.astype(int) - old.astype(int)
    families = {}
    for record, delta in zip(cases, differences, strict=True):
        families.setdefault(record["pair"] or record["id"], []).append(int(delta))
    spans = np.array([[sum(changes), len(changes)] for changes in families.values()])
    sampled = np.random.default_rng(SEED).integers(0, len(spans), size=(20_000, len(spans)))
    draws = spans[sampled].sum(axis=1)
    intervals = (100 * np.percentile(draws[:, 0] / draws[:, 1], (2.5, 97.5))).tolist()
    return {"strict_delta_points": float(100 * differences.mean()), "cluster_ci95_points": intervals,
            "clusters": len(spans), "wins": [q["id"] for q, d in zip(cases, differences, strict=True) if d == 1],
            "losses": [q["id"] for q, d in zip(cases, differences, strict=True) if d == -1]}


def summarize(plan):
    runner.summarize(plan, False)
    result = prior.pinned(RESULT)
    cases = prior.READ(CASES)
    roles = (parent.ROLE, merge.ROLE)
    records, masks = {}, {}
    for role in roles:
        raw = {key: prior.READ(runner.raw_paths(role, int(key[-1]))[0])["rows"] for key in ("B1", "B4")}
        records[role] = raw
        masks[role] = np.array([x["strict"] and y["strict"] for x, y in zip(raw["B1"], raw["B4"], strict=True)])
        result["results"][role]["strict_both_by_stratum"] = {
            k: sum(bool(pass_) and row["stratum"] == k for row, pass_ in zip(cases, masks[role], strict=True))
            for k in plan["strata"]}
    result["predeclared_cluster_effect"] = paired_effects(cases, masks[roles[0]], masks[roles[1]])
    edited, = prior.pinned(merge.REQUIREMENTS)["editable"]
    result["changed_first_actions"] = {}
    for shape in ("B1", "B4"):
        changed = []
        for case, a, b in zip(cases, records[roles[0]][shape], records[roles[1]][shape], strict=True):
            old, new = (merge.original.first.tokens_of(x) for x in (a, b))
            if old == new:
                continue
            index = next((i for i, (u, v) in enumerate(zip(old, new)) if u != v), min(len(old), len(new)))
            actions = [seq[index] if index < len(seq) else None for seq in (old, new)]
            changed.append({"id": case["id"], "stratum": case["stratum"], "offset": index,
                            "actions": actions, "touches_new_row": edited in actions,
                            "strict_before_after": [a["strict"], b["strict"]]})
        result["changed_first_actions"][shape] = changed
    write_json(RESULT, result)
    print(result["results"], result["predeclared_cluster_effect"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "baseline", "candidate", "compare"))
    args = cli.parse_args()
    plan = freeze()
    with patch.multiple(runner, REPORT=REPORT, WORK=WORK, LOCK=LOCK, CASES=CASES, JOINT=JOIN, COUNTS=RESULT,
                        CONTROLS=(parent.ROLE,), JOINT_ROLE=merge.ROLE, SIZE=len(plan["cases"]), SEED=SEED):
        if args.stage == "baseline":
            runner.score(plan, plan["models"])
        elif args.stage == "candidate":
            runner.score(plan, {merge.ROLE: admit(plan)})
        elif args.stage == "compare":
            summarize(plan)
        else:
            print(plan["strata"], plan["assertions"], plan["reference_controls"], flush=True)
