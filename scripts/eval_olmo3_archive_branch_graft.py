"""Run a frozen two-geometry transfer and collateral-control program panel."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import eval_olmo3_cross_shape_public_mbpp as runner
from scripts import olmo3_archive_branch_graft as graft
from scripts import olmo3_causal_graft_programs as author
from scripts.ifeval_run import sha, verify, write_json


prior = graft.prior
REPORT = graft.REPORT / "author_transfer"
WORK = graft.WORK / REPORT.name
LOCK, CASES, JOINT, RESULT = REPORT / "protocol.json", WORK / "cases.json", REPORT / "candidate.json", REPORT / "paired.json"
ROLES = (prior.PARENT, graft.parent.ROLE)
SIZE, GPU, CAP, SEED = 24, 1, 768, 202612200629


def freeze():
    if LOCK.exists():
        result = prior.pinned(LOCK)
        verify(CASES, result["cases_sha256"])
        return result
    previous = prior.freeze()
    models = {prior.PARENT: previous["models"][prior.PARENT], graft.parent.ROLE: prior.READ(graft.parent.MODEL)}
    tokenizer_paths = [Path(model["path"]) / "tokenizer.json" for model in models.values()]
    if len({sha(path) for path in tokenizer_paths}) != 1:
        raise ValueError("Archive graft evaluation compares the original shared tokenizer only")
    tokenizer = Tokenizer.from_file(str(tokenizer_paths[0]))
    historical = prior.pinned(graft.archive.LOCK)["cases"]
    held = author.inventory()
    existing_prompts = {tuple(row["input_ids"]) for row in historical}
    cases = []
    for record in held:
        task = {k: v for k, v in record.items() if k != "reference"}
        prompt = prior.OLD.prior.code_prompt(task)
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if tuple(ids) in existing_prompts:
            raise ValueError("Authored task accidentally reproduced an archived prompt")
        existing_prompts.add(tuple(ids))
        if not runner.source.panel.program_score(task, "```python\n" + record["reference"] + "\n```")[0]:
            raise ValueError(f"Author reference failed on {task['id']}")
        cases.append(task | {"prompt": prompt, "input_ids": ids})
    distribution = Counter(row["family"] for row in cases)
    if len(cases) != SIZE or dict(distribution) != {"slice": 8, "inventory": 8, "control": 8}:
        raise ValueError("Frozen panel must have eight programs in each predeclared family")
    # Place one member from each family near the others to retain the same physical groups across model arms.
    cases = [row for triple in zip(*(list(r for r in cases if r["family"] == key)
                                      for key in ("slice", "inventory", "control")), strict=True) for row in triple]
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    runner.source.fixed.reserved.write_private(CASES, cases)
    files = (Path(__file__), Path(author.__file__), Path(runner.__file__), Path(graft.__file__), prior.LOCK,
             graft.parent.MODEL, graft.parent.FREE, graft.archive.LOCK, *tokenizer_paths,
             Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"))
    result = {"pins": {str(path): sha(path) for path in files}, "cases_sha256": sha(CASES),
              "cases": [row["id"] for row in cases], "families": dict(distribution),
              "assertions": sum(len(row["tests"]) for row in cases), "gpu": GPU, "shapes": [4, 1],
              "models": models, "cap": CAP, "stops": previous["stops"], "parameters": runner.PARAMETERS,
              "scope": "New author transfer programs. Slice and inventory predicates were predeclared before any "
                       "model output, are different from the original archive program, and are evaluated separately "
                       "from unrelated controls as well as pooled. Candidate access uses independently reloaded "
                       "native archive replay plus free-generation gates. Controls can run before it qualifies."}
    write_json(LOCK, result)
    return result


def admit(plan):
    proofs = (graft.FIT, graft.RELOAD, graft.FREE, graft.REQUIREMENTS)
    fit, reload, free, requirements = map(prior.pinned, proofs)
    if not (fit["published"] and reload["reload_pass"] and free["ready_for_public"] and
            reload["positions"] == len(requirements["positions"]) and
            all(free[key]["exact_registered_paths"] == free[key]["registered_paths"] for key in ("B1", "B4"))):
        raise ValueError("Causal graft must pass intact archive replay and free generation before opening the panel")
    verify(graft.MODEL, fit["pins"][str(graft.MODEL)])
    result = runner.register_joint(plan, graft.MODEL)
    extra = {str(path): sha(path) for path in proofs}
    if not extra.items() <= result["pins"].items():
        if any(runner.raw_paths(runner.JOINT_ROLE, shape)[1].exists() for shape in plan["shapes"]):
            raise ValueError("Refuse to change an already used candidate registration")
        result["pins"].update(extra)
        write_json(JOINT, result)
    return result["model"]


def compare(plan, no_candidate):
    runner.summarize(plan, no_candidate)
    report = prior.pinned(RESULT)
    cases = prior.READ(CASES)
    for name, result in report["results"].items():
        outputs = [prior.READ(runner.raw_paths(name, shape)[0])["rows"] for shape in (1, 4)]
        result["strict_by_family"] = dict(Counter(row["family"] for row, a, b in zip(cases, *outputs, strict=True)
                                                  if a["strict"] and b["strict"]))
    write_json(RESULT, report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "controls", "candidate", "compare"))
    cli.add_argument("--no-candidate", action="store_true")
    args = cli.parse_args()
    plan = freeze()
    with patch.multiple(runner, REPORT=REPORT, WORK=WORK, LOCK=LOCK, CASES=CASES, JOINT=JOINT, COUNTS=RESULT,
                        CONTROLS=ROLES, SIZE=SIZE, GPU=GPU, SEED=SEED):
        if args.stage == "controls":
            runner.score(plan, plan["models"])
        elif args.stage == "candidate":
            runner.score(plan, {runner.JOINT_ROLE: admit(plan)})
        elif args.stage == "compare":
            compare(plan, args.no_candidate)
        else:
            print(f"Frozen {SIZE} author programs and {plan['assertions']} isolated assertions", flush=True)


if __name__ == "__main__":
    main()
