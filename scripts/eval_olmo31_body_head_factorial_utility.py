"""Reuse the frozen full-choice public utility scorer for the same body/head cells."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_body_head_factorial as factorial
from scripts import score_olmo31_margin_transport_larger_utility as margin
from scripts.ifeval_run import sha, verify

REPORT = factorial.REPORT / "public_utility"
WORK = factorial.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
READ, runner = factorial.READ, margin.PREVIOUS
TASKS = runner.TASKS
COHORTS = {"short": list(TASKS[:2]), "long": list(TASKS[2:])}
FILES = ("config.json", "tokenizer.json", "mapping.json", factorial.high_base.MODEL)
ARCHIVES = (
    (margin.PAIR.transfer.ROLE, margin.PAIR.RESULT, margin.PAIR.LOCK),
    (margin.ROLE, margin.WORK, margin.LOCK),
)
NEW_CELLS = tuple(
    factorial.cell(body, h) for body in (factorial.BASE, factorial.HIGH) for h in factorial.HEADS
)


def alias(cell):
    return cell.replace("/", "__")


def freeze():
    study = factorial.freeze()
    registration = READ(factorial.REGISTRY)
    verify(factorial.LOCK, registration["protocol_sha256"])
    verify(factorial.STRUCTURAL, registration["receipt_sha256"])
    fixed = study["fixed_models"] | {factorial.HIGH: registration["models"]}
    original = READ(margin.LOCK)
    contract = {key: original[key] for key in ("datasets", "scorer", "settings", "gate")}
    pins = {
        str(path): sha(path)
        for path in (Path(__file__), factorial.LOCK, factorial.REGISTRY, *[item[2] for item in ARCHIVES])
    }
    for path, digest in contract["scorer"].items():
        verify(path, digest)
    for task in TASKS:
        corpus = contract["datasets"][task]["file"]
        verify(corpus["path"], corpus["sha256"])
    frozen_files, paths, parameters, marks = {}, {}, {}, {}
    for body, models in fixed.items():
        for head, model in models.items():
            cell = factorial.cell(body, head)
            key = alias(cell)
            folder = Path(model["path"])
            files = {
                name: {
                    "path": str(folder / name),
                    "sha256": model["shards"][name] if name in model["shards"] else sha(folder / name),
                }
                for name in FILES
            }
            for name, digest in model["metadata"].items():
                if name in files and files[name]["sha256"] != digest:
                    raise ValueError(f"Registered utility model metadata changed for {cell}")
            frozen_files[key], paths[key], parameters[key] = files, str(folder), model["parameters"]
            marks[key] = runner.identity(folder / factorial.high_base.MODEL)
    for head, (role, _, lock) in zip(factorial.HEADS, ARCHIVES, strict=True):
        before = READ(lock)
        target = alias(factorial.cell(factorial.LOW, head))
        if (
            any(before[k] != v for k, v in contract.items())
            or before["model_paths"][role] != paths[target]
            or before["count"] != parameters[target]
            or before["frozen_files"][role] != frozen_files[target]
        ):
            raise ValueError("Read-only public archive is not the exact frozen 1.612 factorial role")
    plan = contract | {
        "pins": pins,
        "frozen_files": frozen_files,
        "model_paths": paths,
        "parameters": parameters,
        "shard_identities": marks,
        "contrasts": study["contrasts"],
        "cohorts": COHORTS,
        "scope": "Original 14,256 PIQA, ARC-Easy and HellaSwag choice scores, identical corpus, exact "
        "tokenizer, and standard BF16 likelihood scorer with FP32 cross entropy. Weight each of the three "
        "tasks equally. Reuse both authenticated 1.612 archives and directly score only the four 5.098 cells. "
        "Paired bootstrap draws use the empirical signed contrast within each task and fixed seeds for every "
        "cell. Body/head comparison is repeated here as a general utility endpoint, independent of held "
        "free-generation math/code. Do not select or tune checkpoints based on these scores.",
    }
    factorial.write_once(LOCK, plan)
    return plan


def checked_new(plan, cell):
    role = alias(cell)
    files = plan["frozen_files"][role]
    shard = files[factorial.high_base.MODEL]["path"]
    if runner.identity(Path(shard)) != plan["shard_identities"][role]:
        raise ValueError("The frozen physical model file identity changed")
    for name, source in files.items():
        if name != factorial.high_base.MODEL:
            verify(source["path"], source["sha256"])
    return role


def run(plan, cell, cohort, gpu):
    role = checked_new(plan, cell)
    with patch.multiple(runner, ROLE=role, LOCK=LOCK, result_path=lambda _: WORK):
        runner.run(plan, COHORTS[cohort], f"cuda:{gpu}")


def records(plan, include_new):
    scores, evidence = {}, {}
    for head, (role, path, lock) in zip(factorial.HEADS, ARCHIVES, strict=True):
        scores[factorial.cell(factorial.LOW, head)] = [
            runner.gate.checked_runs(READ(lock), path, role, task) for task in TASKS
        ]
        for task in TASKS:
            for name in ("collected.json", f"{task}.jsonl"):
                data = path / task / role / name
                evidence[str(data)] = sha(data)
    if include_new:
        for cell in NEW_CELLS:
            role = checked_new(plan, cell)
            scores[cell] = [runner.gate.checked_runs(plan, WORK, role, task) for task in TASKS]
            for task in TASKS:
                for name in ("collected.json", f"{task}.jsonl"):
                    data = WORK / task / role / name
                    evidence[str(data)] = sha(data)
    first = next(iter(scores.values()))
    output = {}
    for cell, collection in scores.items():
        output[cell] = {}
        for task, (base, old), (model, rows) in zip(TASKS, first, collection, strict=True):
            if (
                [(row["id"], row["label"]) for row in rows] != [(row["id"], row["label"]) for row in old]
                or model["protocol"] != base["protocol"]
                or model["data"] != base["data"]
                or model["parameters"] != plan["parameters"][alias(cell)]
            ):
                raise ValueError(
                    f"Public scoring, complete pairing or parameter count differs for {cell}/{task}"
                )
            output[cell][task] = np.array([row["correct"] for row in rows], dtype=int)
    return output, evidence


def summarize(plan, include_new):
    scores, evidence = records(plan, include_new)
    contrasts = {}
    reps, seed = (plan["settings"][key] for key in ("paired_bootstrap", "seed"))
    alpha = 0.025 / len(plan["contrasts"])
    for label, coefficients in plan["contrasts"].items():
        if not coefficients.keys() <= scores.keys():
            continue
        by_task, samples = {}, []
        for i, task in enumerate(TASKS):
            difference = sum(weight * scores[key][task] for key, weight in coefficients.items())
            support, freq = np.unique(difference, return_counts=True)
            rng = np.random.default_rng(seed + i)
            paired = (
                100
                * rng.multinomial(len(difference), freq / len(difference), size=reps).dot(support)
                / len(difference)
            )
            samples.append(paired)
            info = {
                "n": len(difference),
                "delta_pp": float(100 * difference.mean()),
                "ci95_pp": np.quantile(paired, [0.025, 0.975]).tolist(),
            }
            if len(coefficients) == 2:
                info["gains"] = int((difference > 0).sum())
                info["losses"] = int((difference < 0).sum())
            by_task[task] = info
        macro = np.mean(samples, axis=0)
        contrasts[label] = {
            "tasks": by_task,
            "macro_delta_pp": float(np.mean([row["delta_pp"] for row in by_task.values()])),
            "macro_ci95_pp": np.quantile(macro, [0.025, 0.975]).tolist(),
            "macro_ci95_bonferroni_pp": np.quantile(macro, [alpha, 1 - alpha]).tolist(),
        }
    result = {
        "protocol_sha256": sha(LOCK),
        "counts": {cell: {task: int(a.sum()) for task, a in rows.items()} for cell, rows in scores.items()},
        "full_questions_per_cell": sum(plan["datasets"][task]["documents"] for task in TASKS),
        "paired": contrasts,
        "source_receipts": evidence,
    }
    target = REPORT / ("factorial.json" if include_new else "existing_pair.json")
    factorial.write_once(target, result)
    print(target, sha(target), result["counts"], result["paired"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("freeze", "archive-report", "report"):
        sub.add_parser(name)
    command = sub.add_parser("run")
    command.add_argument("cell", choices=NEW_CELLS)
    command.add_argument("cohort", choices=tuple(COHORTS))
    command.add_argument("--gpu", type=int, required=True)
    args = ap.parse_args()
    plan = freeze()
    if args.stage == "run":
        run(plan, args.cell, args.cohort, args.gpu)
    elif args.stage != "freeze":
        summarize(plan, include_new=args.stage == "report")
    else:
        print(LOCK, sha(LOCK), flush=True)
