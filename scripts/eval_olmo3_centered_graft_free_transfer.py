"""Evaluate the centered physical row through free native generation on two revealed panels."""

from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo3_archive_branch_graft as author
from scripts import eval_olmo3_graft_prompt_invariance as paraphrase
from scripts import olmo3_graft_centered_grid as centered
from scripts.ifeval_run import sha, verify, write_json


graft, prior, runner = author.graft, author.prior, author.runner
REPORT, WORK = centered.REPORT / "free_transfer", centered.WORK / "free_transfer"


def source_output(source, role, shape, source_protocol, expected_cases):
    name = f"{role}_b{shape}.json"
    raw, receipt = source.WORK / name, source.REPORT / name
    seal = prior.READ(receipt)
    verify(raw, seal["raw_sha256"])
    verify(source_protocol, seal["registration_sha256"])
    rows = prior.READ(raw)["rows"]
    if [row["id"] for row in rows] != expected_cases or seal["gpu"] != source.GPU:
        raise ValueError("The baseline raw output changed scope")
    return rows, receipt


def freeze(source):
    report, work = REPORT / source.REPORT.name, WORK / source.REPORT.name
    lock = report / "protocol.json"
    previous = source.freeze()
    if lock.exists():
        return prior.pinned(lock)
    fit, replay, free = (prior.pinned(path) for path in (centered.FIT, centered.RELOAD, centered.FREE))
    if not (fit["published"] and replay["reload_pass"] and free["ready_for_public"] and
            free["short_negative_b1"]["kept"] and
            all(free[k]["exact_registered_paths"] == free[k]["registered_paths"] for k in ("B1", "B4"))):
        raise ValueError("The centered candidate must physically qualify before evaluating free transfer")
    verify(centered.MODEL, fit["pins"][str(centered.MODEL)])
    baseline_registration = source.JOINT if source is author else source.LOCK
    for shape in previous["shapes"]:
        source_output(source, graft.ROLE, shape, baseline_registration, previous["cases"])
    spec = prior.READ(centered.MODEL)
    before = prior.READ(graft.MODEL)
    if (sha(Path(spec["path"]) / "tokenizer.json") != sha(Path(before["path"]) / "tokenizer.json") or
            before["parameters"] != spec["parameters"]):
        raise ValueError("Compare the paired shapes at the original parameter count and exact shared tokenizer")
    paths = (Path(__file__), Path(runner.__file__), source.LOCK, source.CASES, baseline_registration,
             centered.MODEL, centered.FIT, centered.RELOAD, centered.FREE, graft.MODEL)
    report.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, mode=0o700, exist_ok=True)
    plan = {"pins": {str(p): sha(p) for p in paths}, "cases": previous["cases"], "models": {centered.ROLE: spec},
            "gpu": previous["gpu"], "shapes": previous["shapes"], "cap": previous["cap"],
            "stops": previous["stops"], "parameters": previous["parameters"],
            "scope": "Retrospective independent-of-fitting evaluation on the already revealed panel. "
                     "Preserve source prompt IDs, order and native geometries on the original device. Compare "
                     "the only already-qualified centered row with the original single-row graft. "
                     "The centered fit did not read any panel output or prompt."}
    write_json(lock, plan)
    return plan


def metrics(rows, shape):
    lengths = [len(row["tokens"]) + int(row["terminal"] is not None) for row in rows]
    return {"strict": sum(row["strict"] for row in rows), "eos": sum(row["terminal"] is not None for row in rows),
            "delivered_tokens": sum(lengths),
            "batch_rounds": sum(max(lengths[i:i + shape]) for i in range(0, len(lengths), shape))}


def evaluate(source):
    plan = freeze(source)
    report, work = REPORT / source.REPORT.name, WORK / source.REPORT.name
    lock, output = report / "protocol.json", report / "outcome.json"
    if output.exists():
        return prior.pinned(output)
    comparisons, pins, masks = {}, {str(lock): sha(lock)}, {}
    with patch.multiple(runner, REPORT=report, WORK=work, LOCK=lock, CASES=source.CASES):
        runner.score(plan, plan["models"])
        for shape in plan["shapes"]:
            raw, receipt = runner.raw_paths(centered.ROLE, shape)
            seal = prior.READ(receipt)
            verify(raw, seal["raw_sha256"])
            verify(lock, seal["registration_sha256"])
            baseline_registration = source.JOINT if source is author else source.LOCK
            before, before_receipt = source_output(source, graft.ROLE, shape, baseline_registration, plan["cases"])
            after = prior.READ(raw)["rows"]
            identical = [a["tokens"] == b["tokens"] and a["terminal"] == b["terminal"]
                         for a, b in zip(before, after, strict=True)]
            masks[shape] = ([a["strict"] for a in before], [a["strict"] for a in after])
            comparisons[f"B{shape}"] = {"before": metrics(before, shape), "after": metrics(after, shape),
                                         "exact_outputs": sum(identical),
                                         "different": [case for case, same in zip(plan["cases"], identical, strict=True)
                                                       if not same]}
            for evidence in (before_receipt, receipt):
                pins[str(evidence)] = sha(evidence)
    both = [[a and b for a, b in zip(masks[1][i], masks[4][i], strict=True)] for i in range(2)]
    strict = {"before": sum(both[0]), "after": sum(both[1]),
              "gains": [case for case, a, b in zip(plan["cases"], *both, strict=True) if b and not a],
              "losses": [case for case, a, b in zip(plan["cases"], *both, strict=True) if a and not b]}
    result = {"pins": pins, "n": len(plan["cases"]), "both_strict": strict, "comparisons": comparisons}
    write_json(output, result)
    print(source.REPORT.name, strict, comparisons, flush=True)
    return result


if __name__ == "__main__":
    for panel in (paraphrase, author):
        evaluate(panel)
