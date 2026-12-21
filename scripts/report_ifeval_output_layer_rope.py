"""Apply the unchanged development gate to the three final-output candidates."""

import json
from contextlib import chdir
from pathlib import Path

import numpy as np

from drydistill.generation_report import read_scores
from scripts.ifeval_anchor_layer_rope import PLAN as OLD_PLAN
from scripts.ifeval_anchor_layer_rope import ROPE_LOCK, aliases, pinned_runner
from scripts.ifeval_fusion_scores import item_report
from scripts.ifeval_layer_rope import ROPE_SOURCES, read_json
from scripts.ifeval_output_layer_rope import ARTIFACTS, DECISION, OLD_LOCK, OLD_ROOT, PLAN, ROOT, verify_lock
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json, write_table
from scripts.report_ifeval_anchor_layer_rope import decision, paired_summary

STEM = "ifeval_output_layer_rope"


def coding_scores(plan, reference, workspace=ROOT):
    names = aliases(plan) if reference else plan["candidates"]
    old = OLD_ROOT if reference else workspace
    with chdir(old):
        scores, _ = read_scores(Path("results/generation"), names, "diag")
    return scores


def instruction_scores(plan, names, old_lock, workspace=ROOT, artifacts=ARTIFACTS):
    runner = pinned_runner()
    cfg = read_json(DIRECT_CONFIG)
    _, split = runner.dataset_split(cfg["dataset"])
    keys = split["diagnostic"]
    decoder_sha = read_json(ROPE_LOCK)["position_source_sha256"][str(ROPE_SOURCES[0])]
    runner_sha = read_json(OLD_PLAN)["ifeval_runner_sha256"]
    result, ordered = [], []
    for name in names:
        if name in plan["candidates"]:
            root = workspace
            expected = sha(artifacts / name / "fusion.json")
        else:
            root = OLD_ROOT
            expected = old_lock["sources"][name]["manifest_sha256"]
        path = root / "ifeval" / name
        info = read_json(path / "done.json")
        metadata = read_json(root / "results/generation" / name / "diag.config.json")
        identity = info["fingerprint"]
        if (
            identity["diagnostic"] != keys
            or identity["model"]["manifest_sha256"] != expected
            or identity["decoder_sha256"] != decoder_sha
            or identity["runner_sha256"] != runner_sha
            or identity["protocol_sha256"] != sha(DIRECT_CONFIG)
            or metadata["scorer_hashes"]["olmo_decode.py"] != decoder_sha
            or metadata["model_hash"] != expected
            or not all(info["preflight"]["top1"])
        ):
            raise ValueError(f"unpaired model or decoder for {name}")
        raw = path / "rows.jsonl"
        verify(raw, info["sha256"])
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        by_id = {r["key"]: r for r in rows}
        if len(rows) != len(keys) or set(keys) != by_id.keys():
            raise ValueError(f"incomplete IFEval diagnostic for {name}")
        ordered.append([by_id[k]["strict"] for k in keys])
        for key in keys:
            row = by_id[key]
            result.append(
                {
                    "model": name,
                    "key": key,
                    "generated_tokens": row["generated_tokens"],
                    "finish": row["finish"],
                    "closed_think": row["closed_think"],
                    "strict": row["strict"],
                    "loose": row["loose"],
                    "raw_strict": row["raw_strict"],
                    "raw_loose": row["raw_loose"],
                }
            )
    return np.array(ordered, dtype=np.float64), result


def main():
    plan = read_json(PLAN)
    verify_lock(plan)
    earlier = read_json(OLD_PLAN)
    verify("configs/ifeval_direct_diag.json", earlier["ifeval_direct_sha256"])
    refs, candidates = aliases(plan), plan["candidates"]
    old_lock = read_json(OLD_LOCK)
    old, new = (coding_scores(plan, reference) for reference in (True, False))
    names = [*refs, *candidates]
    score = {task: np.concatenate([old[task], new[task]], axis=0) for task in old}
    score["ifeval_direct"], items = instruction_scores(plan, names, old_lock)
    if {t: m.shape[1] for t, m in score.items()} != plan["diagnostics"]:
        raise ValueError("output-side diagnostics have incomplete task sizes")
    paired = paired_summary(names, score, plan)
    counter = candidates[-1]
    counter_plan = {**plan, "diagnostic_control": counter}
    paired.extend(r for r in paired_summary(names, score, counter_plan) if r["reference"] == counter)
    write_table(REPORTS / (STEM + "_paired.csv"), paired)
    write_table(REPORTS / (STEM + "_ifeval_per_item.csv"), items)
    write_table(
        REPORTS / (STEM + "_coding_per_item.csv"), item_report(refs, OLD_ROOT) + item_report(candidates, ROOT)
    )
    floors, considered, selected = decision(names, score, paired, plan)
    actual = {
        "plan_sha256": sha(PLAN),
        "paired_score_sha256": sha(REPORTS / (STEM + "_paired.csv")),
        "minimum_correct_by_task": floors,
        "diagnostic_counts": {
            name: {t: int(matrix[i].sum()) for t, matrix in score.items()} for i, name in enumerate(names)
        },
        "evaluated_candidates": considered,
        "selected": selected,
    }
    if DECISION.exists() and read_json(DECISION) != actual:
        raise ValueError("the frozen selection outcome would change")
    write_json(DECISION, actual)
    print(json.dumps(actual, indent=2), flush=True)


if __name__ == "__main__":
    main()
