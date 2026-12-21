"""Compare the frozen historical runs and the full layer-RoPE re-evaluation."""

import json
from contextlib import chdir

import numpy as np

from drydistill.generation import FORMAL, load_rows
from drydistill.generation_report import bootstrap, read_scores
from scripts.ifeval_fusion_scores import CODING_ROOT
from scripts.ifeval_layer_rope import PLAN, REL_RESULTS, ROPE_SOURCES, WORKSPACE, read_json, verify_lock
from scripts.ifeval_run import REPORTS, write_table

POLICIES = ("shared_yarn", "layer_rope")
CANDIDATE = "code-if-mean"
DONORS = ("olmo-code", "olmo-if")


def histories(workspace, names, locked, new):
    records = {}
    with chdir(workspace):
        scores, stats = read_scores(REL_RESULTS, names, "formal")
        for name in names:
            source = locked["model_sources"][name]
            folder = REL_RESULTS / name
            meta = read_json(folder / "formal.config.json")
            done = read_json(folder / "formal.done.json")
            if (
                meta["input_hash"] != locked["input_manifest_sha256"]
                or meta["model_hash"] != source["manifest"]
                or meta["batch"] != meta["config"]["batch_size"]
            ):
                raise ValueError(f"mismatched scored run for {name} in {workspace}")
            if new and (
                meta["scorer_hashes"]["olmo_decode.py"]
                != locked["position_source_sha256"][str(ROPE_SOURCES[0])]
                or not all(done["verification"]["top1"])
                or max(done["verification"]["relative_logits"]) >= 0.06
            ):
                raise ValueError(f"invalid decoder equivalence check for {name}")
            rows = [json.loads(line) for line in (folder / "formal.jsonl").read_text().splitlines()]
            records[name] = {(r["task"], r["id"]): r for r in rows}
            stats[name]["relative_logits_prefill"] = done["verification"]["relative_logits"][0]
            stats[name]["relative_logits_cached_step"] = done["verification"]["relative_logits"][1]
            stats[name]["decoder_sha256"] = meta["scorer_hashes"]["olmo_decode.py"]
            stats[name]["device"] = done["device"]
    return scores, stats, records


def summarize_tasks(names, views, ids):
    rows, matches, by_id = [], [], []
    for name in names:
        historic, corrected = (records[name] for _, _, records in views)
        for policy, (_, stats, current) in zip(POLICIES, views, strict=True):
            summary = stats[name]
            math = [current[name]["gsm8k", k] for k in ids["gsm8k"]]
            rows.append(
                {
                    "model": name,
                    "policy": policy,
                    "parameters": summary["parameters"],
                    **{
                        task + "_correct": sum(current[name][task, k]["correct"] for k in ids[task])
                        for task in FORMAL
                    },
                    "gsm8k_marked_correct": summary["marked_correct"],
                    "gsm8k_fallback_correct": summary["fallback_correct"],
                    "gsm8k_at_limit": summary["gsm8k_length_limit"],
                    "gsm8k_generative_tokens": sum(r["tokens"] for r in math),
                    "gsm8k_median_generated_tokens": float(np.median([r["tokens"] for r in math])),
                    "gsm8k_at_most_16_tokens": sum(r["tokens"] <= 16 for r in math),
                    "gsm8k_at_most_16_correct": sum(r["tokens"] <= 16 and r["correct"] for r in math),
                    "humaneval_at_limit": summary["humaneval_length_limit"],
                    "generated_tokens": summary["tokens"],
                    **{
                        k: summary[k]
                        for k in (
                            "relative_logits_prefill",
                            "relative_logits_cached_step",
                            "device",
                            "decoder_sha256",
                        )
                    },
                }
            )
        for task, keys in ids.items():
            task_rows = []
            for key in keys:
                a, b = historic[task, key], corrected[task, key]
                item = {
                    "model": name,
                    "task": task,
                    "id": key,
                    "historical_correct": a["correct"],
                    "layer_rope_correct": b["correct"],
                    "historical_finish": a["finish"],
                    "layer_rope_finish": b["finish"],
                    "historical_tokens": a["tokens"],
                    "layer_rope_tokens": b["tokens"],
                    "historical_has_marker": a.get("has_marker", ""),
                    "layer_rope_has_marker": b.get("has_marker", ""),
                    "same_decoded_text": a["text"] == b["text"],
                }
                task_rows.append(item)
            by_id.extend(task_rows)
            matches.append(
                {
                    "model": name,
                    "task": task,
                    "items": len(keys),
                    "same_decoded_text": sum(r["same_decoded_text"] for r in task_rows),
                    "same_correctness": sum(
                        r["historical_correct"] == r["layer_rope_correct"] for r in task_rows
                    ),
                    "only_layer_rope_correct": sum(
                        r["historical_correct"] < r["layer_rope_correct"] for r in task_rows
                    ),
                    "only_historical_correct": sum(
                        r["historical_correct"] > r["layer_rope_correct"] for r in task_rows
                    ),
                    "same_finish": sum(r["historical_finish"] == r["layer_rope_finish"] for r in task_rows),
                }
            )
    return rows, matches, by_id


def paired_effects(plan, names, views):
    joined = {task: np.concatenate([raw[task] for raw, _, _ in views]) for task in FORMAL}
    points, draws = bootstrap(joined, plan["bootstrap_reps"], plan["bootstrap_seed"])
    n = len(names)
    rows = []

    def add(task, comparison, model, reference, point, delta):
        lo, hi = np.percentile(delta, (2.5, 97.5))
        rows.append(
            {
                "task": task,
                "comparison": comparison,
                "model": model,
                "reference": reference,
                "difference_pp": point,
                "ci95_low_pp": lo,
                "ci95_high_pp": hi,
            }
        )

    for task, point in points.items():
        sample = draws[task]
        for i, name in enumerate(names):
            add(task, "policy_change", name, name, point[i + n] - point[i], sample[i + n] - sample[i])
        i = names.index(CANDIDATE)
        donors = [names.index(d) for d in DONORS]
        for ref in (*DONORS, "olmo-base", "best_input_teacher"):
            if ref == "best_input_teacher":
                reference = [point[np.array(donors) + offset].max() for offset in (0, n)]
                ref_samples = [sample[np.array(donors) + offset].max(axis=0) for offset in (0, n)]
            else:
                ji = names.index(ref)
                reference = [point[ji], point[ji + n]]
                ref_samples = [sample[ji], sample[ji + n]]
            diff = [point[i + offset] - baseline for offset, baseline in zip((0, n), reference, strict=True)]
            contrast = [
                sample[i + offset] - baseline for offset, baseline in zip((0, n), ref_samples, strict=True)
            ]
            for policy, score, distribution in zip(POLICIES, diff, contrast, strict=True):
                add(task, policy, CANDIDATE, ref, score, distribution)
            add(task, "change_in_fusion_gain", CANDIDATE, ref, diff[1] - diff[0], contrast[1] - contrast[0])
    return rows


def main():
    plan = read_json(PLAN)
    locked = verify_lock(plan, verify_pos=False)
    names = plan["checkpoints"]
    views = [
        histories(CODING_ROOT, names, locked, new=False),
        histories(WORKSPACE, names, locked, new=True),
    ]
    ids = {t: [r["id"] for r in load_rows(t)] for t in FORMAL}
    scores, changed, per_item = summarize_tasks(names, views, ids)
    paired = paired_effects(plan, names, views)
    write_table(REPORTS / "ifeval_layer_rope_scores.csv", scores)
    write_table(REPORTS / "ifeval_layer_rope_agreement.csv", changed)
    write_table(REPORTS / "ifeval_layer_rope_per_item.csv", per_item)
    write_table(REPORTS / "ifeval_layer_rope_paired.csv", paired)
    for row in paired:
        if row["task"] == "specialty" and row["reference"] in ("best_input_teacher", "olmo-base"):
            print(row, flush=True)


if __name__ == "__main__":
    main()
