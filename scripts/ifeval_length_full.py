"""Report full-cohort GSM8K sensitivity with the original checkpoints and decoder."""

import argparse
import subprocess
import sys
from contextlib import chdir
from decimal import Decimal
from pathlib import Path

import numpy as np

from drydistill.generation import load_rows
from drydistill.generation_report import bootstrap, read_scores, scorer_hashes
from scripts.ifeval_fusion_scores import CODING_ROOT
from scripts.ifeval_length_pairing import (
    NEW_LONG,
    OLD_LONG,
    RELATIVE_RESULTS,
    group,
    last_number_matches,
    metrics,
    read_gsm,
    read_json,
)
from scripts.ifeval_run import REPORTS, sha, verify, write_json, write_table

PLAN = Path("configs/ifeval_length_full.json")
LOCK = REPORTS / "ifeval_length_full_lock.json"
FULL_ROOT = Path("results/ifeval_fusion/length2048_full")
CANDIDATE = "code-if-mean"
TEACHERS = ("olmo-code", "olmo-math", "olmo-if")


def verified_config(plan):
    verify("configs/generation.json", plan["short_config_sha256"])
    verify(OLD_LONG / "configs/generation.json", plan["long_config_sha256"])
    verify("src/drydistill/generation.py", plan["generation_source_sha256"])
    short, long = [read_json(root / "configs/generation.json") for root in (Path.cwd(), OLD_LONG)]
    if (
        short["math"]["max_new"] != plan["short_max_new"]
        or long["math"]["max_new"] != plan["long_max_new"]
        or long["cache_length"] != plan["long_cache"]
        or short["batch_size"] != plan["batch_size"]
        or long["batch_size"] != plan["batch_size"]
    ):
        raise ValueError("unexpected full-cohort length protocol")
    return short, long


def freeze(plan):
    if LOCK.exists():
        raise FileExistsError(LOCK)
    verified_config(plan)
    short = read_gsm(CODING_ROOT, [*plan["cached_full_2048"], *plan["newly_run"]])
    old = read_gsm(OLD_LONG, plan["cached_full_2048"])
    data = {
        "plan_sha256": sha(PLAN),
        "original_population_sha256": sha("data/diagnostics/manifest.json"),
        "model_manifest_sha256": {m: meta["model_hash"] for m, (meta, _) in short.items()},
        "baseline_output_sha256": {
            str(path): sha(path)
            for workdir, run in ((CODING_ROOT, short), (OLD_LONG, old))
            for name in run
            for path in [workdir / RELATIVE_RESULTS / name / "formal.jsonl"]
        },
    }
    write_json(LOCK, data)


def lock_verified():
    data = read_json(LOCK)
    verify(PLAN, data["plan_sha256"])
    verify("data/diagnostics/manifest.json", data["original_population_sha256"])
    for path, digest in data["baseline_output_sha256"].items():
        verify(path, digest)
    return data


def run(plan, models, device):
    if not models or set(models) - set(plan["newly_run"]):
        raise ValueError("run accepts only the two missing full-cohort checkpoints")
    data = lock_verified()
    verified_config(plan)
    FULL_ROOT.mkdir(parents=True, exist_ok=True)
    for name, ref in {
        "configs": OLD_LONG / "configs",
        "data": Path("data"),
        "artifacts": CODING_ROOT / "artifacts",
    }.items():
        link = FULL_ROOT / name
        if not link.is_symlink():
            link.symlink_to(ref.resolve(), target_is_directory=True)
        if link.resolve() != ref.resolve():
            raise ValueError(f"unexpected full-cohort input path: {link}")
    for name in models:
        relative = (
            f"data/models/{name}/source.json"
            if name.startswith("olmo-")
            else f"artifacts/f/{name}/fusion.json"
        )
        verify(FULL_ROOT / relative, data["model_manifest_sha256"][name])
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "drydistill.generation",
                name,
                "--mode",
                "formal",
                "--batch",
                str(plan["batch_size"]),
                "--device",
                device,
            ],
            cwd=FULL_ROOT,
            check=True,
        )


def compare_vector(vector, reps, rng):
    values, counts = np.unique(vector, return_counts=True)
    draws = rng.multinomial(len(vector), counts / len(vector), size=reps)
    low, high = np.percentile(100 * (draws @ values) / len(vector), (2.5, 97.5))
    return 100 * vector.mean(), low, high


def full_sensitive_specialty(names, math, code, plan):
    scores, draws = bootstrap(
        {"gsm8k": math, "humaneval": code}, plan["bootstrap_reps"], plan["bootstrap_seed"]
    )
    refs = [names.index(m) for m in TEACHERS]
    value = scores["specialty"][refs].max()
    reference = draws["specialty"][refs].max(axis=0)
    result = []
    for i, name in enumerate(names):
        low, high = np.percentile(draws["specialty"][i] - reference, (2.5, 97.5))
        result.append(
            {
                "model": name,
                "gsm8k_correct_2048": int(math[i].sum()),
                "humaneval_correct_frozen": int(code[i].sum()),
                "math_code_equal_weight": scores["specialty"][i],
                "vs_best_full_teacher_pp": scores["specialty"][i] - value,
                "paired_95_low_pp": low,
                "paired_95_high_pp": high,
            }
        )
    return result


def verified_full_data(plan, data, names):
    _, long_cfg = verified_config(plan)
    short = read_gsm(CODING_ROOT, names)
    long = {
        **read_gsm(OLD_LONG, plan["cached_full_2048"]),
        **read_gsm(FULL_ROOT, plan["newly_run"]),
    }
    keys = [r["id"] for r in load_rows("gsm8k")]
    if len(keys) != plan["gsm8k_items"]:
        raise ValueError("incorrect full GSM8K population")
    for name in names:
        (a, original), (b, extended) = short[name], long[name]
        if (
            tuple(sorted(original)) != tuple(sorted(extended))
            or set(extended) != set(keys)
            or b["input_hash"] != data["original_population_sha256"]
            or b["model_hash"] != data["model_manifest_sha256"][name]
            or b["batch"] != a["batch"]
            or b["batch"] != plan["batch_size"]
            or b["config"] != long_cfg
            or b["tokenizer_hash"] != a["tokenizer_hash"]
            or scorer_hashes(b) != scorer_hashes(a)
        ):
            raise ValueError(f"mismatched full-cohort artifacts for {name}")
    return short, long, keys


def report(plan):
    locked = lock_verified()
    names = [*plan["cached_full_2048"], *plan["newly_run"]]
    short, long, keys = verified_full_data(plan, locked, names)
    with chdir(CODING_ROOT):
        official, _ = read_scores(RELATIVE_RESULTS, names, "formal")
    pilot = read_gsm(NEW_LONG, plan["newly_run"])
    gold = {r["id"]: Decimal(r["answer"].replace(",", "")) for r in load_rows("gsm8k")}
    full_items, totals, pairing, completion_groups, completion_curve = [], [], [], [], []
    rng = np.random.default_rng(plan["bootstrap_seed"])
    old, new = [], []
    for name in names:
        aligned = []
        for key in keys:
            original, extended = short[name][1][key], long[name][1][key]
            values = metrics(original, extended)
            values["short_last_number_disagreement"] = int(
                original["correct"] != last_number_matches(original["text"], gold[key])
            )
            values["long_last_number_disagreement"] = int(
                extended["correct"] != last_number_matches(extended["text"], gold[key])
            )
            aligned.append(values)
            full_items.append(
                {
                    "id": key,
                    "model": name,
                    "short_finish": original["finish"],
                    "long_finish": extended["finish"],
                    **values,
                }
            )
        for budget in (128, 256, 512, 1024, 1536, 2048):
            completed = [
                row for row in long[name][1].values() if row["finish"] != "length" and row["tokens"] <= budget
            ]
            completion_curve.append(
                {
                    "model": name,
                    "budget": budget,
                    "items": len(keys),
                    "finished": len(completed),
                    "finished_correct": sum(r["correct"] for r in completed),
                    "finished_marked_correct": sum(r["correct"] * r["has_marker"] for r in completed),
                }
            )
        overlap = pilot[name][1] if name in pilot else {}
        totals.append(
            {
                "model": name,
                "items": len(keys),
                **{k: sum(r[k] for r in aligned) for k in aligned[0]},
                "pilot_paired_texts": len(overlap),
                "pilot_same_full_budget_texts": sum(
                    row["text"] == long[name][1][k]["text"] for k, row in overlap.items()
                ),
                "pilot_same_full_budget_scores": sum(
                    row["correct"] == long[name][1][k]["correct"] for k, row in overlap.items()
                ),
            }
        )
        old.append([r["short_correct"] for r in aligned])
        new.append([r["long_correct"] for r in aligned])
    old, new = np.array(old), np.array(new)
    i = names.index(CANDIDATE)
    for j, ref in enumerate(names):
        if i == j:
            continue
        at_512, at_2048 = old[i] - old[j], new[i] - new[j]
        for endpoint, vector in (
            ("short_effect", at_512),
            ("long_effect", at_2048),
            ("effect_change", at_2048 - at_512),
        ):
            point, low, high = compare_vector(vector, plan["bootstrap_reps"], rng)
            pairing.append(
                {
                    "model": CANDIDATE,
                    "reference": ref,
                    "endpoint": endpoint,
                    "items": len(keys),
                    "estimate_pp": point,
                    "ci95_low_pp": low,
                    "ci95_high_pp": high,
                }
            )
        for budget, runs in ((512, short), (2048, long)):
            a, b = runs[ref][1], runs[CANDIDATE][1]
            for state in ("00", "01", "10", "11"):
                selected = [k for k in keys if group(a[k], b[k]) == state]
                ref_correct = sum(a[k]["correct"] for k in selected)
                candidate_correct = sum(b[k]["correct"] for k in selected)
                completion_groups.append(
                    {
                        "model": CANDIDATE,
                        "reference": ref,
                        "budget": budget,
                        "cutoff_ref_mean": state,
                        "items": len(selected),
                        "reference_correct": ref_correct,
                        "candidate_correct": candidate_correct,
                        "net_gain_items": candidate_correct - ref_correct,
                    }
                )
    write_table(REPORTS / "ifeval_length_full_totals.csv", totals)
    write_table(REPORTS / "ifeval_length_full_per_item.csv", full_items)
    write_table(REPORTS / "ifeval_length_full_paired.csv", pairing)
    write_table(REPORTS / "ifeval_length_full_completion_groups.csv", completion_groups)
    write_table(REPORTS / "ifeval_length_full_completion_curve.csv", completion_curve)
    write_table(
        REPORTS / "ifeval_length_full_specialty.csv",
        full_sensitive_specialty(names, new, official["humaneval"], plan),
    )
    for record in pairing:
        if record["reference"] == "olmo-code":
            print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("models", nargs="*")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    plan = read_json(PLAN)
    if args.action == "freeze":
        freeze(plan)
    elif args.action == "run":
        run(plan, args.models, args.device)
    else:
        report(plan)


if __name__ == "__main__":
    main()
