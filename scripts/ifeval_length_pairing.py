"""Freeze a matched long-budget GSM8K sample and quantify the short-budget gain."""

import argparse
import json
import subprocess
import sys
from contextlib import chdir
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path

from drydistill.generation import NUM, load_rows
from drydistill.generation_report import read_scores, scorer_hashes
from scripts.ifeval_fusion_scores import CODING_ROOT
from scripts.ifeval_run import REPORTS, sha, verify, write_json, write_table

RULE = Path("configs/ifeval_length_pairing.json")
LOCK = REPORTS / "ifeval_length_lock.json"
OLD_LONG = Path("results/length2048")
NEW_LONG = Path("results/ifeval_fusion/length2048")
MODEL_NAMES = ("olmo-base", "olmo-code", "olmo-if", "code-if-mean")
REUSED_LONG = MODEL_NAMES[:2]
GENERATED_LONG = MODEL_NAMES[2:]
RELATIVE_RESULTS = Path("results/generation")


def read_json(path):
    return json.loads(path.read_text())


def read_gsm(root, names):
    data = {}
    with chdir(root):
        read_scores(RELATIVE_RESULTS, names, "formal")
        for name in names:
            path = RELATIVE_RESULTS / name / "formal.jsonl"
            meta = read_json(path.with_suffix(".config.json"))
            data[name] = (meta, {})
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["task"] == "gsm8k":
                    data[name][1][row["id"]] = row
    return data


def group(code, fusion):
    a, b = code["finish"] == "length", fusion["finish"] == "length"
    return f"{int(a)}{int(b)}"


def prepare(cfg, frozen):
    verify("configs/generation.json", cfg["short_config_sha256"])
    verify(OLD_LONG / "configs/generation.json", cfg["long_config_sha256"])
    verify("src/drydistill/generation.py", cfg["generation_source_sha256"])
    root = NEW_LONG.resolve()
    (root / "configs").mkdir(parents=True, exist_ok=True)
    data = root / "data" / "diagnostics"
    data.mkdir(parents=True, exist_ok=True)
    (root / "artifacts").mkdir(parents=True, exist_ok=True)
    for link, source in (
        (root / "data/models", Path("data/models")),
        (root / "artifacts/f", CODING_ROOT / "artifacts/f"),
    ):
        if not link.is_symlink():
            link.symlink_to(source.resolve(), target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError(f"unexpected path {link}")
    manifest = Path("data/diagnostics/manifest.json")
    verify(manifest, frozen["population_input_sha256"])
    population = read_json(manifest)
    gsm = manifest.with_name("gsm8k.jsonl")
    verify(gsm, population[gsm.name])
    keys = {key for g in frozen["strata"].values() for key in g["sample_ids"]}
    lines = [line for line in gsm.read_bytes().splitlines(keepends=True) if json.loads(line)["id"] in keys]
    if len(lines) != len(keys):
        raise ValueError("frozen sample IDs do not match the original GSM8K prompts")
    files = {
        data / "gsm8k.jsonl": b"".join(lines),
        data / "humaneval.jsonl": b"",
        root / "configs/generation.json": (OLD_LONG / "configs/generation.json").read_bytes(),
    }
    for path, contents in files.items():
        if path.exists() and path.read_bytes() != contents:
            raise ValueError(f"existing length-control input differs: {path}")
        path.write_bytes(contents)
    write_json(data / "manifest.json", {path.name: sha(path) for path in files if path.parent == data})


def freeze(cfg):
    if LOCK.exists():
        raise FileExistsError(LOCK)
    short = read_gsm(CODING_ROOT, MODEL_NAMES)
    old_long = read_gsm(OLD_LONG, REUSED_LONG)
    keys = [r["id"] for r in load_rows("gsm8k")]
    if len(keys) != 1319:
        raise ValueError("incomplete short-budget population")
    strata = {key: {"population": 0, "sample_ids": []} for key in ("00", "01", "10", "11")}
    for key in sorted(keys, key=lambda k: sha256(f"{cfg['cohort']}:{k}".encode()).hexdigest()):
        g = strata[group(short[cfg["reference"]][1][key], short[cfg["candidate"]][1][key])]
        g["population"] += 1
        if len(g["sample_ids"]) < cfg["sample_per_stratum"]:
            g["sample_ids"].append(key)
    inputs = {}
    for root, names in ((CODING_ROOT, short), (OLD_LONG, old_long)):
        for name in names:
            raw = root / RELATIVE_RESULTS / name / "formal.jsonl"
            inputs[str(raw)] = sha(raw)
    frozen = {
        "selection_rule_sha256": sha(RULE),
        "population_input_sha256": sha("data/diagnostics/manifest.json"),
        "source_output_sha256": inputs,
        "model_manifest_sha256": {name: meta["model_hash"] for name, (meta, _) in short.items()},
        "strata": strata,
    }
    prepare(cfg, frozen)
    write_json(LOCK, frozen)
    print({k: (g["population"], len(g["sample_ids"])) for k, g in strata.items()}, flush=True)


def verified_lock():
    frozen = read_json(LOCK)
    verify(RULE, frozen["selection_rule_sha256"])
    for path, digest in frozen["source_output_sha256"].items():
        verify(path, digest)
    return frozen


def run(cfg, models, device):
    frozen = verified_lock()
    prepare(cfg, frozen)
    if not models or set(models) - set(GENERATED_LONG):
        raise ValueError("generation only accepts the two missing long-budget checkpoints")
    batch = read_json(NEW_LONG / "configs/generation.json")["batch_size"]
    for name in models:
        marker = "source.json" if name.startswith("olmo-") else "fusion.json"
        model_home = NEW_LONG / ("data/models" if name.startswith("olmo-") else "artifacts/f")
        verify(model_home / name / marker, frozen["model_manifest_sha256"][name])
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
                str(batch),
                "--device",
                device,
            ],
            cwd=NEW_LONG,
            check=True,
        )


def report_short(cfg, short):
    candidate = cfg["candidate"]
    rows = []
    for ref in MODEL_NAMES:
        if ref == candidate:
            continue
        reference, fusion = short[ref][1], short[candidate][1]
        for cut in ("00", "01", "10", "11"):
            for marker in ("00", "01", "10", "11"):
                paired = [
                    (a, fusion[k])
                    for k, a in reference.items()
                    if group(a, fusion[k]) == cut
                    and (f"{int(a['has_marker'])}{int(fusion[k]['has_marker'])}" == marker)
                ]
                if not paired:
                    continue
                ref_pass = sum(a["correct"] for a, _ in paired)
                mean_pass = sum(b["correct"] for _, b in paired)
                rows.append(
                    {
                        "reference": ref,
                        "cutoff_ref_mean": cut,
                        "marked_ref_mean": marker,
                        "items": len(paired),
                        "reference_correct": ref_pass,
                        "mean_correct": mean_pass,
                        "net_mean_gain_items": mean_pass - ref_pass,
                        "mean_only_correct": sum(a["correct"] < b["correct"] for a, b in paired),
                        "reference_only_correct": sum(a["correct"] > b["correct"] for a, b in paired),
                    }
                )
    write_table(REPORTS / "ifeval_length_short_groups.csv", rows)


def last_number_matches(text, true_number):
    numbers = NUM.findall(text)
    try:
        return bool(numbers) and Decimal(numbers[-1].replace(",", "")) == true_number
    except InvalidOperation:
        return False


def extractors_report(short, long, strata):
    gold = {r["id"]: Decimal(r["answer"].replace(",", "")) for r in load_rows("gsm8k")}
    rows = []
    cohorts = [
        ("512_full", short, list(gold), {k: 1.0 for k in gold}, MODEL_NAMES),
        ("2048_full_cached", long, list(gold), {k: 1.0 for k in gold}, REUSED_LONG),
    ]
    weights = {
        key: s["population"] / len(s["sample_ids"]) for s in strata.values() for key in s["sample_ids"]
    }
    cohorts.append(("2048_population_weighted", long, list(weights), weights, MODEL_NAMES))
    for cohort, runs, keys, weights, names in cohorts:
        total = sum(weights.values())
        for name in names:
            generated = runs[name][1]
            values = [generated[key] for key in keys]
            original = sum(weights[k] * r["correct"] for k, r in zip(keys, values, strict=True))
            literal_matches = [
                last_number_matches(r["text"], gold[k]) for k, r in zip(keys, values, strict=True)
            ]
            literal = sum(weights[k] * correct for k, correct in zip(keys, literal_matches, strict=True))
            explicit = sum(
                weights[k] * r["has_marker"] * r["correct"] for k, r in zip(keys, values, strict=True)
            )
            rows.append(
                {
                    "cohort": cohort,
                    "model": name,
                    "items": len(keys),
                    "frozen_accuracy_pct": 100 * original / total,
                    "last_number_accuracy_pct": 100 * literal / total,
                    "marked_correct_pct": 100 * explicit / total,
                    "unmarked_correct_pct": 100 * (original - explicit) / total,
                    "frozen_minus_last_number_pp": 100 * (original - literal) / total,
                    "item_score_disagreements": sum(
                        r["correct"] != correct for r, correct in zip(values, literal_matches, strict=True)
                    ),
                }
            )
    write_table(REPORTS / "ifeval_length_extractors.csv", rows)


def same_prefix(short, long):
    if short["finish"] == "length":
        return long["text"].startswith(short["text"])
    return short["text"] == long["text"]


def metrics(short, long):
    same = same_prefix(short, long)
    change = long["correct"] - short["correct"]
    return {
        "short_correct": short["correct"],
        "long_correct": long["correct"],
        "short_marked": int(short["has_marker"]),
        "long_marked": int(long["has_marker"]),
        "short_marked_correct": short["correct"] * int(short["has_marker"]),
        "long_marked_correct": long["correct"] * int(long["has_marker"]),
        "short_cutoff": int(short["finish"] == "length"),
        "long_cutoff": int(long["finish"] == "length"),
        "same_prefix": int(same),
        "same_prefix_gain": int(same and change == 1),
        "same_prefix_loss": int(same and change == -1),
        "same_prefix_resolved_gain": int(
            same and change == 1 and short["finish"] == "length" and long["finish"] != "length"
        ),
        "same_prefix_marked_gain": int(same and change == 1 and long["has_marker"]),
        "different_prefix_gain": int(not same and change == 1),
        "different_prefix_loss": int(not same and change == -1),
        "short_tokens": short["tokens"],
        "long_tokens": long["tokens"],
    }


def paired_estimates(rows, strata, short, cfg):
    import numpy as np

    samples = {g: [r for r in rows if r["stratum"] == g] for g in strata}
    candidate = cfg["candidate"]
    total = sum(g["population"] for g in strata.values())
    reps = cfg["bootstrap_reps"]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    ids = {g: rng.integers(len(rs), size=(reps, len(rs))) for g, rs in samples.items()}
    report = []
    for ref in MODEL_NAMES:
        if ref == candidate:
            continue
        short_full = (
            100
            * sum(row["correct"] - short[ref][1][key]["correct"] for key, row in short[candidate][1].items())
            / total
        )
        for endpoint in ("short_effect", "long_effect", "effect_change"):
            points = 0.0
            draws = np.zeros(reps)
            for g, pairing in samples.items():
                values = np.array([r[f"{ref}_{endpoint}"] for r in pairing])
                population = strata[g]["population"]
                weight = population / total
                mean = 100 * values.mean()
                fpc = ((population - len(values)) / max(1, population - 1)) ** 0.5
                points += weight * mean
                draws += weight * (mean + fpc * (100 * values[ids[g]].mean(axis=1) - mean))
            low, high = np.percentile(draws, (2.5, 97.5))
            report.append(
                {
                    "reference": ref,
                    "endpoint": endpoint,
                    "population": total,
                    "sampled": len(rows),
                    "estimate_pp": points,
                    "ci95_low_pp": low,
                    "ci95_high_pp": high,
                    "full_population_short_effect_pp": short_full,
                    "long_effect_anchored_to_full_short_pp": short_full + points
                    if endpoint == "effect_change"
                    else "",
                }
            )
    return report


def report_long(cfg):
    frozen = verified_lock()
    short = read_gsm(CODING_ROOT, MODEL_NAMES)
    long = {
        **read_gsm(OLD_LONG, REUSED_LONG),
        **read_gsm(NEW_LONG, GENERATED_LONG),
    }
    strata = frozen["strata"]
    keys = {key for g in strata.values() for key in g["sample_ids"]}
    for name, (new, records) in long.items():
        old, _ = short[name]
        if (
            new["model_hash"] != frozen["model_manifest_sha256"][name]
            or new["batch"] != old["batch"]
            or new["tokenizer_hash"] != old["tokenizer_hash"]
            or scorer_hashes(new) != scorer_hashes(old)
            or new["config"] != read_json(OLD_LONG / "configs/generation.json")
            or not keys.issubset(records)
        ):
            raise ValueError(f"unpaired length protocol for {name}")
    per_item, pairing, details = [], [], []
    for name in REUSED_LONG:
        model_rows = [metrics(r, long[name][1][key]) for key, r in short[name][1].items()]
        details.append(
            {
                "model": name,
                "stratum": "full",
                "items": len(model_rows),
                **{metric: sum(r[metric] for r in model_rows) for metric in model_rows[0]},
            }
        )
    for g, stratum in strata.items():
        current = {m: [] for m in MODEL_NAMES}
        for key in stratum["sample_ids"]:
            seen = {}
            for name in MODEL_NAMES:
                a, b = (runs[name][1][key] for runs in (short, long))
                result = metrics(a, b)
                seen[name] = result
                current[name].append(result)
                per_item.append(
                    {
                        "id": key,
                        "model": name,
                        "stratum": g,
                        "stratum_population": stratum["population"],
                        "sampling_weight": stratum["population"] / len(stratum["sample_ids"]),
                        "short_finish": a["finish"],
                        "long_finish": b["finish"],
                        **result,
                    }
                )
            candidate = seen[cfg["candidate"]]
            compare = {"stratum": g}
            for ref, baseline in seen.items():
                delta = {
                    cap: candidate[f"{cap}_correct"] - baseline[f"{cap}_correct"] for cap in ("short", "long")
                }
                compare.update(
                    {
                        f"{ref}_short_effect": delta["short"],
                        f"{ref}_long_effect": delta["long"],
                        f"{ref}_effect_change": delta["long"] - delta["short"],
                    }
                )
            pairing.append(compare)
        for name, model_rows in current.items():
            details.append(
                {
                    "model": name,
                    "stratum": g,
                    "items": len(model_rows),
                    **{metric: sum(r[metric] for r in model_rows) for metric in model_rows[0]},
                }
            )
    write_table(REPORTS / "ifeval_length_per_item.csv", per_item)
    write_table(REPORTS / "ifeval_length_transitions.csv", details)
    extractors_report(short, long, strata)
    summary = paired_estimates(pairing, strata, short, cfg)
    write_table(REPORTS / "ifeval_length_paired.csv", summary)
    for row in summary:
        if row["reference"] == cfg["reference"]:
            print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "short", "report"))
    parser.add_argument("models", nargs="*")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    cfg = read_json(RULE)
    if args.action == "freeze":
        freeze(cfg)
    elif args.action == "run":
        run(cfg, args.models, args.device)
    else:
        verified_lock()
        report_short(cfg, read_gsm(CODING_ROOT, MODEL_NAMES))
        if args.action == "report":
            report_long(cfg)


if __name__ == "__main__":
    main()
