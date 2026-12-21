"""Export lightweight, paired summaries of the width-allocation diagnostics."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from drydistill.eval_data import COMMON
from drydistill.eval_report import paired_accuracy, paired_ppl, read_run

OUT = Path("reports/width_search")


def read(name):
    return json.loads(Path(name).read_text())


def write(file, rows):
    with (OUT / file).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostics():
    records = []
    for group, path, n in (
        ("prefix_constraint", "results/prefix/development.json", 511),
        ("width_and_prefix", "results/width_search/development.json", 511),
        ("wider_grid_and_synthesis", "results/width_search/exploration.json", 511),
        ("aligned_transfer_corrected", "results/channel_transfer_corrected/development.json", 511),
        ("reconstruction_exploration", "results/width_repair/development.json", 511),
        ("layertrim_development", "results/block_influence/development.json", 511),
        ("scoring_ablation", "results/width_search_corrected/ablation.json", 511),
    ):
        if not Path(path).is_file():
            continue
        report = read(path)
        reference = np.array(report["sum_nll_per_document"]["teacher"]) / n
        ids = np.random.default_rng(20261218).integers(len(reference), size=(10_000, len(reference)))
        stats = report["models"]
        for name, row in stats.items():
            totals = np.array(report["sum_nll_per_document"][name]) / n
            diff = totals - reference
            interval = np.quantile(np.exp(diff[ids].mean(axis=1)), [0.025, 0.975])
            status = (
                "original_export"
                if group in ("width_and_prefix", "wider_grid_and_synthesis", "reconstruction_exploration")
                else "verified_input"
            )
            records.append(
                {
                    "experiment": group,
                    "status": status,
                    "model": name,
                    "parameters": row["parameters"],
                    "windows": len(reference),
                    "ppl": row["ppl"],
                    "ppl_ratio_vs_teacher": np.exp(diff.mean()),
                    "ppl_ratio_low": interval[0],
                    "ppl_ratio_high": interval[1],
                    "seen_prefix_logit_rel_l2": row["cache"]["seen"]["logit_relative_l2"],
                    "unseen_prefix_logit_rel_l2": row["cache"]["unseen"]["logit_relative_l2"],
                    "source_sha256": row["source_sha256"],
                }
            )
    write("development.csv", records)


def layouts():
    curves = []
    for path in sorted(Path("results/width_search_corrected").glob("*.json")):
        r = read(path)
        if "curve" not in r:
            continue
        width_options = r["grid"]
        for i, layer in enumerate(r["curve"]):
            for w in width_options:
                curves.append(
                    {
                        "run": path.stem,
                        "layer": i + 1,
                        "width": w,
                        "mean_mse": np.mean(layer[str(w)]["local_rel_mse"]),
                        "mean_kl": np.mean(layer[str(w)]["kl"]),
                        **{
                            f"chosen_{variant}": student["widths"][i] == w
                            for variant, student in r["students"].items()
                            if variant in ("uniform", "local_rel_mse", "kl")
                        },
                    }
                )
    write("layer_curves.csv", curves)

    associations = []
    for run in sorted({row["run"] for row in curves}):
        scores = [r for r in curves if r["run"] == run and r["chosen_uniform"]]
        associations.append(
            {
                "run": run,
                "layers": len(scores),
                "width": scores[0]["width"],
                "local_mse_vs_output_kl_spearman": spearmanr(
                    [r["mean_mse"] for r in scores], [r["mean_kl"] for r in scores]
                ).statistic,
            }
        )
    write("cross_layer_rank.csv", associations)


def causal():
    r = read("results/prefix/oracle.json")
    rows = [
        {
            "intervention": name,
            "ppl": info["ppl"],
            "common_positions_ppl": info["ppl_on_common_positions"],
            "paired_nll_delta_vs_student": info["mean_delta_nll_vs_student"],
            "paired_nll_delta_low": info["delta_nll_ci95"][0],
            "paired_nll_delta_high": info["delta_nll_ci95"][1],
        }
        for name, info in r["oracle"].items()
    ]
    write("prefix_intervention.csv", rows)


def historical():
    root = Path("results/width_search/legacy_protocol")
    tasks = (*COMMON, "wiki_test")
    names = ("teacher", "kl10", "layertrim10", "joint5", "repair5")
    if not all((root / t / n / "collected.json").is_file() for t in tasks for n in names):
        return
    data = {}
    for t in tasks:
        data[t] = {}
        for name in names:
            _, rows = read_run(root / t / name)
            data[t][name] = rows[t]
            if [r["id"] for r in rows[t]] != [r["id"] for r in data[t]["teacher"]]:
                raise ValueError(f"Unpaired data for {t}/{name}")

    def accuracy(task, name):
        return [r["correct"] for r in data[task][name]]

    def ppl(name):
        docs = data["wiki_test"][name]
        return np.exp(sum(r["nll"] for r in docs) / sum(r["tokens"] for r in docs))

    rows = []
    for name in names:
        row = {"name": name, **{task: 100 * np.mean(accuracy(task, name)) for task in COMMON}}
        row["macro"] = np.mean([row[t] for t in COMMON])
        row["ppl"] = ppl(name)
        for alias in ("teacher", "layertrim10"):
            rng = np.random.default_rng(20261218)
            probs = [
                paired_accuracy(accuracy(task, name), accuracy(task, alias), 10_000, rng) for task in COMMON
            ]
            row[f"macro_pp_vs_{alias}"] = row["macro"] - 100 * np.mean(
                [np.mean(accuracy(task, alias)) for task in COMMON]
            )
            row[f"macro_pp_vs_{alias}_low"], row[f"macro_pp_vs_{alias}_high"] = np.quantile(
                np.mean(probs, axis=0), [0.025, 0.975]
            )
            ratio = paired_ppl(data["wiki_test"][name], data["wiki_test"][alias], 10_000, rng)
            row[f"ppl_vs_{alias}"] = ppl(name) / ppl(alias)
            row[f"ppl_vs_{alias}_low"], row[f"ppl_vs_{alias}_high"] = np.quantile(ratio, [0.025, 0.975])
        rows.append(row)
    write("legacy_protocol.csv", rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    diagnostics()
    layouts()
    causal()
    historical()
