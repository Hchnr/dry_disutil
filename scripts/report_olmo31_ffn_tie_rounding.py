"""Summarize the fixed-dimensional, dose-matched FFN midpoint audit."""

import argparse
from math import sqrt
from pathlib import Path

import numpy as np

from scripts import olmo31_ffn_tie_rounding as experiment
from scripts import olmo31_teacher_ffn_tie_rounding as teacher
from scripts.ifeval_run import sha, verify, write_json

METRICS = ("linear_sse_unit_input", "linear_sse_first", "linear_sse_rest", "native_linear_sse",
           "teacher_branch_sse", "teacher_postnorm_sse")
ROLES = ("half", *experiment.CANDIDATES)


def read_outcome(variant, name):
    path = variant.REPORT / f"{name}.json"
    data = experiment.READ(path)
    verify(variant.LOCK, data["protocol_sha256"])
    return path, data


def paired(a, b, draws, relative):
    if relative:
        point = 100 * (a.sum() / b.sum() - 1)
        boot = 100 * (a[draws].sum(1) / b[draws].sum(1) - 1)
    else:
        difference = a - b
        point, boot = difference.mean(), difference[draws].mean(1)
    return {"point": float(point), "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "decreased_documents": int((a < b).sum()), "documents": len(a)}


def derive_geometry(layers):
    g = [layer["geometry"] for layer in layers]

    def total(key):
        return sum(row[key] for row in g)

    def tail(key):
        return sum(row["abs_top_decile"][key] for row in g)

    move = sum(row["physical_shift_squared"]["coordinated"] for row in g)
    fit_key = "normalized_fit_sse_halves" if "normalized_fit_sse_halves" in layers[0] else "native_teacher_postnorm_fit_sse"
    return {"coordinates": total("coordinates"), "equal": total("teacher_equal"), "ties": total("exact_ties"),
            "tie_share_rounding_energy": total("tie_error_squared") / total("weight_error_squared"),
            "large_coordinate_share": tail("coordinates") / total("coordinates"),
            "large_tie_share": tail("ties") / total("exact_ties"),
            "large_rounding_energy_share": tail("weight_error_squared") / total("weight_error_squared"),
            "large_teacher_gap_energy_share": tail("teacher_difference_squared") / total("teacher_difference_squared"),
            "rounding_sse_over_pair_gap_sse": total("weight_error_squared") / total("teacher_difference_squared"),
            "changed": sum(row["changed"]["coordinated"] for row in g), "overlap": total("shared_flips"),
            "physical_shift_relative_frobenius": sqrt(move / total("parent_norm_squared")),
            "fit_loss": {r: np.sum([row[fit_key][r] for row in layers], axis=0).tolist()
                         for r in ROLES}}


def native_estimates(all_domains, rng, draws):
    result = {}
    for domain, layers in all_domains.items():
        n = len(next(iter(layers.values()))["half"][METRICS[0]])
        ix = rng.integers(0, n, size=(draws, n))
        result[domain] = {}
        for group, members in ({"all": list(layers)} | {k: [k] for k in layers}).items():
            sets = [layers[k] for k in members]
            stats = {metric: {r: np.sum([layer[r][metric] for layer in sets], axis=0) for r in ROLES}
                     for metric in METRICS}
            estimates = {}
            for metric, y in stats.items():
                estimates[metric] = {f"{r}_minus_{ref}_relative_pct": paired(y[r], y[ref], ix, True)
                                     for r, ref in (("coordinated", "half"), ("matched_shuffle", "half"),
                                                    ("coordinated", "matched_shuffle"))}
            reference = stats[METRICS[0]]["half"].sum()
            estimates["component_to_full_unit_scale_ratios"] = {
                label: float(np.sum([layer[label] for layer in sets]) / reference)
                for label in ("tie_only_exact", "non_tie_only_exact")}
            result[domain][group] = estimates
    return result


def posterior_estimates(domains, rng, draws):
    result = {}
    for domain, rows in domains.items():
        ix = rng.integers(0, len(rows), size=(draws, len(rows)))
        result[domain] = {}
        for metric in ("teacher_mixture_kl", "nll"):
            y = {r: np.array([row["roles"][r][metric] for row in rows]) for r in ROLES}
            result[domain][metric] = {
                "means": {r: float(x.mean()) for r, x in y.items()},
                **{f"{r}_minus_{ref}": paired(y[r], y[ref], ix, False) for r, ref in
                   (("coordinated", "half"), ("matched_shuffle", "half"), ("coordinated", "matched_shuffle"))}}
        result[domain]["argmax_changes"] = {
            r: sum(row["roles"][r]["argmax_changed_vs_half"] for row in rows) for r in ROLES}
    return result


def prompt_estimates(plan):
    folder = experiment.REPORT / "prompt_template"
    raw, lock = folder / "results.json", folder / "protocol.json"
    proof = experiment.READ(raw)
    verify(lock, proof["protocol_sha256"])
    rng = np.random.default_rng(plan["seed"])
    result = {}
    for name, docs in proof["outcomes"].items():
        out = result[name] = {}
        ix = rng.integers(0, len(docs), size=(plan["draws"], len(docs)))
        for part in ("template", "question", "boundary"):
            count = np.array([row["half"][part]["positions"] for row in docs.values()])
            if not count.sum():
                continue
            estimates = out[part] = {"positions": int(count.sum())}
            for metric in ("kl_sum", "nll_sum"):
                y = {role: np.array([row[role][part][metric] for row in docs.values()]) for role in ROLES}
                effects = {}
                for role in experiment.CANDIDATES:
                    delta = y[role] - y["half"]
                    effects[role] = {"point": float(delta.sum() / count.sum()),
                                     "ci95": np.quantile(delta[ix].sum(1) / count[ix].sum(1), [.025, .975]).tolist()}
                estimates[metric] = {"means": {r: float(x.sum() / count.sum()) for r, x in y.items()},
                                     "minus_half": effects}
    write_json(folder / "summary.json", {"protocol_sha256": sha(lock), "raw_sha256": sha(raw),
                                        "script_sha256": sha(Path(__file__)), "by_format": result,
                                        "paired_bootstrap_seed": plan["seed"], "draws": plan["draws"]})


def run(variant, partial):
    plan = variant.freeze()
    paths = [variant.LOCK, Path(__file__)]
    data = {}
    rng = np.random.default_rng(plan["seed"])
    for part, label in (("construction", "geometry"), ("native_response", "native"),
                        ("posterior", "posterior"), ("generation", "generation")):
        if partial and not (variant.REPORT / f"{part}.json").exists():
            continue
        path, table = read_outcome(variant, part)
        paths.append(path)
        if label == "geometry":
            data[label] = derive_geometry(table["layers"])
        elif label == "native":
            data[label] = native_estimates(table["by_domain"], rng, plan["draws"])
        elif label == "posterior":
            data[label] = posterior_estimates(table["by_domain"], rng, plan["draws"])
        else:
            data[label] = table
    name = "partial_summary" if partial else "summary"
    write_json(variant.REPORT / f"{name}.json", {"pins": {str(path): sha(path) for path in paths}, **data})
    if variant is experiment and (experiment.REPORT / "prompt_template" / "results.json").exists():
        prompt_estimates(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--teacher-branch", action="store_true")
    args = parser.parse_args()
    run(teacher if args.teacher_branch else experiment, args.partial)
