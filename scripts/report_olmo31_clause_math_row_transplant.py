"""Summarize paired free-generation results for the one-row transplant."""

import argparse
from pathlib import Path

import numpy as np

from scripts import eval_olmo31_clause_math_row_transplant as study
from scripts.ifeval_run import sha, verify, write_json

METRICS = ("correct", "strict", "natural_eos", "opening_row_top1")


def receipt_data(path, lock, spec, cases, token):
    receipt = study.READ(path)
    verify(lock, receipt["protocol_sha256"])
    verify(receipt["raw"], receipt["raw_sha256"])
    if receipt["checkpoint"] != spec["shards"]:
        raise ValueError(f"Unexpected checkpoint in {path}")
    raw = study.READ(receipt["raw"])
    if len(raw) != len(cases) or {row["id"] for row in raw} != {row["id"] for row in cases}:
        raise ValueError(f"Wrong underlying case IDs in {path}")
    data = {}
    for row in raw:
        eos = row["finish"] == "eos"
        if row["strict"] != (bool(row["correct"]) and eos):
            raise ValueError(f"Unexpected strict correctness semantics in {path}")
        data[row["id"]] = {"correct": bool(row["correct"]), "strict": bool(row["strict"]),
                           "natural_eos": eos, "opening_row_top1": row["tokens"][:1] == [token]}
    return data


def contrasts(data, formats, n, seed, pairs):
    rng = np.random.default_rng(seed)
    ids = sorted(data[study.ROLES[0]][formats[0]])
    index = rng.integers(len(ids), size=(n, len(ids)))
    result = {}
    for metric in METRICS:
        values = {r: np.array([[forms[f][ident][metric] for f in formats] for ident in ids], dtype=float)
                  for r, forms in data.items()}
        for left, right in pairs:
            diff = values[left] - values[right]
            paired = {
                fmt: {"gains": int((diff[:, k] > 0).sum()), "losses": int((diff[:, k] < 0).sum())}
                for k, fmt in enumerate(formats)
            }
            mean = np.mean(diff, axis=1)
            info = {"paired_per_format": paired, "macro_delta_percentage_points": float(100 * mean.mean()),
                    "paired_question_ci95_pp": (100 * np.quantile(mean[index].mean(1), (.025, .975))).tolist()}
            result.setdefault(metric, {})[f"{left}_minus_{right}"] = info
    return result


def summarize(panel):
    _, protocol = study.freeze()
    built = study.READ(study.BUILD)
    verify(study.LOCK, built["protocol_sha256"])
    sources = study.READ(study.boundary.LOCK)["models"]
    rows = study.READ(study.PANELS[panel][0])
    pairs = [(study.ROLES[0], study.ROLES[1])]
    specs = built["artifacts"]
    if panel == "author":
        specs = specs | sources
        pairs.extend((
            ("math_forward", "math31"), ("math_reverse", "math31"),
            ("fusion_unrestricted", "fusion_parent"), ("math_forward", "fusion_unrestricted"),
        ))
    records, summaries, refs = {}, {}, {}
    for k, (cohort, cohort_rows) in enumerate(rows.items()):
        data = {}
        for role, spec in specs.items():
            data[role] = {}
            if role in study.ROLES:
                home, lock = study.REPORT / panel, study.LOCK
            else:
                home, lock = study.boundary.REPORT, study.boundary.LOCK
            for fmt in study.FORMATS:
                path = home / f"{role}_{cohort}_{fmt}.json"
                data[role][fmt] = receipt_data(path, lock, spec, cohort_rows[fmt], protocol["row_id"])
                refs[str(path)] = sha(path)
        records[cohort] = data
        summaries[cohort] = {
            "by_format": {r: {f: {m: sum(i[m] for i in rows.values()) for m in METRICS}
                              for f, rows in roles.items()} for r, roles in data.items()},
            "macro_paired": contrasts(data, study.FORMATS, protocol["draws"], protocol["seed"] + k, pairs),
        }
    write_json(study.REPORT / f"{panel}_comparison.json", {
        "protocol_sha256": sha(study.LOCK), "construction_sha256": sha(study.BUILD),
        "scorer_sha256": sha(Path(__file__)), "receipt_sha256": refs, "counts": protocol["counts"][panel],
        "summaries": summaries, "paired_outcomes": records,
    })
    for cohort, values in summaries.items():
        print(cohort, values["by_format"], values["macro_paired"]["correct"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=tuple(study.PANELS))
    summarize(cli.parse_args().panel)
