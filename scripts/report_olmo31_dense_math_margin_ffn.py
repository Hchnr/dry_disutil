"""Preserve native outputs and report paired differences in percentage points."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_dense_math_margin_ffn as experiment
from scripts.ifeval_run import sha, verify, write_json

LOCK = experiment.REPORT / "paired_analysis_protocol.json"
OUT = experiment.REPORT / "paired_scores.json"
METRICS = ("exact", "strict", "author_exact", "author_strict")


def freeze():
    experiment.freeze()
    if LOCK.exists():
        protocol = experiment.read(LOCK)
        for filename, digest in protocol["sources"].items():
            verify(Path(filename), digest)
        return protocol
    protocol = {
        "sources": {str(path): sha(path) for path in (
            Path(__file__), experiment.LOCK, experiment.scout.LOCK
        )},
        "primary_metric": "strict",
        "comparisons": [
            "paired differences against fixed fusion and matched sham",
            "paired differences against the strongest original teacher in each resample",
        ],
        "unit": "percentage points",
        "resamples": 10_000,
        "seed": 20261219,
    }
    write_json(LOCK, protocol)
    return protocol


def run(role, device):
    freeze()
    # Load the original checked author evaluator before the runner redirects its output folder.
    experiment.scout.author_functions()
    experiment.run(role, device)


def score():
    protocol = freeze()
    first = monotonic()
    p = experiment.suite(True)
    ids = [case["id"] for case in p["cases"]]
    rows = experiment.scout.baselines(experiment.scout.checked())
    hashes = {role: sha(experiment.scout.WORK / f"{role}.json") for role in rows}
    for role in ("code", "transport", "control"):
        path = experiment.WORK / f"{role}.json"
        payload = experiment.read(path)
        verify(experiment.LOCK, payload["protocol_sha256"])
        if payload["role"] != role or payload["model"] != p["models"][role]:
            raise ValueError(f"Invalid evaluation variant {role}")
        if len(payload["rows"]) != len(ids):
            raise ValueError(f"Incomplete or duplicate rows for {role}")
        rows[role] = {row["id"]: row for row in payload["rows"]}
        hashes[role] = sha(path)
    if any(set(variant) != set(ids) for variant in rows.values()):
        raise ValueError("Mismatched paired evaluation questions")

    roles = experiment.ROLES
    measures = np.array([[rows[role][key][metric] for key in ids]
                         for metric in METRICS for role in roles], dtype=float)
    percentages, samples = bootstrap({"rates": measures}, protocol["resamples"], protocol["seed"])
    draws = samples["rates"].reshape(len(METRICS), len(roles), -1)
    rates = percentages["rates"].reshape(len(METRICS), len(roles))
    scores = dict()
    for metric, means, simulations in zip(METRICS, rates, draws, strict=True):
        draw = dict(zip(roles, simulations, strict=True))
        mean = dict(zip(roles, means, strict=True))
        point = dict(
            fixed_masked=mean["fixed_masked"], control=mean["control"],
            strongest_teacher=max(mean["math31"], mean["code"]),
        )
        comparison = dict(
            fixed_masked=draw["fixed_masked"], control=draw["control"],
            strongest_teacher=np.maximum(draw["math31"], draw["code"]),
        )
        math_correct = np.array([rows["math31"][key][metric] for key in ids])
        code_correct = np.array([rows["code"][key][metric] for key in ids])
        scores[metric] = {
            "passes": {role: sum(rows[role][key][metric] for key in ids) for role in roles},
            "teacher_oracle": int(np.count_nonzero(math_correct | code_correct)),
            "transport_differences_pp": {
                label: {
                    "point": mean["transport"] - point[label],
                    "paired_ci95": np.quantile(draw["transport"] - other, [.025, .975]).tolist(),
                }
                for label, other in comparison.items()
            },
            "transport_gains_vs_anchor": [
                key for key in ids if rows["transport"][key][metric] and not rows["fixed_masked"][key][metric]
            ],
            "transport_losses_vs_anchor": [
                key for key in ids if rows["fixed_masked"][key][metric] and not rows["transport"][key][metric]
            ],
        }
    result = {
        "protocol_sha256": sha(LOCK), "raw_sha256": hashes, "n": len(ids), "metrics": scores,
        "seconds": monotonic() - first,
    }
    write_json(OUT, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("freeze")
    runner = commands.add_parser("run")
    runner.add_argument("role", choices=("code", "transport", "control"))
    runner.add_argument("device")
    commands.add_parser("score")
    cli = parser.parse_args()
    if cli.action == "freeze":
        freeze()
    elif cli.action == "run":
        run(cli.role, cli.device)
    else:
        score()
