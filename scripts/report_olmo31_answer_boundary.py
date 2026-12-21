"""Verify outcome coverage and quantify the opportunity in explicit answer boundaries."""

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_answer_boundary as trial
from scripts import fit_olmo31_answer_boundary as fit
from scripts.ifeval_run import sha, verify, write_json

RULES = trial.REPORT / "analysis_protocol.json"
OUT = trial.REPORT / "scores.json"
METRICS = ("correct", "strict", "explicit", "explicit_eos", "completion_area")


def freeze():
    p, _ = fit.freeze()
    if RULES.exists():
        locked = trial.read(RULES)
        for path, digest in locked["sources"].items():
            verify(Path(path), digest)
        return p, locked
    rules = {
        "sources": {str(path): sha(path) for path in (Path(__file__), trial.LOCK, fit.PLAN)},
        "resamples": 10_000, "seed": 20261219,
        "primary": "strict original numeric correctness and actual EOS",
        "oracle": "For the same anchor rollout, allow EOS exactly at the first detectable aligned explicit final "
                  "answer boundary with correct reference number. This is an oracle over fixed trajectories, "
                  "target syntax and caps. It does not approximate open-ended continued generation.",
    }
    write_json(RULES, rules)
    return p, rules


def compare(p, rules, roles):
    rows = {role: {r["id"]: r for r in trial.records(p, role, "independent")} for role in roles}
    cases = p["splits"]["independent"]
    metrics = {}
    for metric in METRICS:
        values = []
        for role in roles:
            scores = []
            for case in cases:
                row = rows[role][case["id"]]
                if metric == "explicit_eos":
                    scores.append(row["explicit"] and row["finish"] == "eos")
                elif metric == "completion_area":
                    k = max(1, len(row["tokens"]))
                    scores.append(row["strict"] * (case["cap"] + 1 - k) / case["cap"])
                else:
                    scores.append(row[metric])
            values.append(scores)
        rates, simulations = bootstrap({metric: np.asarray(values, dtype=float)}, rules["resamples"], rules["seed"])
        point = dict(zip(roles, rates[metric], strict=True))
        draws = dict(zip(roles, simulations[metric], strict=True))
        strongest = max(point["code"], point["math"])
        strongest_draws = np.maximum(draws["code"], draws["math"])
        measures = {role: {"percent": point[role], "sum": float(sum(value))}
                    for role, value in zip(roles, values, strict=True)}
        deltas = {}
        for role in roles:
            if role in ("code", "math"):
                continue
            targets = {"strongest_teacher": (strongest, strongest_draws)}
            if role != "fusion":
                targets["fusion"] = (point["fusion"], draws["fusion"])
            deltas[role] = {
                name: {"pp": point[role] - mean, "paired95": np.quantile(draws[role] - draw, [.025, .975]).tolist()}
                for name, (mean, draw) in targets.items()
            }
        metrics[metric] = {"measures": measures, "paired_differences": deltas}
    return metrics


def oracle(p):
    tok = Tokenizer.from_file(p["tokenizers"]["fusion"])
    outcomes = {}
    for split in trial.SPLITS:
        rows = {row["id"]: row for row in trial.records(p, "fusion", split)}
        hits, rescued = [], []
        for case in p["splits"][split]:
            row = rows[case["id"]]
            candidates = fit.targets(tok, case, row["tokens"], row["finish"])
            terminal = next((k for k, good in candidates.items() if good), None)
            if terminal is None:
                continue
            seat = {"id": case["id"], "boundary": terminal, "native_length": len(row["tokens"]),
                    "native_finish": row["finish"], "strict_correct": row["strict"],
                    "original_correct": row["correct"]}
            hits.append(seat)
            if not row["strict"]:
                rescued.append(seat)
        outcomes[split] = {
            "n": len(rows), "strict_original": sum(r["strict"] for r in rows.values()),
            "content_original": sum(r["correct"] for r in rows.values()), "matching_boundaries": len(hits),
            "boundary_before_native_end": sum(r["boundary"] < r["native_length"] for r in hits),
            "saving_at_least_16_tokens": sum(r["boundary"] + 16 <= r["native_length"] for r in hits),
            "strict_possible_added_by_oracle": rescued, "all_boundary_cases": hits,
        }
    return outcomes


def score():
    p, rules = freeze()
    shadow = trial.REPORT / "shadow.json"
    verify(trial.LOCK, trial.read(shadow)["protocol_sha256"])
    admitted = trial.read(shadow)["passed"]
    roles = trial.BASELINES + (trial.VARIANTS if admitted else ())
    result = {
        "analysis_protocol_sha256": sha(RULES),
        "shadow_sha256": sha(shadow), "admitted": admitted,
        "raw_sha256": {role: sha(trial.run_path(role, "independent")) for role in roles},
        "independent_n": len(p["splits"]["independent"]), "metrics": compare(p, rules, roles),
        "same_trajectory_oracle": oracle(p),
    }
    write_json(OUT, result)
    print({key: value["measures"] for key, value in result["metrics"].items()}, flush=True)
    print({split: (item["matching_boundaries"], len(item["strict_possible_added_by_oracle"]))
           for split, item in result["same_trajectory_oracle"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    args = parser.parse_args()
    (freeze if args.action == "freeze" else score)()
