"""Classify SVAMP correct numeric hits at the length cap without changing the evaluation."""

from collections import Counter
from statistics import median

from scripts import math_phase_svamp as audit
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events

OUT = REPORTS / "math_phase_svamp_trace.json"


def raw(model, lock, scored):
    path = audit.OUT / f"{model}.json"
    verify(path, scored["model_outputs"][model]["raw_output_sha256"])
    record = read_json(path)
    verify(audit.LOCK, record["lock_sha256"])
    rows = {r["id"]: r for r in record["rows"]}
    if len(rows) != len(lock["cohort"]) or len(rows) != len(record["rows"]):
        raise ValueError(f"Unexpected model coverage: {model}")
    return rows


def summarize(row, expected):
    truncated = row["finish"] == "length"
    evidence = events(row["text"], expected) if truncated and row["correct"] else []
    final = next((e for e in evidence if e["category"] == "explicit_final"), None)
    return {
        "finish": row["finish"],
        "generated_tokens": row["tokens"],
        "numeric_correct": row["correct"],
        "capped_correct_class": (
            None
            if not truncated or not row["correct"]
            else "visible_final"
            if final
            else "supported_midtrace"
            if evidence
            else "unsupported_by_rule"
        ),
        "first_supported_correct": evidence[0] if evidence else None,
        "explicit_final": final,
        "numeric_extractor": row["answer"],
    }


def main():
    lock = read_json(audit.LOCK)
    scored = read_json(audit.SCORES)
    verify(audit.LOCK, scored["lock_sha256"])
    models = {name: raw(name, lock, scored) for name in scored["model_outputs"]}
    pairs = {}
    for item in lock["cohort"]:
        row = item["row"]
        pairs[row["id"]] = {
            "gold": row["answer"],
            **{name: summarize(rows[row["id"]], row["answer"]) for name, rows in models.items()},
        }
    totals = {}
    for name, log in models.items():
        rows = [pair[name] for pair in pairs.values()]
        lengths = [r["generated_tokens"] for r in rows]
        count = Counter(r["capped_correct_class"] for r in rows if r["capped_correct_class"] is not None)
        totals[name] = {
            "capped_correct_by_class": dict(count),
            "token_median_all": median(lengths),
            "token_mean_all": sum(lengths) / len(lengths),
            "tokens_min": min(lengths),
            "tokens_max": max(lengths),
            "covered_all": len(log),
        }
    write_json(OUT, {"score_sha256": sha(audit.SCORES), "counts": totals, "paired_cases": pairs})
    print(totals, flush=True)


if __name__ == "__main__":
    main()
