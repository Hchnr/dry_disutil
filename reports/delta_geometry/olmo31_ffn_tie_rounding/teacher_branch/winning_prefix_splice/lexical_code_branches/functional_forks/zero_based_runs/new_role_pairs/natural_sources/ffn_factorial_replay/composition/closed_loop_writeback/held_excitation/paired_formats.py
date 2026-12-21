"""Pair the saved response norms by underlying prompt ID and prediction depth."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

REPORT = Path(__file__).resolve().parent
PAIRINGS = (("code_completion", "code_closed"), ("math_canonical", "math_reordered"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def relative_rms(rows):
    delta = sum(row["delta_output_norm"] ** 2 for row in rows)
    original = sum(row["original_output_norm"] ** 2 for row in rows)
    return 100 * (delta / original) ** 0.5


def summarize():
    source = REPORT / "result.json"
    result = json.loads(source.read_bytes())
    if result["lock_sha256"] != digest(REPORT / "protocol.json"):
        raise ValueError("Result does not match the frozen audit protocol")
    groups = defaultdict(lambda: defaultdict(list))
    for row in result["rows"]:
        if row["kind"] == "held":
            groups[row["group"]][row["id"]].append(row)
    pairs = {}
    for a, b in PAIRINGS:
        if groups[a].keys() != groups[b].keys():
            raise ValueError("Prompt groups do not share all underlying IDs")
        rows = []
        for ident, left in groups[a].items():
            right = groups[b][ident]
            n = min(len(left), len(right))
            if any(i != row["step"] for collection in (left, right) for i, row in enumerate(collection[:n])):
                raise ValueError("Prediction depths did not match")
            first, second = relative_rms(left[:n]), relative_rms(right[:n])
            rows.append({"id": ident, "n_paired_prefix_decisions": n,
                         "left_percent": first, "right_percent": second,
                         "ratio": first / second, "difference_percentage_points": first - second})
        pairs[f"{a}_vs_{b}"] = {
            "case_count": len(rows), "left_higher_count": sum(q["ratio"] > 1 for q in rows),
            "median_ratio": median(q["ratio"] for q in rows),
            "median_difference_percentage_points": median(q["difference_percentage_points"] for q in rows),
            "rows": rows,
        }
    out = {"result_sha256": digest(source), "protocol_sha256": result["lock_sha256"], "format_pairs": pairs}
    (REPORT / "paired_formats.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    summarize()
