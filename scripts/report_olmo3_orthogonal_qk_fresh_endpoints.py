"""Compare the frozen students to both checkpoints used as merge endpoints."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo3_orthogonal_qk_fresh_teachers as teachers
from scripts import olmo3_rope_rms_preserving_fusion as plane
from scripts import report_olmo3_orthogonal_qk_fresh as report
from scripts.ifeval_run import sha, verify, write_json


def summarize():
    p = report.freeze()
    full = teachers.freeze()
    endpoint_roles = ("think", "anchor")
    aliases = p["aliases"] | {"anchor": "explicit_anchor"}
    lock = Path(__file__)
    rng = np.random.default_rng(p["bootstrap_seed"])
    scores, draws, counts, references = {}, {}, {}, {}
    for d in report.DOMAINS:
        receipt_path = plane.REPORT / f"fresh_teacher_think_{d}_completion.json"
        receipt = report.fresh.read(receipt_path)
        verify(teachers.LOCK, receipt["protocol_sha256"])
        path = Path(receipt["sealed_path"])
        verify(path, receipt["sealed_output_sha256"])
        refs = {"think": sha(receipt_path)}
        data = {"think": {r["id"]: r for r in report.fresh.read(path)["rows"]}}
        for role in aliases:
            data[role], refs[role] = report.sealed(p | {"aliases": aliases}, role, d)
        ids = [row["id"] for row in report.fresh.read(report.fresh.CASES)[d]]
        if len(ids) != p["domain_sizes"][d] or any(set(r) != set(ids) for r in data.values()):
            raise ValueError("Native endpoints differ in their input coverage")
        idx = rng.integers(len(ids), size=(p["bootstrap_draws"], len(ids)))
        counts[d], references[d] = {}, refs
        for role, outcomes in data.items():
            rows = [outcomes[i] for i in ids]
            strict = np.array([r["strict"] for r in rows], dtype=float)
            counts[d][role] = {"strict": int(strict.sum()), "n": len(ids),
                               "raw": sum(r["correct"] for r in rows), "eos": sum(r["finish"] == "eos" for r in rows)}
            scores[role] = scores.get(role, 0) + strict.mean() / 2
            draws[role] = draws.get(role, 0) + strict[idx].mean(1) / 2
    best = np.maximum.reduce([draws[r] for r in endpoint_roles])
    base = max(scores[r] for r in endpoint_roles)
    comparisons = {r: {"macro_pp": float((scores[r] - base) * 100), "ci95_pp": report.interval(draws[r] - best)}
                   for r in p["aliases"]}
    result = {"panel_protocol_sha256": sha(report.fresh.LOCK), "primary_analysis_sha256": sha(report.LOCK),
              "complete_teacher_protocol_sha256": sha(teachers.LOCK), "resampling_script_sha256": sha(lock),
              "expected_parameters": full["params"], "receipt_hashes": references, "per_domain": counts,
              "strict_macro_pct": {r: float(v * 100) for r, v in scores.items()},
              "point_best_endpoint": max(endpoint_roles, key=scores.get),
              "vs_best_actual_merge_endpoint": comparisons}
    write_json(plane.REPORT / "fresh_actual_endpoints_results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    summarize()
