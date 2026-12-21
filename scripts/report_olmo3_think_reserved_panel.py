"""Report sealed held-out results for the one preregistered teacher-fusion candidate."""

import argparse
from pathlib import Path

import numpy as np

from scripts import eval_olmo3_think_reserved_candidate as admission
from scripts import eval_olmo3_think_reserved_panel as panel
from scripts.ifeval_run import sha, verify, write_json

PLAN = panel.REPORT / "analysis_protocol.json"
CANDIDATE = admission.ROLE
TEACHERS = ("think", "math31", "code31")
BASELINES = (*TEACHERS, "anchor")
ROLES = (*BASELINES, CANDIDATE)
DRAWS = 20000
SEED = 2026122032


def freeze():
    if PLAN.exists():
        plan = panel.prior.read(PLAN)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    paths = (Path(__file__), panel.LOCK, admission.REGISTRATION)
    plan = {"pins": {str(f): sha(f) for f in paths}, "model_roles": list(ROLES), "seed": SEED, "draws": DRAWS,
            "primary": "Strict correct plus natural EOS, equal weighting of held mathematics and closed code. Resample item IDs with replacement within each domain using the same draws across all roles, then reselect the strongest complete teacher separately in each draw. Also compare fixed anchor and strongest including anchor.",
            "secondary": "Per-domain strict, raw correct, natural finishes and code at 768 under the same original trajectories. Paired intervals are empirical percentile 95% intervals. A comparison is favorable only when its lower interval bound is positive.",
            "embargo": "Open outputs only once all eight baseline and both candidate completion receipts exist and their SHA attestations agree with the one previously authorized candidate registration. Scores are for reporting only."}
    write_json(PLAN, plan)
    return plan


def all_receipts(p):
    completion = panel.prior.read(panel.REPORT / "candidate_completion.json")
    verify(admission.REGISTRATION, completion["registration_sha256"])
    verify(panel.LOCK, completion["holdout_protocol_sha256"])
    labels = [(r, d) for r in ROLES for d in p["sizes"]]
    receipts = {}
    for role, domain in labels:
        law = panel.REPORT / f"{role}_{domain}_completion.json"
        if role == CANDIDATE:
            verify(law, completion["completed_and_sealed"][domain]["sha256"])
        record = panel.prior.read(law)
        verify(panel.LOCK, record["protocol_sha256"])
        expected_path = panel.WORK / f"{role}_{domain}_sealed.json"
        if (record["n"] != p["sizes"][domain] or record["role"] != role or record["domain"] != domain or
                Path(record["sealed_path"]) != expected_path):
            raise ValueError(f"Completion receipt registration does not match: {role}/{domain}")
        receipts[f"{role}/{domain}"] = record | {"public_path": str(law), "public_sha256": sha(law)}
    for item in receipts.values():
        verify(Path(item["sealed_path"]), item["sealed_output_sha256"])
    return receipts


def count(rows, domain):
    result = {"n": len(rows), "strict": sum(q["strict"] for q in rows), "raw_correct": sum(q["correct"] for q in rows),
              "natural_eos": sum(q["finish"] == "eos" for q in rows),
              "length": sum(q["finish"] == "length" for q in rows),
              "median_new_tokens": float(np.median([len(q["tokens"]) for q in rows]))}
    if domain == "code":
        result |= {"clip_768_raw": sum(q["clip_768_correct"] for q in rows),
                   "clip_768_strict": sum(q["clip_768_strict"] for q in rows)}
    return result


def compare(points, draws, comparisons):
    values = {}
    for name, options in comparisons.items():
        point = max(points[r] for r in options)
        chosen = [r for r in options if points[r] == point]
        baseline = np.maximum.reduce([draws[r] for r in options])
        delta = draws[CANDIDATE] - baseline
        low, high = np.quantile(delta * 100.0, [0.025, 0.975])
        values[name] = {"highest_observed_baseline_roles": chosen,
                        "observed_baseline_pct": 100.0 * point,
                        "delta_pp": 100.0 * (points[CANDIDATE] - point),
                        "paired_95_ci_pp": [float(low), float(high)], "lower_above_zero": bool(low > 0)}
    return values


def paired_results():
    lock = freeze()
    p = panel.locked()
    signatures = all_receipts(p)
    # This point is only reached once every receipt has validated. No pre-entry outcome opens are possible.
    case_order = {d: [q["id"] for q in cases] for d, cases in panel.prior.read(panel.PRIVATE).items()}
    random = np.random.default_rng(lock["seed"])
    result, all_points, all_draws = {}, {}, {}
    comparisons = {"anchor": ("anchor",), "strongest_teacher": TEACHERS, "strongest_all_baselines": BASELINES}
    for domain, ids in case_order.items():
        rows = {}
        for r in ROLES:
            record = panel.prior.read(Path(signatures[f"{r}/{domain}"]["sealed_path"]))
            verify(panel.LOCK, record["protocol_sha256"])
            by_id = {v["id"]: v for v in record["rows"]}
            if len(by_id) != len(ids) or len(record["rows"]) != len(ids) or set(by_id) != set(ids):
                raise ValueError(f"Nonunique or missing sealed item in {r}/{domain}")
            rows[r] = [by_id[i] for i in ids]
        n = len(ids)
        indices = random.integers(0, n, (lock["draws"], n))
        good = {r: np.array([v["strict"] for v in rows[r]], dtype=bool) for r in ROLES}
        points = {r: float(v.mean()) for r, v in good.items()}
        draws = {r: v[indices].mean(axis=1) for r, v in good.items()}
        true_, before = good[CANDIDATE], good["anchor"]
        overlaps = {r: {"candidate_only": int((true_ & ~v).sum()), "baseline_only": int((v & ~true_).sum()),
                        "both": int((true_ & v).sum())} for r, v in good.items() if r in BASELINES}
        known = np.logical_or.reduce([good[r] for r in BASELINES])
        result[domain] = {"per_role": {r: count(v, domain) for r, v in rows.items()}, "strict_pairs": overlaps,
                          "candidate_only_vs_all_baselines": int((true_ & ~known).sum()),
                          "strict_baseline_union": int(known.sum()), "strict_inclusive_union": int((known | true_).sum()),
                          "observed_anchor_and_candidate_intersection": int((true_ & before).sum()),
                          "strict_comparisons": compare(points, draws, comparisons)}
        all_points[domain], all_draws[domain] = points, draws
    averages = {r: float(np.mean([v[r] for v in all_points.values()])) for r in ROLES}
    resamples = {r: np.mean([v[r] for v in all_draws.values()], axis=0) for r in ROLES}
    output = {"analysis_protocol_sha256": sha(PLAN), "holdout_protocol_sha256": sha(panel.LOCK),
              "registered_candidate_sha256": sha(admission.REGISTRATION), "signed_raw_receipts": signatures,
              "domains": result, "equal_weighted_strict": {"per_role_pct": {r: 100.0 * x for r, x in averages.items()},
                  "comparisons": compare(averages, resamples, comparisons)},
              "scope": "One admitted artifact, frozen held prompts, paired reporting only. No weights or model selection were updated after any held-out outcome was opened."}
    out = panel.REPORT / "paired_results.json"
    write_json(out, output)
    print(out, sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report"))
    opts = parser.parse_args()
    freeze()
    print("frozen held-out paired analysis", sha(PLAN), flush=True)
    if opts.action == "report":
        paired_results()
