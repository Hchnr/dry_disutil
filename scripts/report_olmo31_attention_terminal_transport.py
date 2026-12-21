"""Inspect unchanged paired native outputs after the locked V/O evaluation."""

from collections import Counter

import numpy as np

from scripts import eval_olmo31_attention_terminal_transport as score
from scripts.ifeval_run import sha, verify, write_json

design, REF = score.design, score.REF
READ = design.READ


def compare(anchor, variant, domain):
    def status(row):
        return row["correct"] and (domain == "code" or row["finish"] == "eos")

    pairs = Counter()
    first = []
    changed = {"gained": [], "lost": []}
    for key, old in anchor.items():
        new = variant[key]
        prior = status(old)
        later = status(new)
        pairs["initial_pass" if prior else "initial_fail"] += 1
        if old["tokens"] == new["tokens"] and old["finish"] == new["finish"]:
            pairs["identical_sequence_and_finish"] += 1
        else:
            j = next((i for i, (x, y) in enumerate(zip(old["tokens"], new["tokens"])) if x != y),
                     min(len(old["tokens"]), len(new["tokens"])))
            first.append(j)
        if prior != later:
            changed["gained" if later else "lost"].append({"id": key, "anchor_finish": old["finish"],
                "variant_finish": new["finish"], "anchor_numeric_or_executed": old["correct"],
                "variant_numeric_or_executed": new["correct"], "anchor_tokens": len(old["tokens"]),
                "variant_tokens": len(new["tokens"])})
    return {"counts": dict(pairs), "median_first_divergence_excluding_identical": float(np.median(first)) if first else None,
            "changed_correctness": changed}


def summarize():
    plan, lock = design.freeze()
    score.freeze_evaluation()
    primary = READ(design.REPORT / "prefix_results.json")
    verify(score.EVAL_LOCK, primary["evaluation_protocol_sha256"])
    transfer = REF.REPORT / "tf_opd_comparison/results.json"
    tf_opd = READ(transfer)["tf_opd_raw_sha256"]
    rng = np.random.default_rng(lock["bootstrap"]["seed"])
    projection, differences, means = {}, [], []
    for domain in plan["dataset"]:
        ids = lock["primary_ids"][domain]
        anchor = REF.evidence(plan, design.FIXED, domain)
        prior = REF.WORK / f"tf_opd_comparison/tf_opd_local_{domain}.json"
        verify(prior, tf_opd[domain])
        tf_rows = design.case_map(READ(prior)["rows"])
        raw = {role: design.WORK / f"prefix_{role}_{domain}.json" for role in design.ROLES}
        for role, path in raw.items():
            verify(path, primary["new_raw_sha256"][role][domain])
        new, control = (design.case_map(READ(raw[role])["rows"]) for role in design.ROLES)
        reference = {key: anchor[key] for key in ids}
        projection[domain] = {role: compare(reference, rows, domain)
                              for role, rows in ((design.ROLES[0],new), (design.ROLES[1],control), ("tf_opd",tf_rows))}
        pair = [[int(row[i]["correct"] and (domain == "code" or row[i]["finish"] == "eos"))
                 for i in ids] for row in (new, tf_rows)]
        delta = np.subtract(*pair)
        draws = rng.integers(len(ids), size=(lock["bootstrap"]["rounds"], len(ids)))
        differences.append(100 * delta[draws].mean(axis=1))
        means.append(100 * delta.mean())
        projection[domain]["directed_and_tf_opd_passes"] = list(map(sum, pair))
    tf_pair = {"difference_pp": float(np.mean(means)),
               "ci95_pp": np.quantile(np.mean(differences, axis=0), (.025, .975)).tolist()}
    write_json(design.REPORT / "prefix_trace_attribution.json", {"posthoc": True,
               "primary_result_sha256": sha(design.REPORT / "prefix_results.json"),
               "tf_opd_reference_sha256": sha(transfer), "cases": projection,
               "directed_vs_tf_opd": tf_pair})


if __name__ == "__main__":
    summarize()
