"""Aggregate the frozen same-input OLMo native attention replays."""

from pathlib import Path

import numpy as np

from scripts import audit_olmo31_rope_attention_replay as replay
from scripts.ifeval_run import sha, verify, write_json

REPORT = replay.REPORT
COHORTS = {
    "gsm8k": ("gsm8k",),
    "humaneval": ("humaneval",),
    "all_short": ("gsm8k", "humaneval"),
    "pg19": ("pg19",),
}


def finite(array):
    return [float(x) if np.isfinite(x) else None for x in array]


def pooled(rows):
    n = sum(row["head_queries"] for row in rows)
    count, delta_sq, base_sq, base_prob, weighted_sq, tv, signed = np.array(
        [row["bins"] for row in rows]
    ).sum(0).T
    with np.errstate(divide="ignore", invalid="ignore"):
        metrics = {
            "pair_count": [int(i) for i in count],
            "logit_difference_rms": finite(np.sqrt(delta_sq / count)),
            "base_score_rms": finite(np.sqrt(base_sq / count)),
            "base_probability_pct": finite(100 * base_prob / n),
            "probability_weighted_logit_difference_rms": finite(np.sqrt(weighted_sq / base_prob)),
            "variation_contribution_pp": finite(100 * tv / n),
            "signed_probability_change_pp": finite(100 * signed / n),
            "total_variation_pp": float(100 * tv.sum() / n),
            "attention_top1_flip_pct": 100 * sum(row["top1_flips"] for row in rows) / n,
            "head_queries": n,
        }
    if abs(base_prob.sum() / n - 1) > 1e-6 or abs(signed.sum() / n) > 1e-6:
        raise ValueError("Distance partitions did not cover the actual causal attention mass")
    return metrics


def cosine(layers, kind):
    dot, old, new = np.array([
        layer[f"{kind}_original_port_dot_squares"] for layer in layers
    ]).sum(0).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return finite(dot / np.sqrt(old * new))


def run():
    plan, primary = (replay.read(path) for path in (replay.LOCK, replay.OUT))
    verify(replay.LOCK, primary["protocol_sha256"])
    for path, expected in plan["source_sha256"].items():
        verify(Path(path), expected)
    inputs = [replay.OUT, Path(__file__)]
    arms = dict(primary["attention_replays"])
    uniform_file = REPORT / "uniform_result.json"
    if uniform_file.exists():
        uniform = replay.read(uniform_file)
        assert uniform["protocol_sha256"] == sha(REPORT / "uniform_protocol.json")
        arms.update(uniform["attention_replays"])
        inputs.append(uniform_file)
    summaries, matched, changes = {}, {}, {}
    for role, arm in arms.items():
        cases = arm["cases"]
        if len(cases) != len(plan["cases"]):
            raise ValueError(f"{role} attention replay is incomplete")
        for case, expected in zip(cases,plan["cases"],strict=True):
            assert all(case[key] == expected[key] for key in ("id","task","queries"))
            assert case["length"] == len(expected["ids"])
            assert len(case["next_ids_parent"]) == len(case["next_ids_reciprocal"]) == len(case["queries"])
            assert replay.id_hash(expected["ids"]) == expected["ids_sha256"]
            assert [layer["layer"] for layer in case["layers"]] == list(range(1,33))
            assert all(layer["bitwise_norm"] for layer in case["layers"])
        summaries[role], changes[role] = {}, {}
        for cohort, tasks in COHORTS.items():
            examples = [case for case in cases if case["task"] in tasks]
            layers = [layer for case in examples for layer in case["layers"]]
            kinds = ("reciprocal", "full", "commuting_null") if role == "original_reciprocal" else ("reciprocal", "full")
            summaries[role][cohort] = {kind:pooled([layer[kind] for layer in layers]) for kind in kinds}
            changed = {(case["id"], q) for case in examples for q,a,b in zip(
                case["queries"],case["next_ids_parent"],case["next_ids_reciprocal"],strict=True
            ) if a != b}
            changes[role][cohort] = changed
            summaries[role][cohort]["model_readout"] = {
                "flips":len(changed), "query_count":sum(len(case["queries"]) for case in examples)
            }
            if role == "tf_opd_port":
                matched[cohort] = {kind:cosine(layers,kind) for kind in ("reciprocal","full")}
    overlap = {
        role: {cohort:len(changes[role][cohort] & changes["original_reciprocal"][cohort]) for cohort in COHORTS}
        for role in changes if role != "original_reciprocal"
    }
    summary = {
        "protocol_sha256":primary["protocol_sha256"],"summarizer_and_raw_sha256":{str(p):sha(p) for p in inputs},
        "distance_bins":plan["distance_bins_inclusive"],"results":summaries,
        "original_tf_opd_same_head_query_key_cosine":matched,"shared_readout_flips_with_original":overlap,
        "definition":"Each disjoint lag range contributes half its absolute probability changes to total variation "
                     "on the full causal softmax support. Pool the head/query/valid-key pairs for RMS score change, "
                     "and pool the exact matched pairs for cross-parent cosine.",
    }
    write_json(REPORT / "summary.json",summary)


if __name__ == "__main__":
    run()
