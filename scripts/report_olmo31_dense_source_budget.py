"""Pair published Math3.1 students with the directly cold-scored dense margin source."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_body_head_factorial as factorial
from scripts import eval_olmo31_ffn_quadratic_budget as ffn
from scripts import olmo31_static_body_compact_overlay as overlay
from scripts.ifeval_run import sha, write_json

REPORT = ffn.artifacts.REPORT
NARROW = "math31_1612_margin"
QK = "math31_5098_qk_margin"


def verify_dense_qk_head():
    dense = ffn.native.read(ffn.artifacts.SOURCE)["models"][ffn.artifacts.margin.ROLES[0]]
    target = ffn.native.read(factorial.REGISTRY)["models"]["margin"]
    before = Path(dense["path"]) / dense["rewritten_shard"]
    after = Path(target["path"]) / next(iter(target["shards"]))
    lo, hi, _, _ = overlay.head_extent(before)
    new_lo, new_hi, _, _ = overlay.head_extent(after)
    if hi - lo != new_hi - new_lo:
        raise ValueError("A direct source comparison requires the exact shared BF16 head shape")
    return overlay.verify_heads(before, lo, after, new_lo, hi - lo)


def panel(kind):
    bank, plan, root, work, lock = ffn.freeze(kind)
    groups, ids, factorial_rows, factorial_pins = factorial.collect(kind, include_new=True)
    original = factorial_rows[factorial.cell(factorial.LOW, "margin")]
    resized = factorial_rows[factorial.cell(factorial.HIGH, "margin")]
    arms = {NARROW: original, QK: resized}
    pins = {}
    for role in ffn.ROLES:
        arms[role] = {}
        for group in groups:
            rows, evidence = ffn.paired.load_group(kind, role, group, plan, root, work, lock, bank)
            if set(rows) != set(ids):
                raise ValueError("Dense and compressed receipts must share the original paired tasks")
            arms[role][group] = [rows[i] for i in ids]
            pins.update(evidence)
    metric = "strict" if kind == "fourth" else "joint"
    values = {role: np.array([[x[metric] for x in a[g]] for g in groups], dtype=np.int8)
              for role, a in arms.items()}
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    pairs = [(r, ffn.DENSE) for r in values if r != ffn.DENSE] + [(r, QK) for r in ffn.artifacts.ROLES]
    comparisons = {}
    for candidate, control in pairs:
        difference = values[candidate] - values[control]
        sample = 100 * difference.mean(0)[draws].mean(1)
        ci = np.quantile(sample, [0.025, 0.975]).tolist()
        comparisons[f"{candidate}_vs_{control}"] = {
            "delta_pp": float(100 * difference.mean()), "ci95_pp": ci,
            "ci95_bonferroni_pp": np.quantile(sample, [0.025 / len(pairs), 1 - 0.025 / len(pairs)]).tolist(),
            "gains": int((difference > 0).sum()), "losses": int((difference < 0).sum()),
            "same_tokens_and_stop": sum(
                (a["tokens"], a["finish"]) == (b["tokens"], b["finish"])
                for group in groups for a, b in zip(arms[candidate][group], arms[control][group], strict=True)
            ),
        }
        if kind == "fourth":
            comparisons[f"{candidate}_vs_{control}"]["passes_floor"] = ci[0] >= plan["noninferiority_lower_pp"]
    factorial_file = factorial.REPORT / "factorial.json"
    return {"dense_and_ffn_protocol_sha256": sha(lock), "factorial_sha256": sha(factorial_file),
            "n_tasks": len(ids), "strict": {r: int(x.sum()) for r, x in values.items()},
            "comparisons": comparisons, "packet_sha256": pins | factorial_pins}


if __name__ == "__main__":
    digest = verify_dense_qk_head()
    panels = {kind: panel(kind) for kind in ffn.BANKS}
    report = {"reporter_sha256": sha(Path(__file__)), "scope": "Retrospective exact-ID comparison of all frozen "
              "compressed Math3.1 margin-head models against their direct dense parent. No model selection.",
              "identical_full_dense_and_5098_qk_head_sha256": digest, "panels": panels}
    write_json(REPORT / "matched_dense_budget.json", report)
    print({kind: result["strict"] for kind, result in panels.items()}, flush=True)
