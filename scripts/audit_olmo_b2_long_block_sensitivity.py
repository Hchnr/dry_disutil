"""Check neighboring-block uncertainty and GPU co-residency for the 1280-token run."""

import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save


ROOT = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/matched_b2_rms_long_requests")
BLOCK_SIZE = 4
METRICS = ("wall_ms", "ttft_ms", "decode_wall_ms")


def draw_indices(count, seed):
    if count != 24:
        raise ValueError("Expected the complete 24 real blocks in measurement order")
    rng = np.random.default_rng(seed)
    starts = rng.integers(count, size=(10000, count // BLOCK_SIZE, 1))
    return ((starts + np.arange(BLOCK_SIZE)) % count).reshape(10000, count)


def differences(blocks, field):
    a, b = [np.array([np.mean([x[field] for x in row["observations"] if x["label"] == label]) for row in blocks])
            for label in ("A", "B")]
    return b - a, 100 * (b / a - 1)


def sham_test(blocks, field):
    if len(blocks) != 8:
        raise ValueError("Expected eight sham blocks with the frozen four-four balance")
    inner_minus_outer = [np.mean([r["observations"][i][field] for i in (1, 2)])
                         - np.mean([r["observations"][i][field] for i in (0, 3)]) for r in blocks]
    observed = np.mean([v if x["order"] == "ABBA" else -v for v, x in zip(inner_minus_outer, blocks, strict=True)])
    combos = list(itertools.combinations(range(8), 4))
    draws = [np.mean([v if i in indices else -v for i, v in enumerate(inner_minus_outer)]) for indices in combos]
    return {"assignments": len(combos), "mean_B_minus_A_ms": float(observed),
            "two_sided_p": sum(bool(abs(x) + 1e-12 >= abs(observed)) for x in draws) / len(draws)}


def external_usage(folder, start, finish, pids):
    found = {pid: set() for pid in pids}
    for row in read_jsonl(folder / "nvml_process_samples.jsonl"):
        for item in row.get("usage", []):
            stamp, pid = item["sample_epoch_us"], item["pid"]
            if pid in found and start <= stamp <= finish:
                found[pid].add((stamp, item["sm_percent"]))
    return {str(pid): {"samples": len(samples), "min_median_max_sm_percent": [float(f([x[1] for x in samples]))
                   for f in (min, np.median, max)] if samples else None} for pid, samples in found.items()}


def summarize(folder, plan):
    result = json.loads((folder / "result.json").read_text())
    if not result["bitwise_gate"] or "timing" not in result:
        raise ValueError(f"No completed paired timing at {folder}")
    rows = list(read_jsonl(folder / "blocks.jsonl"))
    real = [x for x in rows if x["kind"] == "real"]
    sham = [x for x in rows if x["kind"] == "sham"]
    indices = draw_indices(len(real), plan["bootstrap_seed"] + 1280)
    paired = {m: differences(real, m)[1] for m in METRICS}
    start = round(datetime.fromisoformat(rows[0]["UTC_start"]).timestamp() * 1e6)
    finish = round(datetime.fromisoformat(rows[-1]["observations"][-1]["UTC_end"]).timestamp() * 1e6)
    pre = json.loads((folder / "readiness.json").read_text())
    pids = {int(x["pid"]) for x in pre["processes_before"] + pre["processes_after"]}
    return {"raw_sha256": {k: sha256(folder / k) for k in ("blocks.jsonl", "nvml_process_samples.jsonl", "result.json")},
            "circular_4_real_block_paired_ci95_percent": {
                k: np.quantile(np.median(v[indices], axis=-1), [.025, .975]).tolist() for k, v in paired.items()},
            "balanced_exact_sham": {k: sham_test(sham, k) for k in METRICS},
            "active_sm_during_timing_for_preexisting_gpu_pids": external_usage(folder, start, finish, pids)}


if __name__ == "__main__":
    protocol = ROOT / "protocol.json"
    plan = json.loads(protocol.read_text())
    path = ROOT / "block_sensitivity.json"
    if path.exists():
        raise FileExistsError(path)
    results = {key: summarize(ROOT / f"{key}_gpu{idx}", plan) for key, idx in plan["assigned_gpus"].items()}
    save(path, {"protocol_sha256": sha256(protocol), "script_sha256": sha256(Path(__file__)), "results": results})
