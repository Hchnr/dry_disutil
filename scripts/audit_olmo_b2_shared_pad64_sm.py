"""Bind NVML host PIDs before timing, then attribute SM under the fresh Pad64 schedule."""

import argparse
import json
from statistics import median
from time import time_ns
from unittest.mock import patch

import confirm_olmo_b2_shared_pad64_fresh as primary
import numpy as np

from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = primary.ROOT
INDEX = {"c4": 3, "pg19": 5}
LOCK = ROOT / "process_namespace_protocol.json"


def freeze():
    if LOCK.exists():
        return primary.current.prior.read(LOCK)
    data = {"source_sha256": sha256(__file__), "primary_sha256": sha256(primary.LOCK),
            "timestamp_epoch_us": time_ns() // 1000, "roles": {},
            "logic": "nvidia-smi uses host PIDs while the benchmark has namespaced Python PIDs. "
                     "During model loading, before any timed block, identify the sole new compute "
                     "PID relative to the authoritative under-lease readiness snapshots. "
                     "Recompute only the frozen pre-window sensitivity using this binding; "
                     "primary all-block and moving-block intervals are unchanged. "
                     "Report observed external SM sample counts and quantiles by PID."}
    for cohort, idx in INDEX.items():
        folder = ROOT / f"{cohort}_gpu{idx}"
        if (folder / "blocks.jsonl").exists():
            raise ValueError("Namespace mapping must be locked before any timing begins")
        ready_file = folder / "readiness.json"
        ready = primary.current.prior.read(ready_file)
        prior_pids = {int(x["pid"]) for t in ("processes_before", "processes_after") for x in ready[t]}
        with patch.object(primary.old, "GPU", idx):
            live = primary.old.processes()
        new = {int(x["pid"]) for x in live}.difference(prior_pids)
        if len(new) != 1:
            raise ValueError(f"Expected sole new compute process relative to readiness on GPU {idx}: {new}")
        data["roles"][cohort] = {"original_readiness_sha256": sha256(ready_file), "gpu": idx,
                                 "host_benchmark_pid": new.pop(), "old_residents": sorted(prior_pids),
                                 "observed_active_compute": live}
    save(LOCK, data)
    return data


def summarise_process(values):
    if not values:
        return {"count": 0}
    return {"count": len(values), "median_sm_percent": float(median(values)),
            "p90_sm_percent": float(np.quantile(values, .90)), "maximum_sm_percent": max(values)}


def attribute(lock):
    if lock["source_sha256"] != sha256(__file__) or lock["primary_sha256"] != sha256(primary.LOCK):
        raise ValueError("Timing process attribution protocol mismatch")
    plan = primary.freeze()
    output = {"protocol_sha256": sha256(LOCK), "cases": {}}
    for cohort, info in lock["roles"].items():
        directory = ROOT / f"{cohort}_gpu{info['gpu']}"
        with (directory / "blocks.jsonl").open() as file:
            rows = [json.loads(line) for line in file]
        result = primary.current.prior.read(directory / "result.json")
        if len(rows) != len(plan["rounds"]) or result["timing"]["raw_sha256"] != sha256(directory / "blocks.jsonl"):
            raise ValueError(f"Timed results absent or incomplete for {cohort}")
        own_pid = info["host_benchmark_pid"]
        samples = {}
        with (directory / "nvml_process_samples.jsonl").open() as file:
            for line in file:
                for record in json.loads(line).get("usage", []):
                    samples.setdefault(record["pid"], []).append(record["sm_percent"])
        if own_pid not in samples:
            raise ValueError(f"Mapped host PID was not observed during {cohort} timing")
        prewindow = {}
        for row in rows:
            history = row["preblock"]
            foreign = [x for x in history["foreign_process"] if x["pid"] != own_pid]
            for sample in foreign:
                prewindow.setdefault(sample["pid"], []).append(sample["sm_percent"])
            history["quiet_like"] = (history["nvml_process_query_available"]
                                     and max(x["gpu_sm"] for x in history["device"]) <= 20
                                     and all(x["sm_percent"] <= 20 for x in foreign))
        estimates = primary.summary(rows, plan)
        baseline = result["timing"]["contrasts"]
        for name, contrasts in estimates.items():
            for stage in plan["stages"]:
                for metric in ("paired_median_percent", "paired_95_percent", "moving_four_block_ci95_percent"):
                    if baseline[name][stage][metric] != contrasts[stage][metric]:
                        raise ValueError("Process attribution changed the primary all-block result")
        output["cases"][cohort] = {"primary_result_sha256": sha256(directory / "result.json"),
                                     "raw_timing_sha256": sha256(directory / "blocks.jsonl"),
                                     "background": {str(k): summarise_process(v) for k, v in samples.items() if k != own_pid},
                                     "prewindow_background": {str(k): summarise_process(v) for k, v in prewindow.items()},
                                     "corrected_contrasts": estimates}
    save(ROOT / "process_attribution.json", output)
    return output


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("action", choices=("freeze", "attribute"))
    selected = args.parse_args().action
    info = freeze()
    print("process namespace protocol", sha256(LOCK), info["roles"], flush=True)
    if selected == "attribute":
        forensic = attribute(info)
        print({k: v["background"] for k, v in forensic["cases"].items()}, flush=True)
