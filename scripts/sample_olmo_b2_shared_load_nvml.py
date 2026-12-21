"""Read driver per-process measurements when container pmon hides PIDs."""

import json
from pathlib import Path
from time import monotonic, sleep, time_ns

import pynvml as nvml


REPORT = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/matched_b2_pg19_shared_load")


def main():
    nvml.nvmlInit()
    device = nvml.nvmlDeviceGetHandleByIndex(5)
    deadline = monotonic() + 150
    seen = set()
    output = REPORT / "process_nvml.jsonl"
    try:
        with output.open("x") as file:
            while monotonic() < deadline:
                try:
                    data = nvml.nvmlDeviceGetProcessUtilization(device, time_ns() // 1000 - 12_000_000)
                except nvml.NVMLError_NotFound:
                    data = []
                for row in data:
                    key = (row.pid, row.timeStamp)
                    if key in seen:
                        continue
                    seen.add(key)
                    record = {"device": 5, "uuid": nvml.nvmlDeviceGetUUID(device), "pid": row.pid,
                              "sample_epoch_us": row.timeStamp, "sm_percent": row.smUtil,
                              "memory_percent": row.memUtil}
                    file.write(json.dumps(record) + "\n")
                file.flush()
                if "timing" in json.loads((REPORT / "result.json").read_text()):
                    break
                sleep(1)
    finally:
        nvml.nvmlShutdown()
    print(f"{len(seen)} process measurements", flush=True)


if __name__ == "__main__":
    main()
