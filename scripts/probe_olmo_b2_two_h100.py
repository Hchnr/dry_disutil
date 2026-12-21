"""Run at most two original low-interference windows on each allocated H100."""

import argparse
import fcntl
from pathlib import Path
from time import sleep
from unittest.mock import patch

import confirm_olmo_paired_parent_b2_low_interference as source
from drydistill.eval_data import sha256
from drydistill.eval_run import save


ROOT = source.current.ROOT / "matched_b2_pg19_kv_arena"
UUID = {5: "GPU-f8dbf6c5-e78b-0bdf-d49d-1f5cdac72766", 6: "GPU-e90432ca-e269-5065-d040-ea656c50666b"}
ATTEMPTS = (1, 2)


def run(index):
    original = source.freeze()
    root = ROOT / f"readiness_gpu{index}"
    lock = root / "protocol.json"
    root.mkdir(parents=True, exist_ok=False)
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    plan = original | {"gpu": index, "uuid": UUID[index], "bounded_window_count": len(ATTEMPTS),
                       "source_protocol_sha256": sha256(source.LOCK),
                       "launcher_sha256": sha256(Path(__file__)),
                       "between_failed_windows_seconds": 3}
    save(lock, plan)
    print("device variant", index, sha256(lock), flush=True)
    with lease_path.open("r+") as lease, patch.multiple(
        source, GPU=index, LEASE=lease_path, LOCK=lock, VALIDATION=root / "source_validation.json"
    ):
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            save(root / "lease_busy.json", {"protocol_sha256": sha256(lock), "lease_busy": True})
            return
        card = source.snapshot()
        if card["uuid"] != UUID[index] or card["name"] != "NVIDIA H100 80GB HBM3":
            raise ValueError("This is not the intended H100 device")
        for attempt in ATTEMPTS:
            output = root / f"attempt_{attempt:02}"
            output.mkdir()
            state = source.readiness(output / "readiness.json", plan["readiness"])
            if state["eligible"]:
                source.validate(plan)
                source.run(plan, output, state)
                return
            if attempt != ATTEMPTS[-1]:
                sleep(plan["between_failed_windows_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, choices=tuple(UUID), required=True)
    run(parser.parse_args().device)
