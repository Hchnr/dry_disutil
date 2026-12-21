"""Replay the frozen 32B teacher comparison on three idle resident GPUs."""

import argparse
import fcntl
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_combined_teacher as previous
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = previous.REPORT / "idle_replay"


def placements_snapshot(devices):
    args = ["nvidia-smi", "--id=" + ",".join(str(d.index) for d in devices)]
    summary = subprocess.check_output([*args, "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
                                       "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    rows = [line.split(",") for line in summary]
    return [{"index": int(i), "uuid": uuid.strip(), "used_mib": int(memory), "free_mib": int(free),
             "gpu_util_pct": int(util)} for i, uuid, memory, free, util in rows]


def run(devices):
    original_report = previous.REPORT
    original = original_report / "protocol.json"
    archived = original_report / "result.json"
    plan = previous.resident.info(original)
    measured = previous.resident.info(archived)
    if (plan["placement"] != list(map(str, devices)) or measured["protocol_sha256"] != sha256(original)
            or sha256(previous.release.DEFAULT_PACKAGE / "standalone.json") != plan["checkpoint_sha256"]):
        raise ValueError("The idle replay must use the original three-card placement and exact checkpoints")
    if (REPORT / "protocol.json").exists():
        raise FileExistsError(REPORT / "protocol.json")
    boot = placements_snapshot(devices)
    if len(boot) != len(devices) or any(gpu["used_mib"] >= 1024 or gpu["gpu_util_pct"] > 5 for gpu in boot):
        raise ValueError(f"The selected GPUs are not idle before loading: {boot}")
    REPORT.mkdir(exist_ok=True)
    replay_protocol = {**plan, "replay_of_protocol_sha256": sha256(original),
                       "previous_result_sha256": sha256(archived), "gpus_before_loading": boot,
                       "runner_sha256": sha256(Path(__file__)), "timed_runner_sha256": sha256(Path(previous.__file__)),
                       "same_protocol": "Exactly the original prompts, three-card placement, both checkpoints, "
                                        "streams, four positions, episode lengths, parity audit and gates. "
                                        "Observe timing again with all GPU memory and compute idle at admission. "
                                        "The already-frozen teacher A/A confidence requirement still applies."}
    save(REPORT / "protocol.json", replay_protocol)
    try:
        with patch.object(previous, "REPORT", REPORT), patch.object(previous, "freeze", return_value=replay_protocol):
            previous.run(devices)
    finally:
        save(REPORT / "gpus_after_replay.json", placements_snapshot(devices))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=3, type=int, default=(0, 2, 6))
    args = parser.parse_args()
    if len(set(args.devices)) != 3 or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Select the original three cards and set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with ExitStack() as leases:
        for index in sorted(args.devices):
            lock = leases.enter_context((previous.release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
