"""Build and verify M1-F/M2-F as source checkpoints finish downloading.

Run from the repository root with PYTHONPATH=src. M3 is intentionally not
queued here, because it requires a separate diagnosis of both experts.
"""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time


def log(*items):
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), *items, flush=True)


def wait_for(check, timeout, interval):
    deadline = time.monotonic() + timeout
    while True:
        value = check()
        if value:
            return value
        if time.monotonic() > deadline:
            raise TimeoutError("inputs or GPU resources unavailable")
        time.sleep(interval)


def available_gpu(devices, min_free):
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    available = {int(i): int(m) for i, m in (line.split(",") for line in rows) if int(i) in devices}
    if not available:
        raise ValueError("none of the requested GPUs are visible")
    pick = max(available, key=available.get)
    return f"cuda:{pick}" if available[pick] >= min_free else None


def execute(args, cfg, output):
    def await_sources(names):
        log("waiting for SHA-verified", names)
        wait_for(lambda: all((Path(cfg[k]) / "source.json").is_file() for k in names), args.wait, 30)

    def launch(label, module, *argv):
        command = [sys.executable, "-u", "-m", "drydistill.fusion_" + module, "--config", str(args.config)]
        if module != "report":
            gpu = wait_for(lambda: available_gpu(args.gpus, args.min_free), args.wait, 20)
            command.extend(["--device", gpu])
        command.extend(argv)
        log("starting", label, *command)
        with (output / f"{label}.log").open("a") as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
        log("finished", label)

    await_sources(["math", "code"])
    launch("primary", "export", "--methods", "mean", "allocate")
    launch("ablations", "export", "--methods", "pair", "random", "double", "math_ffn", "code_ffn")
    launch("probe", "probe")
    launch("preliminary_audit", "report")
    await_sources(["base"])
    launch("strong1", "export", "--methods", "task", "ties")
    launch("strong2", "export", "--methods", "actmat")
    launch("strong3", "export", "--methods", "tsv")
    launch("final_audit", "report", "--check-hash")
    log("M2-F ready")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fusion.json"))
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--min-free", type=int, default=24576, help="minimum free GPU MiB before launch")
    parser.add_argument("--wait", type=int, default=21600, help="maximum seconds per wait")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output = Path(cfg["results"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, cfg, output)
