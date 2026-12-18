"""Run independent OLMo generation jobs, one process per model and per GPU.

Diagnostic workers may start before the exports are complete. Formal runs
must wait for the recorded joint-experiment decision.
"""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from drydistill.generation import source_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("diag", "formal"), required=True)
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--wait", type=int, default=6 * 3600, help="Maximum idle seconds")
    args = parser.parse_args()
    cfg = json.loads(Path("configs/fusion.json").read_text())
    root = Path("results/generation")
    jobs = ["olmo-math", "olmo-code", *cfg["m1"], "allocate", "olmo-base"]
    jobs += [k for k in cfg["m2"] if k != "allocate"]
    if args.mode == "formal":
        decision = json.loads((root / "gate.json").read_text())
        if decision["start_m3"]:
            jobs.extend(cfg["m3"])
        jobs.remove("double")
    start = time.monotonic()
    print(args.device, args.mode, "queue", jobs, flush=True)
    while True:
        pending = []
        for name in jobs:
            dst = root / name
            ready = dst / f"{args.mode}.done.json"
            if ready.exists():
                continue
            pending.append(name)
            path = source_path(name)
            manifest = path / ("source.json" if name.startswith("olmo-") else "fusion.json")
            if not manifest.is_file():
                continue
            dst.mkdir(parents=True, exist_ok=True)
            with (dst / ".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if ready.exists():
                    continue
                free = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        args.device.split(":")[-1],
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                    ]
                )
                if int(free.strip()) < 33 * 1024:
                    continue
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "drydistill.generation",
                    name,
                    "--device",
                    args.device,
                    "--mode",
                    args.mode,
                ]
                if name == "double":
                    cmd += ["--batch", "8"]
                subprocess.run(cmd, check=True)
                start = time.monotonic()
                break
        else:
            if not pending:
                print("Generation complete", flush=True)
                return
            if time.monotonic() - start > args.wait:
                raise TimeoutError(f"Missing jobs {pending}")
            time.sleep(10)


if __name__ == "__main__":
    main()
