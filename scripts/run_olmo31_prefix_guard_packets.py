"""Resume the sealed confirmation at complete fixed-shape native batches."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import olmo31_causal_ffn_margin_floor as candidate
from scripts import olmo31_prefix_guard_confirmation as test
from scripts.ifeval_run import sha, verify

READ = test.guard.READ
SAVE = test.OLD.linear.controls.panel.probe.safety.reserved.write_private


def run(plan, role, device):
    release = test.guard.REPLAY.release
    if role == "writeback":
        candidate.freeze()
        build = READ(candidate.BUILD)
        verify(candidate.LOCK, build["protocol_sha256"])
        if build["checkpoints"] is None:
            raise ValueError("No physical writeback passed the frozen preflight")
        spec = build["checkpoints"][role]["model"]
    else:
        spec = test.model_spec(plan, role)

    def checkpointed(decoder, tokenizer, trials, group, current):
        out, n = {}, current["batch"]
        local = test.WORK / "packets" / f"{role}_{group}"
        local.mkdir(parents=True, exist_ok=True, mode=0o700)
        for i in range(0, len(trials), n):
            cases = trials[i:i + n]
            file = local / f"{i:03d}.json"
            binding = {"lock": sha(test.LOCK), "model": spec, "code": sha(Path(__file__)),
                       "ids": [q["case"]["id"] for q in cases]}
            if file.exists():
                item = READ(file)
                if item["binding"] != binding:
                    raise ValueError("Existing packet is bound to other inputs")
                packet = item["packet"]
            else:
                packet = release(decoder, tokenizer, cases, group, current)
                SAVE(file, {"binding": binding, "packet": packet})
                print(role, group, i, len(packet), flush=True)
            if set(packet) != set(binding["ids"]):
                raise ValueError("Unexpected packet trials")
            out.update(packet)
        return out

    with patch.object(test, "model_spec", return_value=spec), patch.object(
        test.guard.REPLAY, "release", side_effect=checkpointed
    ):
        test.run(plan, role, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=test.ROLES)
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    plan = test.freeze()
    with (test.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(plan, args.role, device)
