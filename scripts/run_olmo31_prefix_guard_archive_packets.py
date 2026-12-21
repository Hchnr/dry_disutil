"""Resume the archived causal writeback audit per fixed-size native packet."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import olmo31_causal_ffn_margin_floor as current
from scripts import olmo31_causal_ffn_pair_rows as previous
from scripts.ifeval_run import sha, verify, write_json

prior = current.prior
READ = current.READ
SAVE = prior.replay.old.linear.controls.panel.probe.safety.reserved.write_private


def anchor(plan):
    old = previous.freeze()
    if any(old[key] != plan[key] for key in ("target_rows", "recipient", "parameters", "held_rule")):
        raise ValueError("The archived anchor does not bind the same question fold and fits")
    report = current.REPORT / "anchor"
    report.mkdir(exist_ok=True)
    for group in READ(prior.replay.old.CASES):
        source = previous.REPORT / "anchor" / f"{group}.json"
        receipt = READ(source)
        verify(previous.LOCK, receipt["protocol_sha256"])
        verify(previous.BUILD, receipt["construction_sha256"])
        verify(Path(receipt["raw"]), receipt["raw_sha256"])
        if receipt["role"] != "anchor" or receipt["checkpoint"] != plan["recipient"]:
            raise ValueError("The archived anchor has an incompatible model")
        write_json(report / source.name, receipt | {"reused_receipt": str(source), "reused_sha256": sha(source),
                                                   "protocol_sha256": sha(current.LOCK),
                                                   "construction_sha256": sha(current.BUILD)})


def run(plan, role, device):
    release = prior.replay.release
    spec = READ(current.BUILD)["checkpoints"][role]["model"]

    def checkpointed(decoder, tokenizer, trials, group, protocol):
        if not trials:
            return {}
        size = protocol["batch"]
        name = "held" if trials[0]["native_first"] is None else "fit"
        local = current.WORK / "packets" / role / group / name
        local.mkdir(parents=True, exist_ok=True, mode=0o700)
        result = {}
        for index in range(0, len(trials), size):
            rows = trials[index:index + size]
            file = local / f"{index:03d}.json"
            key = {"lock": sha(current.LOCK), "build": sha(current.BUILD), "model": spec,
                   "ids": [t["case"]["id"] for t in rows], "code": sha(Path(__file__))}
            if file.exists():
                stored = READ(file)
                if stored["binding"] != key:
                    raise ValueError("Unexpected archive packet binding")
                result.update(stored["packet"])
            else:
                output = release(decoder, tokenizer, rows, group, protocol)
                if set(output) != set(key["ids"]):
                    raise ValueError("Incomplete native archive batch")
                SAVE(file, {"binding": key, "packet": output})
                result.update(output)
                print(role, group, name, index, len(output), flush=True)
        return result

    with patch.multiple(prior, LOCK=current.LOCK, BUILD=current.BUILD, WORK=current.WORK, REPORT=current.REPORT), \
            patch.object(prior.replay, "release", side_effect=checkpointed):
        prior.run_model(plan, role, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("anchor", "writeback", "reverse"))
    cli.add_argument("--gpu", type=int, default=2)
    args = cli.parse_args()
    p = current.freeze()
    verify(current.LOCK, READ(current.BUILD)["protocol_sha256"])
    if args.role == "anchor":
        anchor(p)
    else:
        with (prior.replay.old.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(p, args.role, device)
