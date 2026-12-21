"""Audit exact physical exchanges on withheld development histories."""

import argparse
import fcntl
from pathlib import Path

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import calibrate_olmo31_qk_plane_exchange as c
from scripts import export_olmo31_qk_plane_exchange as export
from scripts.ifeval_run import sha, verify, write_json


@torch.inference_mode()
def run(gpu):
    plan = c.freeze()
    physical = c.READ(export.RECEIPT)
    verify(c.LOCK, physical["protocol_sha256"])
    verify(c.MASKS, physical["exchanges_sha256"])
    out = c.REPORT / "development_audit.json"
    freeze = {"protocol_sha256": sha(c.LOCK), "checkpoints_sha256": sha(export.RECEIPT),
              "method_sha256": sha(Path(__file__)), "scope": "Replay only the two separately frozen audit "
              "histories per domain. Use the baseline's strongest distinct competitor at all sampled decisions; "
              "each role receives exactly the same forced history, target, competitor and query indices. "
              "Neither development audit nor independent evaluation can select between the physical exports."}
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    rows = {d: [x for x in examples if x["use"] == "audit"] for d, examples in c.READ(c.INPUTS).items()}
    roles = {"pristine_5098": plan["source"], **physical["models"]}
    rivals, stats = {}, {}
    shared = c.native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with shared.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        for role, descriptor in roles.items():
            model = c.model_for(plan, device, descriptor)
            stats[role] = {}
            with olmo_layer_rope(model):
                for domain, cases in rows.items():
                    records = []
                    for example in cases:
                        ids, picks, _, expected = c.positions(example, plan, device)
                        index = (domain, example["slot"])
                        _, selected, score = c.actions(model, ids, picks, expected, rivals=rivals.get(index))
                        if role == "pristine_5098":
                            rivals[index] = selected.clone()
                        records.append(score)
                    stats[role][domain] = {"histories": len(records), "decisions": sum(a["decisions"] for a in records),
                                           "top1": sum(a["top1"] for a in records),
                                           "mean_fixed_gap": sum(a["gap"] for a in records) / len(records),
                                           "mean_fixed_loss": sum(a["loss"] for a in records) / len(records)}
            print(role, stats[role], flush=True)
            del model
    write_json(out, freeze | {"summary": stats})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    run(cli.parse_args().gpu)
