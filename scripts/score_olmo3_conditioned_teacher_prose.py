"""Match the published reciprocal transfer to its starting student on fixed prose."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import olmo3_conditioned_teacher_body_transfer as transfer
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts import score_olmo3_qk_budget_prose as scorer
from scripts.ifeval_run import sha, verify, write_json


REPORT = transfer.REPORT / "prose"
ROLES = (panel.BASE, panel.JOINT)
GPUS = {"pg19": 1, "c4": 3}


def freeze(domain):
    plan = panel.freeze()
    candidate = transfer.REPORT / f"{panel.JOINT}.json"
    file, count = scorer.DATA[domain]
    paths = (Path(__file__), Path(scorer.__file__), panel.LOCK, candidate, file)
    report = REPORT / domain
    report.mkdir(parents=True, exist_ok=True)
    lock = report / "protocol.json"
    if lock.exists():
        config = panel.prior.READ(lock)
        for p, digest in config["pins"].items():
            verify(Path(p), digest)
    else:
        config = {"pins": {str(p): sha(p) for p in paths},
                  "models": {panel.BASE: plan["baseline"], "dense_parent": plan["baseline"],
                             panel.JOINT: panel.prior.READ(candidate)},
                  "context": 2048, "tokens_per_batch": 4096, "logits_chunk": 1024,
                  "data": {domain: [str(file), count]}, "gpu": GPUS[domain], "seed": 805, "draws": 20_000}
        write_json(lock, config)
    return report, lock, config


def compare(domain, report, lock, config):
    rows = {}
    for role in ROLES:
        path = report / f"{role}_{domain}.json"
        value = panel.prior.READ(path)
        verify(lock, value["protocol_sha256"])
        rows[role] = sorted(value["records"], key=lambda r: r["id"])
    left, right = (rows[r] for r in ROLES)
    order = [(r["id"], r["tokens"]) for r in left]
    if order != [(r["id"], r["tokens"]) for r in right]:
        raise ValueError("Prose document IDs or target counts differ")
    count = np.array([r["tokens"] for r in left])
    delta = np.array([b["nll"] - a["nll"] for a, b in zip(left, right, strict=True)])
    picks = np.random.default_rng(config["seed"]).integers(len(count), size=(config["draws"], len(count)))
    boot = delta[picks].sum(1) / count[picks].sum(1)
    result = {"protocol_sha256": sha(lock), "documents": len(count), "targets": int(count.sum()),
              "ppl_change_percent": float(100*np.expm1(delta.sum()/count.sum())),
              "ci95_percent": (100*np.expm1(np.quantile(boot, [.025, .975]))).tolist()}
    write_json(report / "paired.json", result)
    print(domain, result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("domain", choices=tuple(GPUS))
    args = cli.parse_args()
    report, lock, config = freeze(args.domain)
    gpu = config["gpu"]
    with (panel.prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        with patch.multiple(scorer, REPORT=report, LOCK=lock):
            for role in ROLES:
                scorer.score(config, role, torch.device(f"cuda:{gpu}"))
        compare(args.domain, report, lock, config)
