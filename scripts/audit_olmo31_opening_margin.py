"""Explain the single-row formatting decision on previously frozen prompts."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from scripts import eval_olmo31_opening_readout as confirmation
from scripts import fit_olmo31_opening_readout as fit
from scripts import olmo31_fit_code_prefix_closed_loop as core
from scripts.ifeval_run import sha, verify, write_json

REPORT = confirmation.REPORT / "margin_diagnostic"
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "result.json"


def freeze():
    candidate = confirmation.freeze()
    files = (Path(__file__), confirmation.LOCK, confirmation.archive.ROWS, confirmation.authored.CASES)
    p = {"pins": {str(q): sha(q) for q in files},
         "scope": "Post-evaluation row-margin diagnostic. Only the fully frozen checkpoints are used. "
                  "Compare the original Code3.1 and the exact written row at the first native decision."}
    if LOCK.exists() and confirmation.READ(LOCK) != p:
        raise ValueError("Diagnostic protocol changed")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json(LOCK, p)
    return candidate


@torch.inference_mode()
def run(p, device):
    if RESULT.exists():
        verify(LOCK, confirmation.READ(RESULT)["protocol_sha256"])
        return
    token = p["opening"]
    root = Path(p["models"]["code31"]["path"])
    net = confirmation.archive.official.BASE.common.load_model(root, device)
    param = net.lm_head.weight[token]
    original = param.detach().clone()
    panels = {"source": [r["case"] for r in confirmation.READ(fit.dose.base.ROWS)]}
    for cohort in ("authored", "official"):
        for group, questions in confirmation.prompts(cohort).items():
            panels[f"{cohort}/{group}"] = questions
    stops = set(p["stops"])
    all_rows, aggregate = {}, {}
    with ExitStack() as stack:
        bank = core.Checkpoint(stack, p["models"]["writeback"])
        new = bank.tensor(fit.KEY)[token].to(device)
        plain = core.Checkpoint(stack, p["models"]["code31"])
        if not torch.equal(plain.tensor(fit.KEY)[token].to(device), original):
            raise ValueError("Native recipient does not contain the verified baseline row")
        for tag, cases in panels.items():
            param.copy_(original)
            previous = fit.metrics(net, cases, token, 1, stops)
            param.copy_(new)
            current = fit.metrics(net, cases, token, 1, stops)
            pair_rows = []
            for a, b in zip(previous, current, strict=True):
                if a["id"] != b["id"] or not torch.equal(a["hidden"], b["hidden"]):
                    raise ValueError("Changing the readout altered the fixed-history input")
                pair_rows.append({"id": a["id"], "before": a["margin"], "after": b["margin"],
                                  "gain": b["margin"]-a["margin"], "target_first": b["winner"]==token})
            all_rows[tag] = pair_rows
            aggregate[tag] = {
                "n": len(pair_rows), "target_first": sum(q["target_first"] for q in pair_rows),
                "median_margin_before": float(np.median([q["before"] for q in pair_rows])),
                "median_margin_after": float(np.median([q["after"] for q in pair_rows])),
                "median_gain": float(np.median([q["gain"] for q in pair_rows])),
            }
            print(tag, aggregate[tag], flush=True)
    write_json(RESULT, {"protocol_sha256": sha(LOCK), "aggregate": aggregate, "rows": all_rows})


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--gpu", type=int, default=3)
    ns = args.parse_args()
    p = freeze()
    with (core.old.OLD.linear.WORK.parent / f"cuda{ns.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dev = torch.device(f"cuda:{ns.gpu}")
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(p, dev)
