"""Scale the original single-template direction to the new row's BF16 dose."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo31_paired_format_readout as evaluation
from scripts import fit_olmo31_paired_format_readout as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "equal_dose_single"
WORK = fit.WORK / "equal_dose_single"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
READ = fit.READ


def freeze():
    parent = evaluation.freeze()
    fitted = fit.REPORT / "code.json"
    source = READ(fitted)
    verify(fit.LOCK, source["protocol_sha256"])
    if "unrestricted_fitted" not in source["models"]:
        raise ValueError("No admitted multi-template dose to match")
    files = (Path(__file__), evaluation.LOCK, fitted)
    p = {"pins": {str(q): sha(q) for q in files},
         "target_dose": source["trials"]["unrestricted_fitted"]["squared_dose"],
         "scope": "Same-dose diagnostic control only. Scale the original physical single-format direction "
                  "to the new multi-format arm's BF16 dose. Record guard changes, run all fresh formats "
                  "without further tuning, and keep this comparator out of candidate selection."}
    if LOCK.exists() and READ(LOCK) != p:
        raise ValueError("The equal-dose control changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, p)
    return parent, p


@torch.inference_mode()
def construct(parent, p, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return READ(BUILD)["model"]
    code = parent["fixed"]["code31"]
    single = parent["fixed"]["single_code"]
    root = Path(code["path"])
    model = evaluation.native.official.BASE.common.load_model(root, device)
    key = fit.previous.KEY
    target = parent["target"]
    with ExitStack() as stack:
        bank = fit.CORE.Checkpoint(stack, code)
        old = fit.CORE.Checkpoint(stack, single)
        anchor = bank.tensor(key)[target].to(device)
        direction = old.tensor(key)[target].to(device).float()-anchor.float()
        value, scale = fit.CORE.prior.reverse_match(anchor, -direction, p["target_dose"], 1.)
        dose = fit.CORE.prior.dose(anchor, value)
        if abs(dose/p["target_dose"]-1.) > .0025:
            raise ValueError("Scaled old direction missed the physical matching tolerance")
        cases = READ(fit.ROWS)
        rules = fit.freeze()
        guards = ([q["signature"] for q in cases]+[q["cases"]["plain"] for q in cases]+rules["math"])
        stops = set(parent["stops"])
        before = fit.previous.metrics(model, guards, target, 4, stops)
        model.lm_head.weight[target].copy_(value)
        after = fit.previous.metrics(model, guards, target, 4, stops)
        breaks = fit.previous.changes(before, after)
        writer = fit.CORE.prior.replay.old.linear.controls.writer
        with patch.object(writer, "WORK", WORK):
            spec = writer.write_model(bank, {key: model.lm_head.weight.cpu().contiguous()},
                                      root, "single_equal", parent["parameters"])
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "model": spec, "scale": scale,
                       "squared_dose": dose, "negative_changes": breaks, "protected_decisions": len(before)})
    print("single template matched dose", dose, "guard changes", breaks, flush=True)
    return spec


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    parent, plan = freeze()
    with (fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        spec = construct(parent, plan, device)
        addition = parent | {"fixed": parent["fixed"] | {"single_equal": spec}}
        with patch.multiple(evaluation, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            evaluation.run(addition, "new", "single_equal", device)
