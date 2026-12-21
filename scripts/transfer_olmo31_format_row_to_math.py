"""Check a frozen Code-derived row displacement on the strongest Math backbone."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo31_paired_format_readout as evaluation
from scripts import fit_olmo31_paired_format_readout as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "math_backbone_transfer"
WORK = fit.WORK / "math_backbone_transfer"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
ROLE = "math_transfer"
READ = fit.READ


def freeze():
    p = evaluation.freeze()
    files = (Path(__file__), fit.LOCK, fit.REPORT / "code.json", evaluation.LOCK)
    delta = evaluation.spec_for(p, "code_unrestricted")
    plan = {"pins": {str(f): sha(f) for f in files}, "source": p["fixed"]["code31"],
            "edited": delta, "anchor": p["fixed"]["math31"], "row": p["target"],
            "scope": "Apply the previously fitted Code3.1 row difference to Math3.1, then round BF16 "
                     "once. No new fit, recalibration, scale choice, or data reads for the mapping. "
                     "The earlier test registry is reused as a follow-up and does not certify fresh generalization."}
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("Backbone-transfer plan changed")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return p, plan


@torch.inference_mode()
def construct(p, plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return READ(BUILD)["model"]
    root = Path(plan["anchor"]["path"])
    q = fit.freeze()
    cases = READ(fit.ROWS)
    protected = [c["signature"] for c in cases]+[c["cases"]["plain"] for c in cases]+q["math"]
    probes = [c["cases"][style] for c in cases for style in q["positive_formats"]]
    token, key = plan["row"], fit.previous.KEY
    stops = set(q["stops"])
    with ExitStack() as stack:
        code, edited, math = [fit.CORE.Checkpoint(stack, plan[k]) for k in ("source", "edited", "anchor")]
        difference = edited.tensor(key)[token].float()-code.tensor(key)[token].float()
        head = math.tensor(key).clone()
        old = head[token].clone()
        head[token] = (old.float()+difference).to(old.dtype)
        realized = fit.CORE.prior.dose(old, head[token])
        model = evaluation.native.official.BASE.common.load_model(root, device)
        before = fit.previous.metrics(model, protected, token, 4, stops)
        pos = fit.previous.metrics(model, probes, token, 1, stops)
        model.lm_head.weight[token].copy_(head[token].to(device))
        after = fit.previous.metrics(model, protected, token, 4, stops)
        edited_pos = fit.previous.metrics(model, probes, token, 1, stops)
        delta = fit.previous.changes(before, after)
        evidence = {"original": fit.first_counts(pos, q["positive_formats"], token),
                    "transferred": fit.first_counts(edited_pos, q["positive_formats"], token),
                    "protected_changes": delta, "protected_positions": len(before), "squared_dose": realized}
        print(evidence, flush=True)
        if delta > q["maximum_negative_changes"]:
            write_json(BUILD, {"protocol_sha256": sha(LOCK), "development": evidence, "model": None})
            return None
        writer = fit.CORE.prior.replay.old.linear.controls.writer
        with patch.object(writer, "WORK", WORK):
            out = writer.write_model(math, {key: head.contiguous()}, root, ROLE, p["parameters"])
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "development": evidence, "model": out})
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    p, plan = freeze()
    with (fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dev = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        spec = construct(p, plan, dev)
        if spec:
            comparison = p | {"fixed": p["fixed"] | {ROLE: spec}}
            with patch.multiple(evaluation, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
                evaluation.run(comparison, "new", ROLE, dev)
