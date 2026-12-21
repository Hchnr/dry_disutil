"""Evaluate a direct Code3.1 down-matrix transplant at the fitted physical dose."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open

from scripts import fit_olmo31_teacher_donor_ffn as fit
from scripts import olmo31_teacher_donor_native_branch as branch
from scripts.eval_olmo31_native_math_holdout import model_record
from scripts.ifeval_run import sha, verify, write_json

ROLE = "teacher_direct_delta"
RECEIPT = fit.REPORT / f"{ROLE}_development_receipt.json"


def matched_layer(parent, donor, reference):
    old, direction = parent.float(), donor.float() - parent.float()
    target = float((reference.float() - old).square().sum())
    direction_dose = float(direction.square().sum())
    if not target or not direction_dose:
        raise ValueError("Matching requires two nonzero matrix differences")
    low, high = 0., max(1., 2. * (target / direction_dose) ** .5)
    best = (float("inf"), 0., None, 0.)
    for _ in range(26):
        scale = (low + high) * .5
        candidate = (old + scale * direction).bfloat16()
        observed = float((candidate.float() - old).square().sum())
        error = abs(observed / target - 1.)
        if error < best[0]:
            best = (error, scale, candidate, observed)
        if observed < target:
            low = scale
        else:
            high = scale
    error, scale, selected, observed = best
    if error > .002:
        raise ValueError("The direct difference cannot reach the preselected BF16 dose")
    return selected, {"target_squared_dose": target, "actual_squared_dose": observed,
                      "relative_squared_dose_error": error, "teacher_delta_scale": scale}


def materialize(plan):
    evidence = fit.REPORT / "teacher_prior.json"
    source = fit.READ(evidence)
    verify(fit.LOCK, source["method_sha256"])
    if not source["static_candidate"]:
        raise ValueError("The reference fit has no physical dose")
    verify(source["weight"], source["weight_sha256"])
    if RECEIPT.exists():
        record = fit.READ(RECEIPT)
        verify(evidence, record["fitted_dose_receipt_sha256"])
        return record["models"][ROLE]
    parent = plan["parent"]
    with ExitStack() as handles:
        original = fit.Checkpoint(handles, parent)
        old = original.tensor(fit.KEY)
        if not old.equal(fit.checkpoint_tensor(plan["teacher"]["control"])):
            raise ValueError("Recipient and Math3.1 starting matrix differ")
        donor = fit.checkpoint_tensor(plan["teacher"]["teacher"])
        reference = handles.enter_context(safe_open(source["weight"], framework="pt", device="cpu"))
        replacement, dose = matched_layer(old, donor, reference.get_tensor(fit.KEY))
        handles.enter_context(patch.object(fit.writer, "WORK", fit.WORK))
        raw = fit.writer.write_model(original, {fit.KEY: replacement}, Path(parent["path"]), ROLE, parent["parameters"])
    spec = model_record(raw)
    write_json(RECEIPT, {"fitted_dose_receipt_sha256": sha(evidence), "method_sha256": sha(fit.LOCK), "dose": dose,
                         "scope": "The fitted arm supplies physical dose only. The direction is the complete raw "
                                  "Code3.1 minus Math3.1 final down-matrix, without activation or label fitting.",
                         "models": {ROLE: spec}})
    return spec


def score(gpu, spec):
    source, groups = branch.source_plan()
    with (fit.WORK.parent / f"cuda{gpu}.lease").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        for name in branch.GROUPS:
            path = branch.REPORT / f"{ROLE}_{name}.json"
            if path.exists():
                if branch.read_receipt(f"{ROLE}_{name}")["model_spec"] != spec:
                    raise ValueError("The existing direct-transfer score uses a different checkpoint")
            else:
                branch.model_score(source, name, groups[name], gpu, spec, ROLE)
    counts = {}
    for name in branch.GROUPS:
        old = branch.read_receipt(f"{name}_00")["rows"]
        new = branch.read_receipt(f"{ROLE}_{name}")["rows"]
        pairs = list(zip(old, new, strict=True))
        if any(a["case"] != b["case"] for a, b in pairs):
            raise ValueError("The direct-transfer control has unmatched cases")
        counts[name] = {"before": sum(x["strict"] for x in old), "after": sum(x["strict"] for x in new),
                        "novel_strict": sum(not a["executed"] and b["strict"] for a, b in pairs),
                        "lost": sum(a["strict"] and not b["strict"] for a, b in pairs)}
    write_json(fit.REPORT / f"{ROLE}_source.json", {"checkpoint_receipt_sha256": sha(RECEIPT), "counts": counts})
    print(counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    score(args.gpu, materialize(fit.freeze()))
