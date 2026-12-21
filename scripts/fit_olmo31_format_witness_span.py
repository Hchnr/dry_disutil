"""Expand the paired format span with directions from violated linear constraints."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.ffn_pair_guard import projected_grams
from scripts import audit_olmo31_paired_prompt_feasibility as proof
from scripts import fit_olmo31_paired_format_readout as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "witness_span"
WORK = fit.WORK / "witness_span"
LOCK = REPORT / "protocol.json"
READ = fit.READ
MAX_ADDED = 8


def freeze():
    p = fit.freeze()
    files = (Path(__file__), fit.LOCK, fit.ROWS)
    plan = {"pins": {str(q): sha(q) for q in files}, "extra_directions": MAX_ADDED,
            "scope": "Use only the original development inequalities. Whenever a positive certificate "
                     "annihilates the current pair span, add the normalized broad-projected component "
                     "of its weighted ambient constraint normal perpendicular to the current span."}
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("Witness expansion inputs changed")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return p


def expansion(conditions, basis, broad):
    signed = {(q["id"], q["step"]): q["row"] for q in conditions}
    stages = []
    for i in range(MAX_ADDED+1):
        cert = proof.infeasibility(conditions, basis)
        stages.append({"rank": len(basis), "certificate": cert})
        if i == MAX_ADDED or not cert["certificate"]:
            break
        normal = sum(q["weight"] * signed[q["id"], q["step"]] for q in cert["support"])
        _, vector, norm = projected_grams(normal[None, :], broad, 1e-5)
        new = (vector*norm[:, None]).flatten()
        for _ in range(2):
            new = new - (new @ basis.T) @ basis
        norm_new = new.norm()
        if norm_new.item() <= 1e-10 or (new @ normal).item() <= 0:
            raise ValueError("A positive witness has no realizable new normal direction")
        basis = torch.cat((basis, (new/norm_new)[None, :]))
        stages[-1]["ambient_normal_norm"] = float(normal.norm())
        stages[-1]["perpendicular_normal_norm"] = float(norm_new)
    return basis, stages


@torch.inference_mode()
def run(p, role, device):
    destination = REPORT / f"{role}.json"
    if destination.exists():
        verify(LOCK, READ(destination)["protocol_sha256"])
        return
    spec = p["models"][role]
    root = Path(spec["path"])
    rows = READ(fit.ROWS)
    styles = p["positive_formats"]
    prompts = [q["cases"][s] for q in rows for s in styles]
    guarded = [q["signature"] for q in rows]+[q["cases"]["plain"] for q in rows]+p["math"]
    target, stops = p["target"], set(p["stops"])
    with ExitStack() as stack:
        bank = fit.CORE.Checkpoint(stack, spec)
        net = fit.previous.dose.base.held.official.BASE.common.load_model(root, device)
        old = bank.tensor(fit.previous.KEY)[target].to(device)
        broad = fit.previous.guard_text(net, p["broad_guards"])
        pos = fit.previous.metrics(net, prompts, target, 1, stops)
        neg = fit.previous.metrics(net, guarded, target, 4, stops)
        basis, _ = fit.basis_for(rows, pos, neg, broad, styles)
        conditions = proof.inequalities(pos, neg, target, p["margin"])
        span, trace = expansion(conditions, basis, broad)
        d, active = fit.paired_solve(pos, neg, span, target, p["margin"])
        value = (old.float()+d.flatten().float()).to(old.dtype)
        head = net.lm_head.weight
        head[target].copy_(value)
        fitted = fit.previous.metrics(net, prompts, target, 1, stops)
        checked = fit.previous.metrics(net, guarded, target, 4, stops)
        count = fit.first_counts(fitted, styles, target)
        breaks = fit.previous.changes(neg, checked)
        physical = {"target_first": count, "guard_changes": breaks, "binding": active,
                    "margin_min": min(q["margin"] for q in fitted),
                    "squared_dose": fit.CORE.prior.dose(old, value)}
        native = None
        if (breaks <= p["maximum_negative_changes"] and min(count.values()) == len(rows)
                and not trace[-1]["certificate"]["certificate"]):
            writer = fit.CORE.prior.replay.old.linear.controls.writer
            place = WORK / role
            place.mkdir(parents=True, exist_ok=True, mode=0o700)
            with patch.object(writer, "WORK", place):
                native = writer.write_model(bank, {fit.previous.KEY: head.cpu().contiguous()}, root,
                                            "witness_fitted", p["parameters"])
    write_json(destination, {"protocol_sha256": sha(LOCK), "stages": trace, "physical": physical, "model": native})
    print(role, [q["certificate"].get("weighted_lower_bound") for q in trace], physical, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=fit.ANCHORS)
    cli.add_argument("--gpu", type=int, default=1)
    a = cli.parse_args()
    p = freeze()
    with (fit.CORE.old.OLD.linear.WORK.parent / f"cuda{a.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{a.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(p, a.role, device)
