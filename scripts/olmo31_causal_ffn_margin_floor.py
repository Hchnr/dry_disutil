"""Fit donor and protection targets with one-sided competition constraints."""

import argparse
import fcntl
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.ffn_margin_floor import margin_floor_update
from drydistill.ffn_pair_guard import projected_grams
from scripts import olmo31_causal_ffn_pair_guard as equality
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

full = equality.full
prior = equality.prior
READ = full.READ
REPORT = equality.REPORT / "margin_floor"
WORK = equality.WORK / "margin_floor"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"


def freeze():
    original = equality.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    e = READ(equality.BUILD)
    verify(equality.LOCK, e["protocol_sha256"])
    if e["checkpoints"] is not None:
        raise ValueError("Pair-equality already met the physical requirements")
    keys = (Path(__file__), Path("src/drydistill/ffn_margin_floor.py"), equality.LOCK, equality.BUILD)
    plan = original | {
        "pins": {str(p): sha(p) for p in keys}, "rivals": 3, "fit_margins": [.25, .125],
        "guard_floors": [.125, .0625, 0.], "scales": [1., 1.03125, .96875],
        "target_support": "All nine targets before leave-one-out, as the parent gate requires at least eight. "
                          "Order leave-one-out candidates by continuous edit norm within each margin setting.",
        "scope": "Protect only a lower bound on each early signed margin. The bound is the smaller of the "
                 "original native margin and selected guard floor. Keep original target actions, 512 rows, broad "
                 "guard, .4 percent dose, preflight, and confirmation without reading held results.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    spec = plan["recipient"]
    root = Path(spec["path"])
    with ExitStack() as stack:
        checkpoint = Checkpoint(stack, spec)
        base = checkpoint.tensor(prior.KEY).to(device)
        net = full.OLD.BASE.common.load_model(root, device)
        early = full.capture(net, plan, full.panels(plan))
        train = full.targets(plan, device)
        n = len(train)
        axis = torch.tensor(plan["rows"], device=device)
        broad = prior.old_guard.linear.activations(net, plan["guards"])[31][1].flatten(0, 1)
        before = F.linear(broad, base).float()
        baseline = prior.preflight(net, base, train, broad, before)
        guards = equality.capture_pairs(net, base, early["fit"], plan["rivals"])
        fit_grad, baseline_margin, other_grad = equality.measurements(net, train, guards, axis, baseline["pair_margin"])
        features = torch.cat((torch.stack([x["features"] for x in train]), guards["features"]))
        inner = projected_grams(features, broad, plan["guard_ridge_relative"])
        basis = [torch.cat((x, *(x[n:] for _ in range(len(other_grad) - 1)))) for x in inner]
        gradients = torch.cat((fit_grad, *other_grad))
        guard_gaps = guards["margin"].T.contiguous().flatten()
        matrix_norm = base.double().norm().item()
        attempts, accepted = [], None
        for omit_allowed, floor, margin in product((False, True), plan["guard_floors"], plan["fit_margins"]):
            required = torch.cat((margin - baseline_margin, guard_gaps.clamp(max=floor) - guard_gaps))
            proposed = []
            for omit in range(n) if omit_allowed else [None]:
                i = torch.arange(len(required), device=device)
                if omit is not None:
                    i = i[i != omit]
                edit, active = margin_floor_update(*(v[i] for v in basis), gradients[i], required[i],
                                                   plan["fit_ridge_relative"])
                proposed.append((edit.double().norm().item(), omit, active, edit))
            for norm, omit, active, edit in sorted(proposed, key=lambda item: item[0]):
                for scale in plan["scales"]:
                    weight = base.clone()
                    weight[axis] = (base[axis].float() + scale * edit).to(base.dtype)
                    energy = prior.dose(base, weight)
                    rel = energy ** .5 / matrix_norm
                    fit = prior.preflight(net, weight, train, broad, before)
                    protected = full.score_states(net, weight, early["fit"])
                    attempt = {"guard_floor": floor, "fit_margin": margin, "omit": omit, "norm": norm,
                               "active_constraints": active, "scale": scale, "relative_frobenius": rel,
                               "preflight": fit, "early": protected}
                    attempts.append(attempt)
                    print("floor", floor, margin, omit, scale, rel, fit["top1"], fit["guard_relative_rms"],
                          protected["unchanged"], protected["total"], flush=True)
                    if (fit["top1"] >= 8 and fit["guard_relative_rms"] <= .001 and rel <= .004
                            and protected["total"] - protected["unchanged"] <= 1):
                        accepted = weight, edit, energy, attempt
                        break
                if accepted is not None:
                    break
            if accepted is not None:
                break
        models, best = None, None
        if accepted is not None:
            positive, edit, energy, best = accepted
            reverse, s = prior.reverse_match(base[axis], edit, energy, best["scale"])
            negative = base.clone()
            negative[axis] = reverse
            if abs(prior.dose(base, negative) / energy - 1.) > .0025:
                raise ValueError("Failed equal physical dose")
            models = {}
            with patch.object(prior.replay.old.linear.controls.writer, "WORK", WORK):
                for role, weight, multiplier in (("writeback", positive, best["scale"]), ("reverse", negative, -s)):
                    models[role] = {
                        "model": prior.replay.old.linear.controls.writer.write_model(
                            checkpoint, {prior.KEY: weight.cpu().contiguous()}, root, role, plan["parameters"]),
                        "preflight": prior.preflight(net, weight, train, broad, before),
                        "physical_displacement_square": prior.dose(base, weight), "scale": multiplier,
                        "native_decisions": {p: full.score_states(net, weight, rows) for p, rows in early.items()},
                    }
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "attempts": attempts, "selected": best,
                       "fit_actions": len(train), "guard_positions": len(broad), "checkpoints": models})


def confirm(plan, action, device):
    with patch.multiple(equality, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
        equality.prospective(plan, action, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "construct", "anchor", "writeback", "reverse",
                                                    "report", "confirm", "confirm-report"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        elif action == "confirm-report":
            confirm(p, action, None)
        elif action == "report":
            with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                prior.report(p)
        else:
            with (full.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                if action == "construct":
                    construct(p, device)
                elif action == "confirm":
                    confirm(p, action, device)
                else:
                    with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                        prior.run_model(p, action, device)
