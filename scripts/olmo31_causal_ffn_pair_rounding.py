"""Recover guard preservation lost when a causal final-FFN edit is cast to BF16."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.bf16_guarded_residual_round import round_with_guards
from scripts import olmo31_causal_ffn_pair_writeback as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = prior.REPORT / "neighbor_rounding"
WORK = prior.WORK / "neighbor_rounding"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"


def freeze():
    p = prior.freeze()
    if LOCK.exists():
        record = prior.READ(LOCK)
        for path, digest in record["pins"].items():
            verify(Path(path), digest)
        return record
    built = prior.READ(prior.BUILD)
    verify(prior.LOCK, built["protocol_sha256"])
    if built["checkpoints"] is not None:
        raise ValueError("The original native guard did not require recovery")
    preferred = next(r for r in built["scales"] if r["top1"] >= .8 * r["total"]
                     and r["relative_frobenius"] <= p["physical_relative_frobenius_limit"])
    files = (Path(__file__), Path("src/drydistill/bf16_guarded_residual_round.py"), prior.LOCK, prior.BUILD)
    route = p | {
        "pins": {str(path): sha(path) for path in files}, "repair_scale": preferred["scale"],
        "scope": "Keep the causal targets, held fold, parameters, and predeclared guard limit unchanged. "
                 "Use the first previous candidate that hit at least 80% of development actions and met dose. "
                 "Recover native guard error by neighboring BF16 rounding on each of the two guard halves, "
                 "penalizing changes to the nine original anchor projections. Permit a neighboring alternative "
                 "only if the ideal is at least a quarter BF16 step from the nearest value. Use 2 then 4 sweeps "
                 "and the same preflight rule. A reversed physical update is matched on actual Frobenius dose.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, route)
    return route


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, prior.READ(BUILD)["protocol_sha256"])
        return
    ray = prior.ray
    data = torch.load(ray.WORK / "targets.pt", weights_only=True)
    by_id = {(g, r["id"]): r for g, rows in data.items() for r in rows}
    training = [by_id[tuple(key)] for key in plan["target_rows"]]
    with ExitStack() as stack:
        mentor = plan["recipient"]
        root = Path(mentor["path"])
        checkpoint = Checkpoint(stack, mentor)
        net = prior.replay.old.BASE.common.load_model(root, device)
        guard = prior.old_guard.linear.activations(net, plan["guards"])[31][1].flatten(0, 1)
        features = torch.stack([r["features"] for r in training]).to(device)
        wanted = torch.stack([r["pair_proposal"].float() - r["original"].float() for r in training]).to(device)
        anchored = prior.fit_update(features, wanted, guard, plan["guard_ridge_relative"], plan["fit_ridge_relative"])
        base = checkpoint.tensor(prior.KEY).to(device)
        continuous = base.float() + plan["repair_scale"] * anchored
        native_guard = F.linear(guard, base).float()
        base_guard_power = native_guard.double().square().sum()
        ideal_guard = F.linear(guard.float(), continuous - base.float())
        ideal_ratio = float((ideal_guard.double().square().sum() / base_guard_power).sqrt())
        base_norm = base.double().square().sum().sqrt().item()
        scan = []
        accepted = None
        for sweeps in (2, 4):
            candidate, changes = round_with_guards(base, continuous, guard, features, seed=plan["seed"], sweeps=sweeps)
            physical = prior.preflight(net, candidate, training, guard, native_guard)
            energy = prior.dose(base, candidate)
            motion = energy**.5 / base_norm
            stats = {"sweeps": sweeps, "rounding_changes": changes, "relative_frobenius": motion, **physical}
            scan.append(stats)
            print(stats, flush=True)
            if (physical["top1"] >= .8 * len(training) and physical["guard_relative_rms"] <= .001
                    and motion <= plan["physical_relative_frobenius_limit"]):
                accepted = candidate, energy
                break
        controls = None
        if accepted is not None:
            candidate, energy = accepted
            reverse, scale = prior.reverse_match(base, candidate.float() - base.float(), energy, 1.)
            reverse_energy = prior.dose(base, reverse)
            if abs(reverse_energy - energy) > .0025 * energy:
                raise ValueError("The reversed edit did not match actual dose")
            controls = {}
            with patch.object(prior.replay.old.linear.controls.writer, "WORK", WORK):
                for role, weight in zip(prior.ROLES, (candidate, reverse), strict=True):
                    model = prior.replay.old.linear.controls.writer.write_model(
                        checkpoint, {prior.KEY: weight.cpu().contiguous()}, root, role, plan["parameters"])
                    controls[role] = {
                        "model": model, "preflight": prior.preflight(net, weight, training, guard, native_guard),
                        "physical_displacement_square": prior.dose(base, weight), "reverse_magnitude": scale,
                    }
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "continuous_guard_relative_rms": ideal_ratio,
                       "fit_actions": len(training), "guard_positions": len(guard), "scales": scan,
                       "checkpoints": controls})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "construct", "anchor", "report", *prior.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for role in args.actions:
        if role == "freeze":
            print(sha(LOCK), flush=True)
        elif role == "report":
            with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                prior.report(p)
        else:
            with (prior.replay.old.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                if role == "construct":
                    construct(p, device)
                else:
                    with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                        prior.run_model(p, role, device)
