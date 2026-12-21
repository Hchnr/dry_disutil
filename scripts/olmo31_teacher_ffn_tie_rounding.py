"""Use only BF16 midpoint ties to match the mean actual teacher FFN response."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from scripts import olmo31_ffn_tie_rounding as linear
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = linear.REPORT / "teacher_branch"
WORK = linear.WORK / "teacher_branch"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
ROLES = linear.CANDIDATES


def freeze():
    base = linear.freeze()
    if LOCK.exists():
        p = linear.READ(LOCK)
        for leaf, digest in p["pins"].items():
            verify(Path(leaf), digest)
        return p
    plan = base | {
        "pins": {str(p): sha(p) for p in (Path(__file__), linear.LOCK, Path(linear.rounding.__file__))},
        "method": "Use the first experiment's exact BF16 midpoint ties, the same named 24 unlabeled "
                  "calibration prefixes and four matrices, but replay both teachers' actual BF16 FFNs on "
                  "shared pre-gate inputs. Match their mean post-normalized update. Undo the midpoint "
                  "fixed output gain and use the positive projection of the midpoint update to choose the "
                  "radial scale of the target, since output RMS normalization absorbs that degree of freedom. "
                  "Fit two-sweep nearest-tie updates activated by both document halves, as in the linear "
                  "midpoint experiment. Each rewritten layer must reduce actual native BF16 post-RMS MSE "
                  "on both calibration halves, otherwise retain the nearest-even layer and its unchanged control.",
        "projection_ridge_relative": 1e-5,
        "prior_fit_labels": "None. Inputs to all three branches are from one midpoint model. Teachers are read "
                            "only for layer-local calibration, with no generation or full teacher calibration run.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def native_target(index, layer, common, sources):
    before_gate, z = common
    norm = layer.post_feedforward_layernorm
    gain_key = f"model.layers.{index}.post_feedforward_layernorm.weight"
    teacher = []
    for role in ("code", "math31"):
        source = sources[role]
        w = [source.tensor(linear.weight_key(index, leaf)).to(z.device) for leaf in ("gate", "up", "down")]
        gain = source.tensor(gain_key).to(z.device)
        middle = F.silu(F.linear(before_gate, w[0])) * F.linear(before_gate, w[1])
        y = F.linear(middle, w[2]).float()
        teacher.append((gain * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + norm.variance_epsilon)))
                       .to(torch.bfloat16).float())
    return (teacher[0] + teacher[1]) * .5


def effective_weight_error(z, residual, ridge):
    """Represent small residual matrices in the common span of calibration inputs."""
    x = F.normalize(z.float().flatten(0, 1), dim=-1)
    signal = (residual * z.float().norm(dim=-1, keepdim=True).clamp_min(1e-12).reciprocal()).flatten(0, 1)
    gram = x @ x.T
    gram.diagonal().add_(ridge * gram.diagonal().mean())
    fit = torch.cholesky_solve(signal, torch.linalg.cholesky(gram)).T @ x
    remaining = fit @ x.T - signal.T
    projection_loss = float(remaining.double().square().sum() / signal.double().square().sum().clamp_min(1e-30))
    return fit, projection_loss


def physical_losses(z, module, weight, teacher):
    actual = module(F.linear(z, weight)).float()
    return (actual - teacher).double().square().reshape(2, -1).sum(1)


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, linear.READ(BUILD)["protocol_sha256"])
        return
    with ExitStack() as stack:
        ckpts = {role: Checkpoint(stack, plan["models"][role]) for role in linear.SOURCES}
        root = Path(plan["models"]["half"]["path"])
        model = linear.controls.panel.BASE.common.load_model(root, device)
        states = linear.activations(model, plan["fit"])
        candidates, records = {r: {} for r in ROLES}, []
        for index in linear.LAYERS:
            layer = model.model.layers[index]
            norm = layer.post_feedforward_layernorm
            gain = norm.weight.float()
            if (gain.abs() < 1e-5).any():
                raise ValueError("Normalizing the target requires nonzero output gain")
            local = states[index]
            z = local[1]
            key = linear.weight_key(index, "down")
            half, left, right = (ckpts[r].tensor(key).to(device) for r in linear.SOURCES)
            ideal, move = linear.rounding.midpoint_ties(left, right, half)
            teacher = native_target(index, layer, local, ckpts)
            before = F.linear(z, half).float()
            direction = teacher / gain
            scale = ((before * direction).sum(-1, keepdim=True) /
                     direction.square().sum(-1, keepdim=True).clamp_min(1e-12)).clamp_min(0.)
            target_raw = scale * direction
            fit, projection_loss = effective_weight_error(z, before - target_raw, plan["projection_ridge_relative"])
            halves = tuple(x.flatten(0, 1) for x in z.chunk(2))
            chosen = linear.rounding.coordinated_flips(fit, move, halves, seed=plan["seed"] + index)
            sham = linear.rounding.matched_shuffle(move, chosen, seed=plan["seed"] - index)
            nearest_loss = physical_losses(z, norm, half, teacher)
            alternative = (half.float() + chosen * move).to(half.dtype)
            proposed_loss = physical_losses(z, norm, alternative, teacher)
            accepted = bool((proposed_loss < nearest_loss).all())
            if not accepted:
                chosen.zero_()
                sham.zero_()
            masks = dict(zip(ROLES, (chosen, sham), strict=True))
            losses = {"half": nearest_loss.tolist()}
            for role, mask in masks.items():
                value = (half.float() + mask * move).to(half.dtype)
                if not torch.equal((value.float() - ideal).abs(), (half.float() - ideal).abs()):
                    raise ValueError("A written weight left the nearest BF16 bin")
                if accepted:
                    candidates[role][key] = value.cpu().contiguous()
                losses[role] = physical_losses(z, norm, value, teacher).tolist()
            records.append({"layer": index, "accepted": accepted, "projection_residual_fraction": projection_loss,
                            "native_teacher_postnorm_fit_sse": losses,
                            "geometry": linear.source_stats(ideal, half, move, left, right, masks)})
            print(index, records[-1]["native_teacher_postnorm_fit_sse"], accepted, flush=True)
        if not candidates[ROLES[0]]:
            write_json(BUILD, {"protocol_sha256": sha(LOCK), "constructed": False, "layers": records})
            return
        with patch.object(linear.controls.writer, "WORK", WORK):
            artifacts = {r: linear.controls.writer.write_model(ckpts["half"], candidates[r], root,
                                                              r, plan["parameters"]) for r in ROLES}
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "constructed": True, "models": artifacts, "layers": records,
                       "unlabeled_input_positions": len(plan["fit"]) * linear.WIDTH,
                       "teacher_branch_position_evaluations": 2 * len(linear.LAYERS) * len(plan["fit"]) * linear.WIDTH})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "native", "posterior", "score", *ROLES))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    if args.action != "freeze":
        with (WORK.parent.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            if args.action == "construct":
                construct(plan, device)
            elif linear.READ(BUILD)["constructed"]:
                with patch.multiple(linear, REPORT=REPORT, LOCK=LOCK, WORK=WORK, BUILD=BUILD):
                    actions = {"native": linear.native_audit, "posterior": linear.posterior_audit}
                    if args.action in actions:
                        actions[args.action](plan, device)
                    elif args.action == "score":
                        linear.score(plan)
                    else:
                        with patch.multiple(linear.controls, REPORT=REPORT, LOCK=LOCK, WORK=WORK, CALCULATION=BUILD):
                            linear.controls.generate(plan, args.action, device)
