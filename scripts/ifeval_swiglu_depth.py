"""One depth-adaptive IF channel circuit using the frozen sparse-graft runner."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_rollout_margin import rms_backward
from scripts.ifeval_run import REPORTS, verify

STEM = "ifeval_swiglu_depth"
PLAN = Path(f"configs/{STEM}.json")
RUNNER = Path(f"scripts/{STEM}.py")
SHARED = Path("scripts/ifeval_swiglu_format.py")
ROOT = Path("results/ifeval_fusion/swiglu_depth")


def robust_minimum_margin(original_margin, floor, ratio):
    return floor + ratio * (-original_margin).clamp_min(0)


def normalized(x, gain, eps):
    return gain.double() * x * (x.square().mean(1, keepdim=True) + eps).rsqrt()


def solve_depth_adaptive(features, remaining, residual, targets, head, gn, fn, eps, cfg):
    """Fit the original first-branch gap with a depth-dependent positive reserve."""
    import torch
    from torch.nn.functional import linear

    z, base, skip = features.double(), remaining.double(), residual.double()
    weight = base.new_zeros((base.shape[1], z.shape[1]))
    positions = torch.arange(len(z), device=z.device)
    cap = cfg["max_single_step_relative_residual_rms"] * base.square().mean().sqrt()
    recorded, minimum = [], None
    for _ in range(cfg["output_solve_steps"]):
        raw = base + z @ weight.T
        after = skip + normalized(raw, gn, eps)
        logits = linear(normalized(after, fn, eps).bfloat16(), head).float()
        winners = logits[positions, targets]
        logits[positions, targets] = -torch.inf
        contenders = logits.topk(cfg["competitors_per_position"], dim=1)
        margin = winners[:, None] - contenders.values
        if minimum is None:
            original = margin[:, 0]
            minimum = robust_minimum_margin(
                original, cfg["fitted_margin"], cfg["margin_to_original_depth_ratio"]
            )
        deficit = (minimum[:, None] - margin).clamp_min(0)
        index, slot = (deficit > 0).nonzero(as_tuple=True)
        metrics = {
            "active_constraints": len(index),
            "squared_deficit": float(deficit.square().sum()),
            "best_margin_mean": float(margin[:, 0].mean()),
            "best_margin_minimum": float(margin[:, 0].min()),
        }
        if not recorded:
            metrics.update(
                original_margins=original.tolist(),
                requested_minimum_margins=minimum.tolist(),
            )
        recorded.append(metrics)
        if not len(index):
            break
        other = contenders.indices[index, slot]
        direction = head[targets[index]].float() - head[other].float()
        gradient = rms_backward(raw[index], gn, rms_backward(after[index], fn, direction, eps), eps)
        observed = z[index]
        gram = (observed @ observed.T) * (gradient @ gradient.T)
        ridge = cfg["output_solve_ridge"] * gram.diag().mean()
        factor = 0.0
        if ridge > 0:
            dual = torch.linalg.solve(
                gram + ridge * torch.eye(len(gram), dtype=gram.dtype, device=gram.device),
                deficit[index, slot].double(),
            )
            delta = (gradient.T * dual) @ observed
            movement = (z @ delta.T).square().mean().sqrt()
            factor = min(1.0, float(cap / movement)) if movement > 0 else 0.0
            weight.add_(delta, alpha=factor)
        metrics["analytic_step_multiplier"] = factor
    return weight.bfloat16(), recorded


def main():
    # Load a private module instance. The old experiment and its paths remain sealed.
    cfg = read_json(PLAN)
    verify(SHARED, cfg["shared_swiglu_runner_sha256"])
    spec = spec_from_file_location("swiglu_depth_runner", SHARED)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.STEM = STEM
    runner.PLAN = PLAN
    runner.RUNNER = RUNNER
    runner.LOCK = REPORTS / f"{STEM}_lock.json"
    runner.RECEIPT = REPORTS / f"{STEM}_capture.json"
    runner.ENERGY = REPORTS / f"{STEM}_feasibility.json"
    runner.PROBE = REPORTS / f"{STEM}_natural_probe.json"
    runner.DECISION = REPORTS / f"{STEM}_decision.json"
    runner.ROOT = ROOT
    runner.ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_swiglu_depth")
    runner.CAPTURE = ROOT / "captured_natural_and_forced.pt"
    runner.solve_output = solve_depth_adaptive
    runner.main()


if __name__ == "__main__":
    main()
