"""Audit the phase-gain admission failure without reading validation outputs."""

import argparse
import fcntl
from pathlib import Path

import torch
import torch.nn.functional as F

from drydistill.fusion_export import Weights
from scripts import eval_olmo31_phase_selective_branch_gains as trial
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

ROOT = trial.ROOT / "rounding_audit"
LOCK = ROOT / "protocol.json"


def freeze():
    source = trial.freeze()
    lock = {"sources": {str(x): sha(x) for x in (Path(__file__), trial.LOCK, Path(trial.__file__))},
            "initial_frozen_run": {"exec": 71600, "completed_construction_forwards": 16,
                                   "first_failing_layer_one_based": 8, "actual_positive_symmetric_coordinates": 9,
                                   "required_coordinates_in_every_layer": 32},
            "scope": "Recompute the original frozen fit effects before and after the representability constraint. "
                     "Do not read validation outcomes, modify the first threshold, or construct any candidate."}
    ROOT.mkdir(parents=True, exist_ok=True)
    trial.seal(LOCK, lock)
    return source


def audit_layers(p, model, donor, saved, device):
    x, y = saved
    n, width = len(p["math_fit"]), len(trial.GEN_POSITIONS[0])
    half = n // 2
    out = {}
    for l in trial.LAYERS:
        prefix = f"model.layers.{l}"
        layer = model.model.layers[l]
        gain = layer.post_feedforward_layernorm.weight
        eps = layer.post_feedforward_layernorm.variance_epsilon
        x0 = torch.stack(x[l][:n]).to(device)
        z = trial.rms(torch.stack(y[l][:n]).to(device), eps)
        a, b, c = [donor.tensor(f"{prefix}.mlp.{k}_proj.weight", device) for k in ("gate", "up", "down")]
        guide = donor.tensor(f"{prefix}.post_feedforward_layernorm.weight", device)
        target = F.linear(F.silu(F.linear(x0, a)) * F.linear(x0, b), c)
        delta = ((trial.rms(target, eps) * guide.float()).bfloat16().float()
                 - (z * gain.float()).bfloat16().float())
        chunks = list(zip(z.split((half, n - half)), delta.split((half, n - half)), strict=True))
        early1, early2 = [trial.effect(q[:, :width], r[:, :width]) for q, r in chunks]
        late1, late2 = [trial.effect(q[:, width:], r[:, width:]) for q, r in chunks]
        consistent = (early1 * early2) > 0
        surplus = torch.minimum(early1.abs() - late1.abs(), early2.abs() - late2.abs()).clamp_min(0)
        wanted = torch.minimum(gain.float().abs() * trial.MAX_RELATIVE_GAIN, surplus) * consistent
        magnitude = trial.symmetric(gain, wanted)
        eligible = (wanted > 0) & (gain.float() >= .001)
        bits = gain.view(torch.int16)
        up = (bits + 1).view(torch.bfloat16).float() - gain.float()
        down = gain.float() - (bits - 1).view(torch.bfloat16).float()
        smallest = torch.minimum(up, down)
        one_sided = torch.where(early1 > 0, up, down)
        fraction = wanted[eligible] / smallest[eligible]
        out[str(l + 1)] = {
            "native_teacher_gain_different_coordinates": int((gain != guide).sum()),
            "same_sign_early_projection_in_two_fit_groups": int(consistent.sum()),
            "positive_float_surplus": int((wanted > 0).sum()),
            "float_eligible_after_positive_gain_floor": int(eligible.sum()),
            "one_sided_BF16_coordinates": int((eligible & (one_sided <= wanted)).sum()),
            "symmetric_BF16_coordinates": int((magnitude > 0).sum()),
            "median_float_surplus_over_smaller_first_step": float(fraction.median()),
            "float_eligible_fraction_below_first_step": float((fraction < 1).float().mean()),
        }
        print("phase gain resolution", l + 1, int(eligible.sum()), int((magnitude > 0).sum()), flush=True)
    if out["8"]["symmetric_BF16_coordinates"] != 9:
        raise ValueError("Audit failed to reproduce the original admission bound")
    return out


@torch.inference_mode()
def run(index):
    p = freeze()
    device = f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        torch.set_num_threads(4)
        for role in ("anchor", "math_donor"):
            for name, digest in p[role]["shards"].items():
                verify(Path(p[role]["path"]) / name, digest)
        model = load_checkpoint(Path(p["anchor"]["path"]), device)
        if sum(q.numel() for q in model.parameters()) != p["parameter_count"] or model.dtype != torch.bfloat16:
            raise ValueError("Wrong native BF16 model")
        fit = p["math_fit"] + p["code_guard"]
        saved = trial.gather(model, fit, device)
        layers = audit_layers(p, model, Weights(p["math_donor"]["path"]), saved, device)
        result = {"protocol_sha256": sha(LOCK), "source_protocol_sha256": sha(trial.LOCK), "layers": layers,
                  "num_layers_at_frozen_minimum": sum(q["symmetric_BF16_coordinates"] >= 32 for q in layers.values()),
                  "two_run_total_native_forward_calls": 32,
                  "two_run_fit_replay_tokens": 2 * sum(len(c["input"]) for c in fit),
                  "validation_calls": 0, "generated_tokens": 0, "backward_calls": 0}
        trial.seal(ROOT / "results.json", result)
        print("phase gain audit complete", sha(ROOT / "results.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=5)
    arg = cli.parse_args()
    run(arg.gpu)
