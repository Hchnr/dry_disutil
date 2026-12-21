"""Bound local first-order target recovery at the measured FFN edit norm."""

from drydistill.fusion_export import Weights
from scripts.ifeval_anchor_layer_rope import ref_model
from scripts.ifeval_run import REPORTS, sha, write_json
from scripts.ifeval_upstream_format import CALIBRATION, PLAN, assemble_states, load_capture, read_json


def rms_adjoint(before, target, scale, epsilon):
    radius_squared = before.square().mean(dim=1, keepdim=True) + epsilon
    target = target * scale
    radial = (before * target).mean(dim=1, keepdim=True) / radius_squared
    return (target - before * radial) * radius_squared.rsqrt()


def relative_rms_bound(target, states, adjoint, energy):
    norm = ((adjoint @ adjoint.T) * (states @ states.T)).sum().clamp_min(0).sqrt()
    relative_squared_gain = float(2 * energy**0.5 * norm / target.square().sum())
    return 100 * (1 - max(0, 1 - relative_squared_gain) ** 0.5)


def bounds(state, protected, scale, epsilon, energy):
    import torch

    target = state["target"].double()
    states = torch.cat((state["active"], state["neutral"])).double()
    adjoint = torch.cat(
        (
            rms_adjoint(state["active_pre"].double(), target, scale, epsilon),
            -rms_adjoint(state["neutral_pre"].double(), target, scale, epsilon),
        )
    )
    projected = states - (states @ protected.T) @ protected
    return {
        "target_rms": float(target.square().mean().sqrt()),
        "rms_recovery_upper_pct_all_output_and_input_directions": relative_rms_bound(
            target, states, adjoint, energy
        ),
        "rms_recovery_upper_pct_all_output_directions_with_neutral_guard": relative_rms_bound(
            target, projected, adjoint, energy
        ),
    }


def main():
    import torch

    torch.set_num_threads(4)
    plan = read_json(PLAN)
    count, (code, donor) = load_capture(plan)
    calibration = read_json(CALIBRATION)
    source = Weights(ref_model(plan["anchor"]))
    epsilon = source.cfg["rms_norm_eps"]
    replay_path = REPORTS / "ifeval_upstream_format_local_replay.json"
    replay = read_json(replay_path)
    result = {}
    for layer in plan["layers_zero_based"]:
        key = f"model.layers.{layer}.mlp.down_proj.weight"
        scale = source.tensor(f"model.layers.{layer}.post_feedforward_layernorm.weight", "cpu").double()
        states = assemble_states(layer, calibration["scenarios"], code, donor)
        _, singular, vectors = torch.linalg.svd(states["fit"]["neutral"].double(), full_matrices=False)
        protected = vectors[singular > singular.max() * plan["guard_singular_relative_threshold"]]
        energy = max(variant[key]["bf16_actual"] for variant in replay.values())
        result[key] = {
            "bf16_squared_weight_budget": energy,
            "protected_input_rank": len(protected),
            **{group: bounds(state, protected, scale, epsilon, energy) for group, state in states.items()},
        }
    write_json(
        REPORTS / "ifeval_upstream_format_local_bound.json",
        {
            "calibration_input_tokens_already_captured": count,
            "additional_forward_calls": 0,
            "replay_sha256": sha(replay_path),
            "scope": "First-order bound with archived inputs fixed. No output rank constraint.",
            "layers": result,
        },
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()
