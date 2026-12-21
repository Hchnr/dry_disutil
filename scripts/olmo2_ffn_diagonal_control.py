"""Remove only off-diagonal input covariance from the OLMo 2 FFN selector."""

import argparse
import gc
import json
from hashlib import file_digest
from pathlib import Path

import torch
from olmo2_ffn_gaussian_fold import apply_layer
from olmo2_ffn_stronger_controls import evaluate, reference
from olmo2_plane_validation import load_checkpoint
from query_layered_frontier import write_student

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import (
    Gaussian,
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    quadrature,
    swiglu_moments,
)

MODE = "ffn_diagonal_nofold"


def masks(study, device, full_masks):
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(Path(study["teacher"]), device)
    count = study["removed_per_layer"]
    rule = quadrature(device, order=study["marginal_order"])
    residual = embedding_gaussian(net.model.embed_tokens.weight)
    selected = []
    for i, layer in enumerate(net.model.layers):
        inputs = add_attention(residual, layer, True, self_mass=study["attention_self_mass"],
                               other_tokens=study["attention_neighbors"])
        gate, up, down = (p.weight.float() for p in
                          (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        full = swiglu_moments(gate, up, inputs, *rule)
        metric, residual = ff_metric_and_residual(inputs, inputs, gate, up, down, full, None,
                                                  layer.post_feedforward_layernorm)
        full_ids = (full.second * metric).clamp_min(0).argsort(stable=True)[:count].tolist()
        if set(full_ids) != set(full_masks[i]):
            raise ValueError(f"Full Gaussian mask did not reproduce reference A at layer {i + 1}")
        diagonal = Gaussian(inputs.mean, torch.diag(inputs.covariance.diagonal()))
        proxy = swiglu_moments(gate, up, diagonal, *rule).second * metric
        if not torch.isfinite(proxy).all():
            raise ValueError(f"Nonfinite diagonal score at layer {i + 1}")
        ids = proxy.argsort(stable=True)[:count].tolist()
        selected.append(ids)
        print(f"layer={i + 1:02} reference_overlap={len(set(ids) & set(full_ids))}", flush=True)
    return selected


@torch.inference_mode()
def export(path, device):
    _, study, base, ref, mapping = reference(path)
    output = base.parent / MODE
    if output.exists():
        raise ValueError(f"Use a fresh checkpoint path: {output}")
    base_map = json.loads((base / "mapping.json").read_text())
    with (base / "model.safetensors").open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != base_map["model_sha256"]:
            raise ValueError("Changed physical starting checkpoint")
    removed = masks(study, device, mapping["removed"])
    gc.collect()
    torch.cuda.empty_cache()
    config = json.loads((base / "config.json").read_text())
    config["intermediate_size"] = study["width"]
    state = read_weights(base)
    for i, ids in enumerate(removed):
        apply_layer(state, i, {"removed": ids, "folds": []})
    count = sum(weight.numel() for weight in state.values())
    if count != study["parameters"]:
        raise ValueError("Changed physical FFN parameter budget")
    digest = write_student(state, config, base, output)
    dump(output / "mapping.json", {
        "mode": MODE, "parameters": count, "original_parameters": study["teacher_parameters"],
        "plan_sha256": sha256(path), "base_model_sha256": base_map["model_sha256"],
        "reference_A_sha256": sha256(ref / "mapping.json"), "model_sha256": digest,
        "removed": removed, "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
    })
    print(f"{MODE}: {count} parameters, sha256={digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("step", choices=("export", "score"))
    args = parser.parse_args()
    if args.step == "export":
        export(args.plan, args.device)
    else:
        evaluate(args.plan, MODE, args.device)
