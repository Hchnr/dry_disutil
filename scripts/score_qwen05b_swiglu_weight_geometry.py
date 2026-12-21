"""Test a scale-invariant weight-only SwiGLU factorization at the same budget."""

import argparse
import fcntl
import json
import shutil
from pathlib import Path

import score_qwen05b_shared_swiglu as previous
import torch
from compression_nll import load_checkpoint
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.qwen_ffn_shared_factors import load_shared_factor_qwen, symmetric_basis
from drydistill.single_export import common_state

REPORT = previous.REPORT / "weight_geometry"
WORK = previous.WORK / "weight_geometry"


def moment_grams(gate, up, down, scale):
    g, u = gate * scale, up * scale
    down_energy = down.square().sum(0)
    gate_variance, up_variance = g.square().sum(1), u.square().sum(1)
    covariance = (g * u).sum(1)
    input_gram = (g.T @ (g * (up_variance * down_energy)[:, None])
                  + u.T @ (u * (gate_variance * down_energy)[:, None]))
    channel_energy = gate_variance * up_variance + 2 * covariance.square()
    output_gram = (down * channel_energy) @ down.T
    return input_gram, output_gram


def relative_change(now, old):
    return float((now - old).norm() / old.norm().clamp_min(1e-20))


@torch.inference_mode()
def run(device):
    old_lock = previous.REPORT / "protocol.json"
    root = json.loads(old_lock.read_text())
    if previous.input_files(previous.SOURCE) != root["artifacts"]["teacher"]:
        raise ValueError("The frozen source teacher changed")
    prior = previous.REPORT / "result.json"
    provenance = {
        "code_sha256": sha256(Path(__file__)), "parent_protocol_sha256": sha256(old_lock),
        "prior_results_sha256": sha256(prior), "shape": previous.RANKS,
        "calibration": {"tokens": 0, "model_forwards": 0, "backward_steps": 0},
        "derivation": "Approximate SwiGLU by the leading bilinear term using a unit spherical input in "
                      "pre-RMS-gain coordinates. Directional input scores retain both diagonal gate/up "
                      "product terms; output scores include the Gaussian gate/up covariance square. "
                      "Learned RMS gain is the only coordinate scaling. Use the same 672 ranks.",
        "negative_control": "Deterministically rescale each up row and inverse-scale the paired down "
                            "column by powers of two. Compare Frobenius change to vanilla Grams.",
        "development_only": "This analytical follow-up reuses both frozen development sets and requires "
                            "an independent test to establish generalization.",
    }
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and json.loads(lock.read_text()) != provenance:
        raise ValueError("The weight geometry protocol changed")
    if not lock.exists():
        save(lock, provenance)
    teacher = load_checkpoint(previous.SOURCE, device)
    state = common_state(teacher)
    transformations = []
    for i, layer in enumerate(teacher.model.layers):
        gate = layer.mlp.gate_proj.weight.float()
        up = layer.mlp.up_proj.weight.float()
        down = layer.mlp.down_proj.weight.float()
        scale = layer.post_attention_layernorm.weight.float().abs()
        # This lower bound stabilizes transformation back to the original coordinates.
        scale = scale.clamp_min(scale.median() * 0.02)
        gi, go = moment_grams(gate, up, down, scale)
        g = symmetric_basis(gi, previous.RANKS["input_rank"])
        q = symmetric_basis(go, previous.RANKS["output_rank"])
        basis = scale[:, None] * g
        prefix = f"model.layers.{i}.mlp."
        pieces = {
            "input_factor.weight": g.T / scale[None],
            "gate_proj.weight": gate @ basis,
            "up_proj.weight": up @ basis,
            "output_factor.weight": q.T @ down,
            "down_proj.weight": q,
        }
        state.update({prefix + name: t.bfloat16().cpu().contiguous() for name, t in pieces.items()})
        powers = (torch.arange(len(up), device=device) * 7 + i) % 9 - 4
        c = torch.exp2(powers.float())
        scaled_up, scaled_down = up * c[:, None], down / c
        changed_i, changed_o = moment_grams(gate, scaled_up, scaled_down, scale)
        transformations.append({
            "layer": i + 1,
            "relative_input_moment_change": relative_change(changed_i, gi),
            "relative_output_moment_change": relative_change(changed_o, go),
            "relative_plain_input_gram_change": relative_change(gate.T @ gate + scaled_up.T @ scaled_up,
                                                              gate.T @ gate + up.T @ up),
            "relative_plain_output_gram_change": relative_change(scaled_down @ scaled_down.T, down @ down.T),
        })
    params = sum(x.numel() for x in state.values())
    if params != previous.TARGET:
        raise ValueError("The physical parameter budget changed")
    config = json.loads((previous.SOURCE / "config.json").read_text())
    config["shared_swiglu_factors"] = previous.RANKS
    save(WORK / "config.json", config)
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt"):
        shutil.copyfile(previous.SOURCE / name, WORK / name)
    weight_file = WORK / "model.safetensors"
    save_file(state, weight_file, metadata={"format": "pt"})
    receipt = {"parameters": params, "sha256": sha256(weight_file), "protocol_sha256": sha256(lock)}
    save(WORK / "mapping.json", receipt)
    save(REPORT / "gram_invariance.json", {"per_layer": transformations, "export": receipt})
    del state, teacher
    model = load_shared_factor_qwen(WORK, device)
    if sum(p.numel() for p in model.parameters()) != params:
        raise ValueError("Reload changed the number of parameters")
    tokenizer = Tokenizer.from_file(str(previous.SOURCE / "tokenizer.json"))
    settings = root["score"]
    scores = {}
    for folder, task, limit in previous.SCORING:
        prepared = task_inputs(Path(folder), task, tokenizer, {"context_length": settings["context"]}, settings, limit)
        rows = score_task(model, prepared, settings["logits_chunk"], settings["fused"])
        save(REPORT / f"{task}.json", rows)
        scores[task] = {}
        for control in ("teacher", "weights", "old_variable_kl"):
            original = json.loads((previous.REPORT / f"{task}_{control}.json").read_text())
            scores[task][control] = previous.paired(rows, original, settings)
        print(task, scores[task], flush=True)
    save(REPORT / "result.json", {"protocol_sha256": sha256(lock), "paired": scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    with (previous.WORK.parent / f"cuda{args.device}.lease").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)
