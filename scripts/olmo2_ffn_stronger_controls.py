"""Compare gauge-balanced norms and isotropic moments against the full FFN moments."""

import argparse
import gc
import json
import shutil
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import torch
from olmo2_ffn_ablation import setup
from olmo2_ffn_gaussian_fold import apply_layer
from olmo2_plane_validation import load_checkpoint, score
from query_layered_frontier import write_student
from report_query_frontier import audit_checkpoint, relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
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


def balanced_score(gate, up, down):
    return gate.square().sum(1) + 2 * up.norm(dim=1) * down.norm(dim=0)


def reference(path):
    plan = json.loads(path.read_text())
    old = Path(plan["reference_ablation"])
    if sha256(old) != plan["reference_ablation_sha256"]:
        raise ValueError("Changed the original matched ablation")
    _, study, base, _ = setup(old)
    ref = base.parent / "ffn_moment_nofold"
    reference_map = json.loads((ref / "mapping.json").read_text())
    if reference_map["plan_sha256"] != plan["reference_ablation_sha256"]:
        raise ValueError("Changed reference A")
    return plan, study, base, ref, reference_map


def masks_isotropic(study, device, full_masks):
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(Path(study["teacher"]), device)
    count = study["removed_per_layer"]
    nodes, weights = quadrature(device, order=study["marginal_order"])
    residual = embedding_gaussian(net.model.embed_tokens.weight)
    eye = torch.eye(len(residual.mean), device=device)
    selected = []
    for i, layer in enumerate(net.model.layers):
        inputs = add_attention(residual, layer, True, self_mass=study["attention_self_mass"],
                               other_tokens=study["attention_neighbors"])
        gate, up, down = (p.weight.float() for p in
                          (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        full = swiglu_moments(gate, up, inputs, nodes, weights)
        metric, residual = ff_metric_and_residual(inputs, inputs, gate, up, down, full, None,
                                                  layer.post_feedforward_layernorm)
        full_ids = (full.second * metric).clamp_min(0).argsort(stable=True)[:count].tolist()
        if set(full_ids) != set(full_masks[i]):
            raise ValueError(f"Full Gaussian mask did not reproduce reference A at layer {i + 1}")
        total_energy_per_axis = (inputs.covariance.diagonal().sum() + inputs.mean.square().sum()) / len(inputs.mean)
        iso = Gaussian(torch.zeros_like(inputs.mean), eye * total_energy_per_axis)
        proxy = swiglu_moments(gate, up, iso, nodes, weights).second * metric
        if not torch.isfinite(proxy).all():
            raise ValueError(f"Nonfinite isotropic score at layer {i + 1}")
        ids = proxy.argsort(stable=True)[:count].tolist()
        selected.append(ids)
        print(f"layer={i + 1:02} reference_overlap={len(set(ids) & set(full_ids))}", flush=True)
    return selected


@torch.inference_mode()
def export(path, mode, device):
    plan, study, base, ref, mapping = reference(path)
    if mode not in plan["controls"]:
        raise ValueError("Unknown control")
    target = base.parent / mode
    if target.exists():
        raise ValueError(f"Use a new output directory: {target}")
    original = json.loads((base / "mapping.json").read_text())
    with (base / "model.safetensors").open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != original["model_sha256"]:
            raise ValueError("Changed physical source weights")
    config = json.loads((base / "config.json").read_text())
    config["intermediate_size"] = study["width"]
    if mode == "ffn_isotropic_nofold":
        removed = masks_isotropic(study, device, mapping["removed"])
        gc.collect()
        torch.cuda.empty_cache()
    state = read_weights(base)
    if mode == "ffn_balanced_nofold":
        removed = []
        for i in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{i}.mlp."
            weights = (state[prefix + p + "_proj.weight"] for p in ("gate", "up", "down"))
            priority = balanced_score(*weights)
            removed.append(priority.argsort(stable=True)[:study["removed_per_layer"]].tolist())
    for i, ids in enumerate(removed):
        apply_layer(state, i, {"removed": ids, "folds": []})
    count = sum(value.numel() for value in state.values())
    if count != study["parameters"]:
        raise ValueError("Changed physical parameter budget")
    digest = write_student(state, config, base, target)
    dump(target / "mapping.json", {
        "mode": mode, "parameters": count, "original_parameters": study["teacher_parameters"],
        "plan_sha256": sha256(path), "base_model_sha256": original["model_sha256"],
        "reference_A_sha256": sha256(ref / "mapping.json"), "model_sha256": digest,
        "removed": removed, "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
    })
    print(f"{mode}: {count} parameters, sha256={digest}", flush=True)


def evaluate(path, mode, device):
    plan, study, base, ref, full_mapping = reference(path)
    teacher, candidate = Path(study["teacher"]), base.parent / mode
    archive, results = (Path(plan[key]) for key in ("reference_results", "results"))
    mapping = json.loads((candidate / "mapping.json").read_text())
    with (candidate / "model.safetensors").open("rb") as file:
        physical_digest = file_digest(file, "sha256").hexdigest()
    if (mapping["plan_sha256"] != sha256(path) or mapping["model_sha256"] != physical_digest
        or mapping["reference_A_sha256"] != sha256(ref / "mapping.json")
        or sha256(candidate / "config.json") != sha256(ref / "config.json")
        or audit_checkpoint(candidate, mapping) != study["width"]):
        raise ValueError("Invalid physical export or reference")
    receipt = {str(file): sha256(file) for file in (path, Path(__file__).resolve(), candidate / "mapping.json")}
    receipt[str(candidate / "model.safetensors")] = physical_digest
    for task, source in study["development"].items():
        input_path = Path(source["data"]) / f"{task}.jsonl"
        if sha256(input_path) != source["sha256"]:
            raise ValueError("Changed corpus")
        receipt[str(input_path)] = source["sha256"]
        for alias in ("teacher", ref.name):
            previous = archive / task / alias
            read_run(previous)
            target = results / mode / task / alias
            target.mkdir(parents=True, exist_ok=True)
            for name in ("collected.json", f"{task}.jsonl"):
                source_file = previous / name
                receipt[str(source_file)] = sha256(source_file)
                shutil.copyfile(source_file, target / name)
    marker = path.parent / f"{mode}_predevelopment.json"
    if marker.exists() and json.loads(marker.read_text()) != receipt:
        raise ValueError("Changed predevelopment inputs")
    dump(marker, receipt)
    pairs, documents = [], []
    for task, source in study["development"].items():
        output = results / mode / task
        score(SimpleNamespace(teacher=teacher, students=[ref, candidate], device=device, output=output,
                              data=Path(source["data"]), task=task))
        obs = {alias: read_run(output / alias) for alias in ("teacher", ref.name, mode)}
        if obs[mode][0]["parameters"] != study["parameters"] or obs[ref.name][0]["parameters"] != study["parameters"]:
            raise ValueError("Native scorer reports a different physical budget")
        ids = lambda alias: [(row["id"], row["tokens"]) for row in obs[alias][1][task]]
        if ids("teacher") != ids(mode) or ids("teacher") != ids(ref.name):
            raise ValueError("Unpaired documents")
        for alias in ("teacher", ref.name):
            ppl, delta, low, high = relative(obs[mode][1][task], obs[alias][1][task])
            pairs.append({"task": task, "model": mode, "reference": alias, "ppl": ppl,
                          "change_percent": delta, "lower": low, "upper": high})
        for teacher_row, prior, student in zip(*(obs[alias][1][task] for alias in ("teacher", ref.name, mode)), strict=True):
            documents.append({"task": task, "id": teacher_row["id"], "tokens": teacher_row["tokens"],
                              "teacher_nll": teacher_row["nll"], "reference_A_nll": prior["nll"],
                              "candidate_nll": student["nll"]})
    save(path.parent / f"{mode}_paired.csv", pairs)
    save(path.parent / f"{mode}_per_document.csv", documents)
    save(path.parent / f"{mode}_mask_overlap.csv", [
        {"layer": i + 1, "overlap_with_A": len(set(a) & set(b)), "removed_per_layer": len(a)}
        for i, (a, b) in enumerate(zip(full_mapping["removed"], mapping["removed"], strict=True))
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--mode", choices=("ffn_balanced_nofold", "ffn_isotropic_nofold"), required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("step", choices=("export", "score"))
    args = parser.parse_args()
    (export if args.step == "export" else evaluate)(args.plan, args.mode, args.device)
