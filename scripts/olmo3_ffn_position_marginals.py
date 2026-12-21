"""Allocate OLMo 3 FFN cuts with separate first-position and body marginal priors."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo2_ffn_diagonal_propagation import (
    attention_marginals,
    embedding_marginals,
    ffn_marginals,
    swiglu_marginals,
)
from olmo2_ffn_gaussian_fold import apply_layer
from query_layered_ffn_frontier import budgets
from query_layered_frontier import write_student
from report_query_frontier import relative, save
from report_query_layered_ffn_holdout import checked_scores
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import quadrature

REPORT = Path("reports/query_compact/olmo3_position_marginals")
REFERENCES = ("first_body", "body")


def moment_rank(first, body):
    # Equalize each regime's total layer mass while retaining the body's scale across layers.
    first = first * (body.sum() / first.sum().clamp_min(1e-30))
    joint = torch.maximum(body, first)
    return joint, first


def choose_masks(body_scores, first_scores, mean_cut):
    """Choose a common layer budget and two within-layer removal sets."""
    priorities = [moment_rank(first, body) for first, body in zip(first_scores, body_scores, strict=True)]
    order = [score.argsort(stable=True) for score, _ in priorities]
    costs = [torch.cat((score.new_zeros(1), score[indices].cumsum(0)))
             for (score, _), indices in zip(priorities, order, strict=True)]
    cuts = budgets(costs, mean_cut)
    layers = []
    for body, (_, scaled_first), ids, size in zip(body_scores, priorities, order, cuts, strict=True):
        selected = {"first_body": ids[:size], "body": body.argsort(stable=True)[:size]}
        layers.append({"removed": {name: choice.tolist() for name, choice in selected.items()},
                       "cut": size,
                       "first_risk": {name: float(scaled_first[choice].sum()) for name, choice in selected.items()},
                       "body_risk": {name: float(body[choice].sum()) for name, choice in selected.items()}})
    return layers


def measure(teacher, study, device):
    if (teacher.config.model_type != "olmo3" or teacher.config.intermediate_size != study["width"]
            or teacher.config.num_attention_heads != teacher.config.num_key_value_heads):
        raise ValueError("Expected the matching-head OLMo 3 teacher")
    nodes, weights = quadrature(device, order=study["quadrature"])
    seed = embedding_marginals(teacher.model.embed_tokens.weight, chunk=8192)
    body, first = seed, seed
    body_scores, first_scores = [], []
    for layer in teacher.model.layers:
        gate, up, down = (part.weight.float() for part in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        for source, self_mass, scores in ((body, study["body_self_mass"], body_scores), (first, 1, first_scores)):
            inputs = attention_marginals(source, layer, self_mass, study["body_neighbors"])
            moments = swiglu_marginals(gate, up, inputs, nodes, weights)
            metric, residual = ffn_marginals(inputs, gate, up, down, moments, layer.post_feedforward_layernorm)
            scores.append((moments.second * metric).clamp_min(0).cpu())
            if self_mass == 1:
                first = residual
            else:
                body = residual
    if not all(torch.isfinite(x).all() for x in (*body_scores, *first_scores)):
        raise FloatingPointError("Nonfinite weight prior")
    return choose_masks(body_scores, first_scores, study["mean_cut"])


def audit_output(source, target, layer_specs, variant):
    selected = {}
    for i, spec in enumerate(layer_specs):
        for name, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            selected[f"model.layers.{i}.mlp.{name}.weight"] = (axis, spec["removed"][variant])
    with (safe_open(source, framework="pt") as original, safe_open(target, framework="pt") as student):
        names = original.keys()
        if names != student.keys():
            raise ValueError("Unexpected tensor keys in the exported student")
        for name in names:
            before, after = original.get_tensor(name), student.get_tensor(name)
            if name in selected:
                axis, indices = selected[name]
                keep = torch.ones(before.shape[axis], dtype=torch.bool)
                keep[indices] = False
                before = before.index_select(axis, keep.nonzero().flatten())
            if not torch.equal(before.view(torch.uint8), after.view(torch.uint8)):
                raise ValueError(f"Unexpected changes to {variant}/{name}")
    return {"direct_ffn_slices": len(selected), "unchanged_tensors": len(names) - len(selected)}


def frozen_plan(path):
    study = json.loads(path.read_text())
    for name, digest in study["checksums"].items():
        if sha256(name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    return study


@torch.inference_mode()
def export(path, device):
    study = frozen_plan(path)
    teacher, anchor = (Path(study[key]) for key in ("teacher", "anchor"))
    anchor_file = anchor / "model.safetensors"
    models = {name: Path(study["candidates"][name]) for name in REFERENCES}
    if any(folder.exists() for folder in models.values()):
        raise ValueError("Use fresh output paths for the paired models")
    start = time.perf_counter()
    if sha256(anchor_file) != study["anchor_weights_sha256"]:
        raise ValueError("Anchor weights changed")
    torch.set_float32_matmul_precision("high")
    model = load_checkpoint(teacher, device)
    began = time.perf_counter()
    layers = measure(model, study, device)
    torch.cuda.synchronize(device)
    measured = time.perf_counter() - began
    del model
    gc.collect()
    torch.cuda.empty_cache()

    if sum(layer["cut"] for layer in layers) != study["layers"] * study["mean_cut"]:
        raise ValueError("Physical channel count disagrees with the predeclared budget")
    config = json.loads((anchor / "config.json").read_text())
    config["intermediate_sizes"] = [study["width"] - layer["cut"] for layer in layers]
    state = read_weights(anchor)
    artifacts = []
    for name, folder in models.items():
        sliced = dict(state)
        for i, row in enumerate(layers):
            apply_layer(sliced, i, {"removed": row["removed"][name], "folds": []})
        physical = sum(chunk.numel() for chunk in sliced.values())
        if physical != study["parameters"]:
            raise ValueError("Incorrect number of physical parameters")
        digest = write_student(sliced, config, teacher, folder)
        audit = audit_output(anchor_file, folder / "model.safetensors", layers, name)
        info = {"model_sha256": digest, "parameters": physical, "teacher_parameters": study["teacher_parameters"],
                "original_parameters": study["teacher_parameters"], "plan_sha256": sha256(path),
                "variant": name, "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
                "anchor_weights_sha256": study["anchor_weights_sha256"], "physical_audit": audit,
                "shared_ranking_seconds": measured}
        dump(folder / "mapping.json", info)
        artifacts.append({**info, "model": str(folder), "elapsed_seconds": time.perf_counter() - start})
        del sliced
        print(name, physical, digest, flush=True)
    dump(path.parent / "construction.json", {"artifacts": artifacts, "layers": layers})


def summarize(path, stage, data):
    study = frozen_plan(path)
    records = json.loads((path.parent / "construction.json").read_text())["artifacts"]
    for artifact in records:
        folder = Path(artifact["model"])
        mapping = json.loads((folder / "mapping.json").read_text())
        if mapping["plan_sha256"] != sha256(path) or artifact["model_sha256"] != mapping["model_sha256"]:
            raise ValueError("Changed artifact mapping")
    protocol = json.loads(Path(study["validation_protocol"]).read_text())
    protocol["cohorts"] = protocol["cohorts"] if stage == "holdout" else study["development"]
    selections = REFERENCES if stage == "development" else ("first_body",)
    if any(sha256(Path(record["model"]) / "model.safetensors") != record["model_sha256"]
           for record in records if record["variant"] in selections):
        raise ValueError("The physical student changed before the report")
    if stage == "holdout" and not json.loads((path.parent / "development_decision.json").read_text())["admitted"]:
        raise ValueError("The new student did not satisfy independent holdout admission")
    protocol["models"] = {"teacher": study["teacher"], **{x: study["candidates"][x] for x in selections}}
    frozen = {}
    for spec in protocol["cohorts"].values():
        scorer = "src/drydistill/eval_score.py" if spec["context"] == 2048 else spec["script"]
        for name in (f"{spec['data']}/{spec['task']}.jsonl", scorer, "src/drydistill/olmo_rope.py"):
            frozen[name] = study["checksums"][name]
    for model in protocol["models"].values():
        for file in Path(model).iterdir():
            if file.name in ("tokenizer.json", "config.json", "source.json", "mapping.json"):
                name = str(file)
                frozen[name] = study["checksums"].get(name, sha256(file))
    frozen.update({record["model"] + "/model.safetensors": record["model_sha256"] for record in records})
    rows, per_document = [], []
    for role, spec in protocol["cohorts"].items():
        scores, counts = checked_scores(protocol, role, spec, data, frozen)
        contrasts = [(name, "teacher") for name in selections]
        if stage == "development":
            contrasts.append(("first_body", "body"))
        for name, reference in contrasts:
            ppl, change, lower, upper = relative(scores[name], scores[reference])
            rows.append({"cohort": role, "name": name, "reference": reference, "parameters": counts[name],
                         "ppl": ppl, "change_percent": change, "lower": lower, "upper": upper})
        per_document.extend({"cohort": role, "name": name, **row} for name, items in scores.items() for row in items)
    save(path.parent / f"{stage}.csv", rows)
    save(path.parent / f"{stage}_per_document.csv", per_document)
    admitted = all(row["upper"] <= 2 for row in rows if row["name"] == "first_body" and row["reference"] == "teacher")
    dump(path.parent / f"{stage}_decision.json", {"admitted": admitted, "plan_sha256": sha256(path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "development", "holdout"))
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.action == "export":
        export(args.plan, args.device)
    else:
        summarize(args.plan, args.action, args.data)
