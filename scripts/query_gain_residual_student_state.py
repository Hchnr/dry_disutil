"""Fit existing Q gains on hidden states propagated by the frozen physical student."""

import argparse
import json
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_gain_residual_fit import ALIAS, fit_scales, layer_measure
from query_layered_frontier import write_student
from query_projected_plane_gram import verified_corpus
from safetensors.torch import safe_open

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump, load


def qk(block):
    attn = block.self_attn
    return attn.q_proj, attn.k_proj, attn.q_norm, attn.k_norm


def capture_student(model, ids, dense, plan, repaired=None):
    measurements, hooks = [], []
    begin = len(ids) - plan["tail_queries"]
    try:
        for index, block in enumerate(model.model.layers):
            compact = qk(block)
            state = {}

            def capture_value(_module, _args, values, *, layer_state=state):
                layer_state["v"] = values

            def measure(_module, _args, kwargs, _output, *, layer=block, i=index, modules=compact, layer_state=state):
                hidden = kwargs["hidden_states"]
                query_proj, key_proj, query_norm, key_norm = dense[i]
                layer_state["q"] = query_norm(query_proj(hidden))
                layer_state["k"] = key_norm(key_proj(hidden))
                scaled = None if repaired is None else repaired[i]
                value = layer_measure(layer, layer_state, hidden, kwargs["position_embeddings"], modules, begin,
                                      plan["query_chunk"], scaled)
                if i != len(measurements):
                    raise ValueError("The physical layers were not measured in execution order")
                measurements.append(value)
                layer_state.clear()

            hooks.extend([block.self_attn.v_proj.register_forward_hook(capture_value),
                          block.self_attn.register_forward_hook(measure, with_kwargs=True)])
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(measurements)


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    teacher_path, anchor, result = map(Path, (plan["teacher"], plan["anchor"], plan["artifact"]))
    if result.exists():
        raise ValueError("Use an unoccupied export path")
    for path, field in ((teacher_path / "config.json", "teacher_config_sha256"),
                        (anchor / "config.json", "anchor_config_sha256"),
                        (anchor / "mapping.json", "anchor_mapping_sha256"),
                        (anchor / "model.safetensors", "anchor_model_sha256"),
                        (Path("reports/query_compact/gain_residual_fit/plan.json"), "frozen_dense_state_plan_sha256"),
                        (Path(__file__).with_name("query_gain_residual_fit.py"), "frozen_fit_source_sha256")):
        if sha256(path) != plan[field]:
            raise ValueError(f"Frozen model or scoring input changed: {path}")
    teacher, tokenizer = load("source", {"models": {"source": {"path": str(teacher_path)}}}, args.device)
    dense = [qk(block) for block in teacher.model.layers]
    del teacher
    torch.cuda.empty_cache()
    student = load_checkpoint(anchor, args.device)
    torch.set_float32_matmul_precision("highest")
    docs = dict(verified_corpus(Path(plan["training_corpus"]), tokenizer, plan))
    start = time.monotonic()
    observed, fit_mass = [], []
    for name in plan["fit_documents"]:
        measured = capture_student(student, docs[name], dense, plan)
        mass = measured[..., -1, -1].sum()
        if not torch.isfinite(measured).all() or mass <= 0:
            raise ValueError(f"Invalid repair statistics on {name}")
        observed.append(measured / mass)
        fit_mass.append(float(mass))
        print(f"Propagated {name} through the physical student, residual {float(mass):.8g}", flush=True)
    factors = fit_scales(torch.stack(observed).mean(0), plan["ridge"], plan["radius"])
    original_gains = [block.self_attn.q_norm.weight.detach() for block in student.model.layers]
    repaired = []
    for original, factor in zip(original_gains, factors, strict=True):
        scale = torch.cat((factor, factor), dim=-1).flatten().to(original.device, torch.float32)
        repaired.append((original.float() * scale).to(original.dtype))
    validation = capture_student(student, docs[plan["internal_validation_document"]], dense, plan, repaired)
    before, after = validation.sum(0).tolist()
    if not torch.isfinite(validation).all() or before <= 0:
        raise ValueError("Invalid deployment-state replay statistics")
    eligible = after <= before * (1 - plan["minimum_internal_replay_reduction"])
    changed = [int((old != new).sum()) for old, new in zip(original_gains, repaired, strict=True)]
    ratio = torch.cat([(new[old != 0].float() / old[old != 0].float()).cpu()
                       for old, new in zip(original_gains, repaired, strict=True)])
    metadata = {"plan_sha256": sha256(args.plan), "calibration_tokens": plan["length"] * len(docs), "teacher_forwards": 0,
                "student_full_forwards": len(docs), "dense_local_qk_projection_passes": len(docs), "backward_steps": 0,
                "optimizer_steps": 0, "fit_tokens": plan["length"] * len(observed), "fit_masses": fit_mass,
                "internal_validation_loss_before_after": [before, after], "internal_by_layer": validation.tolist(),
                "advance_to_dev": eligible, "fit_seconds": time.monotonic() - start, "changed_gain_coordinates_per_layer": changed,
                "rounded_multiplier_min_max": [float(ratio.min()), float(ratio.max())],
                "scale_quantiles": torch.quantile(factors.flatten(), torch.tensor([0., .1, .5, .9, 1.], dtype=factors.dtype)).tolist()}
    result.mkdir(parents=True, exist_ok=False)
    dump(result / "replay.json", metadata)
    print("REPLAY", before, after, "advance", eligible, "time", metadata["fit_seconds"], flush=True)
    if not eligible:
        return
    del dense, student, original_gains
    torch.cuda.empty_cache()
    state = read_weights(anchor)
    edits = set()
    for i, gain in enumerate(repaired):
        key = f"model.layers.{i}.self_attn.q_norm.weight"
        new = gain.cpu()
        if not torch.equal(state[key] == 0, new == 0):
            raise ValueError("The correction restored a pruned coordinate")
        state[key] = new
        edits.add(key)
    config = json.loads((anchor / "config.json").read_text())
    output = result / ALIAS
    digest = write_student(state, config, teacher_path, output)
    params = sum(tensor.numel() for tensor in state.values())
    with safe_open(anchor / "model.safetensors", framework="pt", device="cpu") as old, safe_open(
        output / "model.safetensors", framework="pt", device="cpu"
    ) as new:
        keys = old.keys()
        if keys != new.keys() or not all(
            torch.equal(old.get_tensor(key).view(torch.uint8), new.get_tensor(key).view(torch.uint8))
            for key in keys if key not in edits
        ):
            raise ValueError("The correction changed non-Q-gain weights")
    dump(output / "mapping.json", {**metadata, "model_sha256": digest, "parameters": params,
         "anchor_model_sha256": plan["anchor_model_sha256"], "modified_q_norm_tensors": len(edits)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/gain_residual_student_state/plan.json"))
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args())
