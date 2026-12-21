"""Physically narrow OLMo 3 32B FFNs above a fixed verified GQA snapshot."""

import argparse
import fcntl
import gc
import json
from collections import defaultdict
from pathlib import Path

import torch
from accelerate import dispatch_model, init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from long_book_nll import collect
from safetensors.torch import load_file, save_file
from score_olmo32b_gqa_frontier import compare
from score_olmo32b_gqa_frontier import plan as reference_plan
from score_sharded_olmo_qk import (
    PROTOCOL,
    TASKS,
    TensorShards,
    completed,
    generate,
    source_index,
    verify_payload,
)
from score_sharded_olmo_qk_holdout import prepare
from tokenizers import Tokenizer
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from drydistill import olmo_rope
from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.query_compact import install_compact_projections, validate_compact_gains

PROJECT = Path(__file__).resolve().parents[1]
FFN_NAMES = ("gate", "up", "down")


def load_variable_sharded(source, devices, split_at, overlay):
    """Strict two-device loading with physical per-layer SwiGLU widths."""
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    desc = json.loads((overlay / "overlay.json").read_text())
    widths = desc["ffn_widths"]
    index = source_index(source)
    replacements = desc["replacement_index"]
    if (
        cfg.model_type != "olmo3"
        or cfg.tie_word_embeddings
        or not 0 < split_at < cfg.num_hidden_layers
        or len(widths) != cfg.num_hidden_layers
        or any(not 0 < w <= cfg.intermediate_size for w in widths)
        or not replacements.keys() <= index.keys()
        or desc["source_sha256"] != sha256(source / "source.json")
    ):
        raise ValueError("Invalid original source or variable-width OLMo overlay")
    for path, digest in desc["sha256"].items():
        if sha256(overlay / path) != digest:
            raise ValueError(f"Changed physical overlay shard {path}")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        install_compact_projections(model, desc["projections"])
        for layer, width in zip(model.model.layers, widths, strict=True):
            if width != cfg.intermediate_size:
                hidden = cfg.hidden_size
                layer.mlp.gate_proj = nn.Linear(
                    hidden, width, bias=False, device="meta", dtype=torch.bfloat16
                )
                layer.mlp.up_proj = nn.Linear(hidden, width, bias=False, device="meta", dtype=torch.bfloat16)
                layer.mlp.down_proj = nn.Linear(
                    width, hidden, bias=False, device="meta", dtype=torch.bfloat16
                )
                layer.mlp.intermediate_size = width
    expected = dict(model.named_parameters())
    if expected.keys() != index.keys():
        raise ValueError("Source index and physical model parameters differ")
    primary, secondary = devices
    device_map = {
        "model.embed_tokens": primary,
        "model.norm": primary,
        "model.rotary_emb": primary,
        "lm_head": primary,
    }
    device_map.update(
        {f"model.layers.{i}": primary if i < split_at else secondary for i in range(cfg.num_hidden_layers)}
    )
    by_shard = defaultdict(list)
    for name, shard in index.items():
        by_shard[shard].append(name)
    with TensorShards(source, index) as teacher, TensorShards(overlay, replacements) as student:
        for shard, names in sorted(by_shard.items()):
            teacher.handle(shard)
            for name in names:
                tensor = (student if name in replacements else teacher).weight(name)
                parts = name.split(".")
                device = device_map[".".join(parts[:3] if parts[:2] == ["model", "layers"] else parts[:-1])]
                if tensor.dtype != torch.bfloat16 or tensor.shape != expected[name].shape:
                    raise ValueError(f"Unexpected shape or dtype of {name}: {tensor.shape} {tensor.dtype}")
                set_module_tensor_to_device(model, name, device, value=tensor, dtype=torch.bfloat16)
            print("Loaded variable-width 32B shard", shard, flush=True)
    rotary = model.model.rotary_emb.to(primary)
    frequencies = [buf for name, buf in rotary.named_buffers(recurse=False) if name.endswith("inv_freq")]
    if not frequencies or any(buf.dtype != torch.float32 for buf in frequencies):
        raise ValueError("RoPE frequencies must remain FP32")
    if any(parameter.dtype != torch.bfloat16 for parameter in model.parameters()):
        raise ValueError("Layer width installation changed the checkpoint precision")
    validate_compact_gains(model, desc["projections"])
    if (source / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(source, local_files_only=True)
    return dispatch_model(model.eval(), device_map, main_device=primary, skip_keys=["past_key_values"])


def freeze(args):
    base = json.loads(args.base_result.read_text())["holdout"]
    profile = json.loads(args.profile.read_text())
    plan = reference_plan(args)
    if (
        not base["all_cohorts_pass"]
        or sha256(args.base_overlay) != base["overlay_sha256"]
        or profile["base_overlay_sha256"] != base["overlay_sha256"]
        or profile["base_result_sha256"] != sha256(args.base_result)
        or profile["source_sha256"] != plan["source_files"]["source.json"]
        or profile["original_32b_freeze_sha256"] != plan["original_development_freeze_sha256"]
        or profile["mask_sha256"] != sha256(args.mask)
    ):
        raise ValueError("The FFN masks must match the verified Q/K anchor and original 32B inputs")
    plan["modes"] = {
        "ffn_transport320": {
            "mask_sha256": sha256(args.mask),
            "profile_sha256": sha256(args.profile),
            "verified_base_overlay_sha256": base["overlay_sha256"],
            "verified_base_result_sha256": sha256(args.base_result),
            "physical_parameters": profile["expected_parameters"],
        }
    }
    plan["code_sha256"].update(
        {
            name: sha256(PROJECT / name)
            for name in (
                "scripts/score_olmo32b_ffn.py",
                "scripts/olmo32b_ffn_profiles.py",
                "scripts/query_layered_ffn_frontier.py",
                "scripts/query_layered_frontier.py",
                "src/drydistill/weight_moments.py",
                "src/drydistill/width_search.py",
            )
        }
    )
    plan["decision"] = (
        "Fixed FFN student enters original frozen development. Both document-paired 95% PPL ratio upper bounds "
        "must be at most 1.02. Only then may the candidate enter the three original frozen 2K/8K cohorts."
    )
    return plan


@torch.inference_mode()
def export(args, plan, output):
    output.mkdir(parents=True, exist_ok=True)
    mask = load_file(args.mask)["remove"]
    cfg = json.loads((args.source / "config.json").read_text())
    if mask.dtype != torch.bool or mask.shape != (cfg["num_hidden_layers"], cfg["intermediate_size"]):
        raise ValueError("Invalid 32B FFN mask")
    base = json.loads(args.base_overlay.read_text())
    widths = (~mask).sum(1).tolist()
    profile = json.loads(args.profile.read_text())
    if widths != [row["width"] for row in profile["layers"]]:
        raise ValueError("Physical widths and fixed FFN influence profile differ")
    replacements, hashes = {}, {}
    paths = args.base_overlay.parent
    saved = 0
    qk_reused = 0
    anchor_by_shard = defaultdict(list)
    for name, shard in base["replacement_index"].items():
        anchor_by_shard[shard].append(name)
    with (
        TensorShards(args.source, source_index(args.source)) as source,
        TensorShards(paths, base["replacement_index"]) as anchor,
    ):
        for i, width in enumerate(widths):
            shard = f"layer-{i + 1:02d}.safetensors"
            if sha256(paths / shard) != base["sha256"][shard]:
                raise ValueError(f"Verified Q/K anchor changed: {shard}")
            members = {name: anchor.weight(name) for name in anchor_by_shard[shard]}
            qk_reused += len(members)
            if width != cfg["intermediate_size"]:
                keep = ~mask[i]
                for side in FFN_NAMES:
                    name = f"model.layers.{i}.mlp.{side}_proj.weight"
                    teacher = source.weight(name)
                    physical = teacher[:, keep] if side == "down" else teacher[keep]
                    members[name] = physical.contiguous()
                    saved += teacher.numel() - physical.numel()
            temporary = output / f"{shard}.partial"
            save_file(members, temporary, metadata={"format": "pt"})
            temporary.replace(output / shard)
            hashes[shard] = sha256(output / shard)
            replacements.update({name: shard for name in members})
            print("Exported genuine 32B FFN width", i + 1, width, flush=True)
    count = plan["source_parameters"] - base["saved_parameters"] - saved
    if count != profile["expected_parameters"] or qk_reused != len(base["replacement_index"]):
        raise ValueError("Variable-width export did not preserve the exact tensor and parameter counts")
    save(
        output / "overlay.json",
        {
            "source_sha256": sha256(args.source / "source.json"),
            "projections": base["projections"],
            "replacement_index": replacements,
            "sha256": hashes,
            "saved_parameters": base["saved_parameters"] + saved,
            "added_ffn_parameters_removed": saved,
            "qk_payloads_reused": qk_reused,
            "ffn_widths": widths,
            "base_overlay_sha256": sha256(args.base_overlay),
            "mask_sha256": sha256(args.mask),
        },
    )


def score_cohorts(model, tokenizer, args, plan, stage, batches):
    path = args.output / stage
    path.mkdir(exist_ok=True)
    teacher = (args.development if stage == "development" else args.holdout) / "teacher"
    results = {}
    for name, (context, spec) in batches.items():
        rows = path / f"{name}.jsonl"
        if not completed(rows):
            device = model.get_input_embeddings().weight.device
            chunk = spec["logits_chunk"]
            score = (
                collect(model, context, chunk, device)
                if spec.get("long")
                else score_task(model, context, chunk, True)
            )
            save(rows, score, lines=True)
            save(rows.with_suffix(".sha256"), {"sha256": sha256(rows)})
        result = compare(teacher / rows.name, rows)
        result["pass_at_2pct"] = result["paired_ratio_95ci"][1] <= plan["upper_ratio"]
        results[name] = result
        print("ffn_transport320", stage, name, result, flush=True)
    summary = {"cohorts": results, "all_cohorts_pass": all(row["pass_at_2pct"] for row in results.values())}
    if stage == "development":
        output = path / "generation.json"
        if not output.exists():
            save(output, generate(model, tokenizer))
        actual = json.loads(output.read_text())
        reference = json.loads((teacher / output.name).read_text())
        for before, after in zip(reference, actual, strict=True):
            if (before["id"], before["prefix_token_ids"]) != (after["id"], after["prefix_token_ids"]):
                raise ValueError("The fixed original generation prompts changed")
        summary["greedy"] = [
            {"id": a["id"], "exact": a["generated_token_ids"] == b["generated_token_ids"]}
            for a, b in zip(reference, actual, strict=True)
        ]
    save(path / "summary.json", summary)
    return summary


@torch.inference_mode()
def run(args, plan):
    verify_payload(args.source, plan["source_weights"])
    overlay = args.output / "overlay"
    receipt = overlay / "overlay.json"
    if not receipt.exists():
        export(args, plan, overlay)
    desc = json.loads(receipt.read_text())
    if desc["base_overlay_sha256"] != sha256(args.base_overlay) or desc["mask_sha256"] != sha256(args.mask):
        raise ValueError("Existing candidate differs from the frozen FFN masks or Q/K anchor")
    model = load_variable_sharded(args.source, plan["devices"], plan["split_at"], overlay)
    count = sum(p.numel() for p in model.parameters())
    if count != plan["modes"]["ffn_transport320"]["physical_parameters"]:
        raise ValueError("The loaded candidate has an unexpected count of physical parameters")
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    development = {
        task: (task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
        for task, folder in TASKS.items()
    }
    with olmo_rope.olmo_layer_rope(model):
        dev = score_cohorts(model, tokenizer, args, plan, "development", development)
        save(
            args.output / "admission.json",
            {"eligible_for_holdout": dev["all_cohorts_pass"], "development": dev},
        )
        final = None
        if dev["all_cohorts_pass"]:
            held = {label: (prepare(spec, tokenizer), spec) for label, spec in plan["holdout"].items()}
            final = score_cohorts(model, tokenizer, args, plan, "holdout", held)
    save(
        args.output / "summary.json",
        {
            "parameters": count,
            "removed_parameters": plan["source_parameters"] - count,
            "overlay_sha256": sha256(receipt),
            "freeze_sha256": sha256(args.output / "freeze.json"),
            "development": dev,
            "holdout": final,
        },
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-result", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "freeze.json"
    with (args.output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(args)
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("FFN construction or frozen scorer inputs changed")
        if not path.exists():
            save(path, plan)
        if not args.freeze_only:
            run(args, plan)
