"""Export and score bias-free OLMo 2 without changing the locked OLMo 3 loader."""

import argparse
import gc
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from compression_nll import summarize
from query_layered_frontier import write_student
from query_plane_frontier import allocate_planes, moment_energies, projection_names
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.query_compact import (
    PROJECTION_CONFIGS,
    CompactProjection,
    query_weights,
    read_weights,
    validate_compact_gains,
)


def olmo2_config(path):
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if cfg.model_type != "olmo2" or cfg.attention_bias or cfg.tie_word_embeddings:
        raise ValueError("Expected bias-free OLMo 2 with separate input and output embeddings")
    return cfg


def load_checkpoint(path, device):
    cfg = olmo2_config(path)
    plans = {role: getattr(cfg, field) for role, field in PROJECTION_CONFIGS.items() if hasattr(cfg, field)}
    if not plans:
        model, detail = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device},
            local_files_only=True, output_loading_info=True,
        )
        if any(detail.values()):
            raise ValueError(f"Unexpected teacher state at {path}")
        return model.eval()
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for role, layers in plans.items():
            for layer, plan in zip(model.model.layers, layers, strict=True):
                if plan is None:
                    continue
                field = f"{role}_proj"
                native = getattr(layer.self_attn, field)
                setattr(layer.self_attn, field, CompactProjection(native.in_features, native.out_features,
                                                                  plan["keep"], plan["rank"], device="meta",
                                                                  diagonal=plan["diagonal"]))
    state = {k: v.to(dtype=torch.bfloat16) for k, v in read_weights(path).items()}
    model.load_state_dict(state, strict=True, assign=True)
    validate_compact_gains(model, plans)
    return model.to(device=device).eval()


@torch.inference_mode()
def export(args):
    cfg = olmo2_config(args.teacher)
    if args.teacher.resolve() == args.output.resolve() or cfg.num_attention_heads != cfg.num_key_value_heads:
        raise ValueError("Use a distinct output and a matched-head teacher")
    metadata = json.loads((args.teacher / "config.json").read_text())
    if any(field in metadata for field in PROJECTION_CONFIGS.values()):
        raise ValueError("Read the full OLMo 2 teacher")
    state = read_weights(args.teacher)
    full_count = sum(value.numel() for value in state.values())
    prefixes = projection_names(cfg.num_hidden_layers)
    names = [f"{prefix}_norm.weight" for layer in prefixes for prefix in layer]
    gain = torch.stack([state[name].float() for name in names])
    if args.mode == "conservative":
        masks = (gain.abs() < 1e-6).view(cfg.num_hidden_layers, 2, -1)
        rank = 16
    else:
        reference_fraction = 365_748_224 / 7_298_011_136
        rank = 9
        net_removed_rows = round(reference_fraction * full_count / cfg.hidden_size)
        dims = (cfg.num_hidden_layers, 2, cfg.num_attention_heads, 2, -1)
        estimate, _ = moment_energies(args.teacher, args.device, mix=0.5, phase=0)
        masks, _, _, _ = allocate_planes(estimate.reshape(dims).double(), gain.reshape(dims).double(),
                                          net_removed_rows, rank, rms_guard=True)
        masks = masks.flatten(2)
    for field in PROJECTION_CONFIGS.values():
        metadata[field] = []
    for i, layer in enumerate(prefixes):
        for side, (role, prefix) in enumerate(zip(PROJECTION_CONFIGS, layer, strict=True)):
            key, gain_key = prefix + "_proj.weight", prefix + "_norm.weight"
            dropped = masks[i, side].to(args.device)
            plans = metadata[PROJECTION_CONFIGS[role]]
            if dropped.any():
                actual_rank = min(rank, int(dropped.sum()) - 1)
                q, g, ids = query_weights(state[key].to(args.device), state[gain_key].to(args.device),
                                          dropped, actual_rank, 20261218+i, diagonal=actual_rank > 0)
                state[key], state[gain_key] = q.cpu(), g.cpu()
                plans.append({"keep": ids.tolist(), "rank": actual_rank, "diagonal": actual_rank > 0})
            else:
                plans.append(None)
    count = sum(value.numel() for value in state.values())
    if count >= full_count or (args.mode == "moment" and full_count - count != net_removed_rows * cfg.hidden_size):
        raise ValueError("Unexpected independent parameter count")
    digest = write_student(state, metadata, args.teacher, args.output)
    save(args.output / "mapping.json", {
        "mode": args.mode, "teacher": str(args.teacher), "parameters": count, "original_parameters": full_count,
        "model_sha256": digest, "source_sha256": sha256(args.teacher / "source.json"),
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
    })


@torch.inference_mode()
def score(args):
    task = args.task
    corpus = json.loads((args.data / "manifest.json").read_text())[task]
    if sha256(args.data / f"{task}.jsonl") != corpus["sha256"]:
        raise ValueError("Changed source documents")
    tokenizer_path = args.teacher / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prepared = task_inputs(args.data, task, tokenizer, {"context_length": 2048}, {"tokens_per_batch": 16384}, None)
    models = [("teacher", args.teacher)] + [(p.name, p) for p in args.students]
    protocol = {"task": task, "context_length": 2048, "tokens_per_batch": 16384, "logits_chunk": 4096,
                "fused_cross_entropy": True, "precision": "bfloat16", "loader": sha256(__file__),
                "scorer": sha256("src/drydistill/eval_score.py")}
    if len({alias for alias, _ in models}) != len(models):
        raise ValueError("Use distinct model aliases")
    for alias, path in models:
        if sha256(path / "tokenizer.json") != sha256(tokenizer_path):
            raise ValueError("Teacher and students must use identical tokenizers")
        folder = args.output / alias
        folder.mkdir(parents=True, exist_ok=True)
        metadata = {"protocol": protocol, "tokenizer_sha256": sha256(tokenizer_path), "data": {task: corpus},
                    "limit": None,
                    "source": str(path), "config": sha256(path / "config.json"),
                    "weights_manifest": sha256(path / ("source.json" if alias == "teacher" else "mapping.json"))}
        marker = folder / "collected.json"
        if marker.exists():
            prior, _ = read_run(folder)
            if any(prior[k] != v for k, v in metadata.items()):
                raise ValueError("Use a new result directory for changed inputs")
            continue
        model = load_checkpoint(path, args.device)
        rows = score_task(model, prepared, 4096, True)
        if len(rows) != corpus["items"]:
            raise ValueError("Missing evaluation documents")
        output = folder / f"{task}.jsonl"
        save(output, rows, lines=True)
        save(marker, {**metadata, "parameters": sum(p.numel() for p in model.parameters()),
                      "tasks": {task: {"items": len(rows), "sha256": sha256(output)}}})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summarize(args, task, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo2-7b"))
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("export")
    build.add_argument("--mode", choices=("conservative", "moment"), required=True)
    build.add_argument("--output", type=Path, required=True)
    evaluation = commands.add_parser("score")
    evaluation.add_argument("--task", choices=("wiki_pg19_validation", "wiki_c4_validation"), required=True)
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--students", type=Path, nargs="+", required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (export if args.command == "export" else score)(args)
