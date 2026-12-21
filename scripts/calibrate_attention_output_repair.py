"""Fit the same O-projection correction from one short real prefix."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def prefix(args):
    manifest = json.loads((args.data.parent / "manifest.json").read_text())[args.data.stem]
    data_hash = sha256(args.data)
    if args.data.stem != "wiki_train" or data_hash != manifest["sha256"]:
        raise ValueError("Use the frozen WikiText training data for this calibration")
    path = args.teacher / "tokenizer.json"
    tokenizer_hash = sha256(path)
    if tokenizer_hash != sha256(args.pruned / "tokenizer.json"):
        raise ValueError("Teacher and student require the same tokenizer and calibration positions")
    with args.data.open(encoding="utf-8") as stream:
        first = json.loads(next(stream))
    ids = Tokenizer.from_file(str(path)).encode(first["text"], add_special_tokens=False).ids[:args.tokens]
    if len(ids) != args.tokens:
        raise ValueError("Requested a prefix longer than the frozen calibration article")
    return torch.tensor([ids], dtype=torch.int64, device=args.device), {
        "path": str(args.data), "sha256": data_hash, "document": first["id"],
        "tokenizer_sha256": tokenizer_hash, "token_ids": ids,
    }


def observe(teacher, student, ids):
    """Read paired pre-O activations at the same residual inputs and RoPE."""
    observations = []

    def capture(paired):
        return lambda _, inputs: paired.append(inputs[0].detach())

    def student_attention(attention):
        def match(_, args, kwargs):
            attention(*args, **kwargs)
        return match

    with olmo_layer_rope(teacher), ExitStack() as handles:
        layers = zip(teacher.model.layers, student.model.layers, strict=True)
        for full, pruned in layers:
            pair = []
            observations.append(pair)
            hooks = [pruned.self_attn.o_proj.register_forward_pre_hook(capture(pair)),
                     full.self_attn.o_proj.register_forward_pre_hook(capture(pair)),
                     full.self_attn.register_forward_pre_hook(student_attention(pruned.self_attn), with_kwargs=True)]
            for hook in hooks:
                handles.callback(hook.remove)
        teacher.model(input_ids=ids, use_cache=False)
    if any(len(pair) != 2 for pair in observations):
        raise RuntimeError("Did not capture exactly one local replay per layer")
    return observations


def fit(reference, student, out, shape):
    source, target = (item.float().reshape(-1, *shape).transpose(0, 1) for item in (student, reference))
    error = target - source
    gram = source.mT @ source
    ridge = 0.1 * gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-20)
    eye = torch.eye(shape[1], dtype=source.dtype, device=source.device)
    repair = torch.linalg.solve(gram + ridge[:, None, None] * eye, source.mT @ error).mT
    delta = out @ repair
    variation = delta.flatten(1).norm(dim=-1) / out.flatten(1).norm(dim=-1).clamp_min(1e-20)
    scale = (0.05 / variation.clamp_min(1e-20)).clamp_max(1)
    return delta * scale[:, None, None], float(error.norm() / target.norm().clamp_min(1e-20))


@torch.inference_mode()
def run(args):
    if args.output.resolve() == args.pruned.resolve() or args.tokens < 2:
        raise ValueError("Use an independent output and at least two calibration tokens")
    tokens, provenance = prefix(args)
    teacher = load_checkpoint(args.teacher, args.device)
    student = load_checkpoint(args.pruned, args.device)
    heads = teacher.config.num_attention_heads
    dim = teacher.model.layers[0].self_attn.head_dim
    paired = observe(teacher, student, tokens)
    state = read_weights(args.pruned)
    metadata = json.loads((args.pruned / "config.json").read_text())
    diagnostics = []
    for i, ((xs, xt), block) in enumerate(zip(paired, student.model.layers, strict=True)):
        key = f"model.layers.{i}.self_attn.o_proj.weight"
        output = block.self_attn.o_proj.weight.float().view(-1, heads, dim).transpose(0, 1)
        update, feature_error = fit(xt, xs, output, (heads, dim))
        original = state[key]
        state[key] = (output+update).transpose(0, 1).reshape_as(original).to(original.dtype).cpu().contiguous()
        diagnostics.append({"layer": i + 1, "feature_error": feature_error,
                            "relative_output_update": float((state[key].float()-original.float()).norm()
                                                            / original.float().norm().clamp_min(1e-20))})
    count = sum(value.numel() for value in state.values())
    if count != sum(value.numel() for value in student.parameters()):
        raise ValueError("The repair must keep the original pruned budget")
    digest = write_student(state, metadata, args.pruned, args.output)
    dump(args.output / "mapping.json", {
        "parameters": count, "model_sha256": digest, "calibration_tokens": args.tokens,
        "teacher_forward_passes": 1, "student_attention_replays": len(paired), "student_full_forward_passes": 0,
        "backward_steps": 0, "calibration": provenance, "layers": diagnostics,
        "teacher": str(args.teacher), "source_pruned": str(args.pruned),
        "source_mapping_sha256": file_hash(args.pruned / "mapping.json"),
    })
    print(f"Wrote {args.output} with {count:,} parameters", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--pruned", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/eval/wiki_train.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, choices=(32, 128), required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())
