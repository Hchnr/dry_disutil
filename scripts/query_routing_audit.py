"""Compare probability and Value routing under different physical Q/K masks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import read_jsonl, sha256
from drydistill.olmo_rope import olmo_layer_rope


def masks(path, device, shapes):
    config = json.loads((path / "config.json").read_text())
    result = {}
    for role, shape in zip(("query", "key"), shapes, strict=True):
        entries = config[f"compact_{role}"]
        role_masks = []
        for plan in entries:
            kept = torch.zeros(shape[0] * shape[1], device=device, dtype=torch.bool)
            kept[plan["keep"]] = True
            role_masks.append(kept.view(*shape, 1).transpose(-1, -2))
        result[role] = role_masks
    return list(zip(result["query"], result["key"], strict=True))


def measure(original, changed, values, value_norms, output, topk):
    log_p, log_q = (logit.log_softmax(-1) for logit in (original, changed))
    teacher_p, student_p = log_p.exp(), log_q.exp()
    delta = teacher_p - student_p
    context = (teacher_p[..., None] * values).sum(-2)
    error = (delta[..., None] * values).sum(-2)
    body = (delta[:, 1:-1, None] * values[:, 1:-1]).sum(-2)
    body_top_p, ids = teacher_p[:, 1:-1].topk(topk, dim=-1)
    alternative = student_p[:, 1:-1].topk(topk, dim=-1).indices
    overlap = (ids[:, :, None] == alternative[:, None, :]).any(dim=-1)
    weights = (body_top_p * overlap).sum(-1) / body_top_p.sum(-1).clamp_min(1e-20)
    original_branch = output(context.flatten())
    change = output(error.flatten())
    body_change = output(body.flatten())
    return {
        "body_top8_overlap": float(overlap.float().mean()),
        "body_top8_mass_retained": float(weights.mean()),
        "logit_kl": float((teacher_p * (log_p - log_q)).sum(-1).mean()),
        "head_value_relative_rms": float(error.norm() / context.norm().clamp_min(1e-20)),
        "branch_relative_rms": float(change.norm() / original_branch.norm().clamp_min(1e-20)),
        "body_relative_rms": float(body_change.norm() / original_branch.norm().clamp_min(1e-20)),
        "weighted_body_probability_shift": float((delta[:, 1:-1].abs()*value_norms[:, 1:-1]).sum(-1).mean()),
    }


def probe(layer, kwargs, layer_masks, positions, indices, output_rows):
    hidden, rotary = kwargs["hidden_states"], kwargs["position_embeddings"]
    if hidden.shape[0] != 1 or len(indices) != 1:
        raise ValueError("Routing audits capture one exact prefix at a time")
    heads = layer.config.num_attention_heads

    def split(value):
        return value.reshape(hidden.shape[0], hidden.shape[1], heads, layer.head_dim).transpose(1, 2)

    q = split(layer.q_norm(layer.q_proj(hidden)))
    k = split(layer.k_norm(layer.k_proj(hidden)))
    v = split(layer.v_proj(hidden)).float()
    output = layer.o_proj.weight.float()
    teacher_q, teacher_k = apply_rotary_pos_emb(q, k, *rotary)
    changed = [(name, apply_rotary_pos_emb(q*qm, k*km, *rotary)) for name, (qm, km) in layer_masks.items()]
    window = layer.sliding_window or hidden.shape[1]
    for doc_id, values, qq, kk in zip(indices, v, teacher_q, teacher_k, strict=True):
        strengths = values.norm(dim=-1)
        for length in positions:
            start = max(0, length - window)
            sl = slice(start, length)
            teacher = (qq[:, length-1:length].float() * kk[:, sl].float()).sum(-1) * layer.scaling
            for name, (sq, sk) in changed:
                candidate = (sq[0, :, length-1:length].float() * sk[0, :, sl].float()).sum(-1) * layer.scaling
                result = measure(teacher, candidate, values[:, sl], strengths[:, sl], output.mv, 8)
                output_rows.append({"doc": doc_id, "length": length, "window": length-start,
                                    "model": name, **result})


@torch.inference_mode()
def run(args):
    if min(args.positions) < 16 or args.documents < 1:
        raise ValueError("Use a document cohort and at least sixteen visible positions")
    teacher = load_checkpoint(args.teacher, args.device)
    if teacher.config.num_attention_heads != teacher.config.num_key_value_heads:
        raise ValueError("Expected a teacher with one K head per Q head")
    nheads = teacher.config.num_attention_heads
    width = teacher.model.layers[0].self_attn.head_dim
    shape = (nheads, width)
    tokenizer_path = args.teacher / "tokenizer.json"
    digest = sha256(tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    models = {}
    for argument in args.models:
        name, location = argument.split("=", 1)
        path = Path(location)
        if name in models or sha256(path / "tokenizer.json") != digest:
            raise ValueError("Use unique names and the teacher's tokenizer for every mask")
        models[name] = path
    mask_plans = {name: masks(path, args.device, (shape, shape)) for name, path in models.items()}
    path = args.data
    data_hash = sha256(path)
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if data_hash != manifest[path.stem]["sha256"] or not path.stem.endswith("validation"):
        raise ValueError("Use only a frozen development corpus")
    rows = sorted(read_jsonl(path), key=lambda r: hashlib.sha256(("route6/" + r["id"]).encode()).digest())
    output_rows, ids = [], []
    length = max(args.positions)

    def observe(index, local_masks):
        def callback(layer, _, kwargs):
            captured = []
            probe(layer, kwargs, local_masks, args.positions, ids[-1:], captured)
            output_rows.extend({"layer": index, **row} for row in captured)
        return callback

    with olmo_layer_rope(teacher):
        handles = [
            block.self_attn.register_forward_pre_hook(
                observe(i+1, {n: plan[i] for n, plan in mask_plans.items()}), with_kwargs=True)
            for i, block in enumerate(teacher.model.layers)
        ]
        try:
            for row in rows:
                tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids[:length]
                if len(tokens) < length:
                    continue
                ids.append(row["id"])
                teacher.model(torch.tensor([tokens], device=args.device), use_cache=False)
                print(row["id"], len(ids), flush=True)
                if len(ids) == args.documents:
                    break
        finally:
            for handle in handles:
                handle.remove()
    if len(ids) != args.documents:
        raise ValueError("The fixed corpus does not contain enough long development documents")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "routing.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output_rows[0])
        writer.writeheader()
        writer.writerows(output_rows)
    (args.output / "protocol.json").write_text(json.dumps({
        "teacher": str(args.teacher), "models": {n: {"path": str(p), "config_sha256": sha256(p / "config.json")}
                                                for n, p in models.items()},
        "data": str(path), "data_sha256": data_hash, "documents": ids, "positions": args.positions,
        "mode": "same teacher input and original Q/K RMS denominators; only visible coordinates removed",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--data", type=Path, default=Path("data/pg19_long/wiki_pg19_validation.jsonl"))
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--documents", type=int, default=8)
    parser.add_argument("--positions", type=int, nargs="+", default=[128, 512, 1024, 2048])
    run(parser.parse_args())
