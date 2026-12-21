"""Compare the effects of calibration diversity and context on rotary-plane pruning."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from query_body_fisher import export, load_masks, token_record
from query_routing_margin import margin_scores
from safetensors.torch import load_file, save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import read_jsonl, sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump, load


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def cohorts(tokenizer, folder, requested):
    longest = 2048 if {"long", "longblocks"} & set(requested) else 512
    long_ids, provenance = token_record(tokenizer, folder, longest)
    flat = long_ids[:512]
    result = {"blocks": [(provenance["doc_id"], j, flat[j:j+128]) for j in range(0, 512, 128)],
              "tail": [(provenance["doc_id"], 0, flat)]}
    if longest == 2048:
        result["long"] = [(provenance["doc_id"], 0, long_ids)]
        result["longblocks"] = [(provenance["doc_id"], j, long_ids[j:j+512]) for j in range(0, 2048, 512)]
    if "pairedtail" in requested:
        paired = []
        for i, record in zip(range(2), read_jsonl(provenance["dataset"])):
            ids = tokenizer.encode(record["text"], add_special_tokens=False).ids[:512]
            if len(ids) != 512 or record["id"] != f"train-{i:04d}":
                raise ValueError("Use two 512-token prefixes from the frozen corpus")
            paired.append((record["id"], 0, ids))
        if len(paired) != 2 or paired[0][2] != flat:
            raise ValueError("The two-passage test must include the original 512-token input")
        result["pairedtail"] = paired
    if not {"diverse", "packed"} & set(requested):
        return result, provenance["dataset"], provenance["dataset_sha256"]
    docs = []
    for i, record in zip(range(4), read_jsonl(provenance["dataset"])):
        ids = tokenizer.encode(record["text"], add_special_tokens=False).ids[:128]
        if len(ids) != 128 or record["id"] != f"train-{i:04d}":
            raise ValueError("Use the first four frozen WikiText training articles")
        docs.append((record["id"], ids))
    if len(docs) != 4 or docs[0][1] != flat[:128]:
        raise ValueError("Unexpected pool relative to the original first-document baseline")
    diverse = [(name, 0, ids) for name, ids in docs]
    result.update(diverse=diverse, packed=diverse)
    return result, provenance["dataset"], provenance["dataset_sha256"]


def body_fisher(query, key, retained_q, retained_k, scale, window, chunk=8, first_query=2):
    """Compute the Fisher quadratic of deleting each rotating plane from body logits."""
    heads, length, width = query.shape
    positions = torch.arange(length, device=query.device)
    totals = query.new_zeros((heads, width//2), dtype=torch.float64)
    for index in positions[first_query:].split(chunk):
        visible = positions[None] <= index[:, None]
        if window is not None:
            visible &= positions[None] > index[:, None] - window
        body = visible & (positions[None] > 0) & (positions[None] < index[:, None])
        probability = ((query[:, index] @ key.mT) * scale).masked_fill(~visible, -torch.inf).softmax(-1)
        q0, q1 = retained_q[:, index].chunk(2, dim=-1)
        k0, k1 = retained_k.chunk(2, dim=-1)
        delta = (q0[..., None, :] * k0[:, None] + q1[..., None, :] * k1[:, None]) * scale
        delta *= body[None, :, :, None]
        first = (probability[..., None] * delta).sum(-2)
        second = (probability[..., None] * delta.square()).sum(-2)
        totals += (second-first.square()).clamp_min(0).sum(1, dtype=torch.float64)
    return totals / (length-first_query)


def collect(model, tokens, base, tail_queries=None, position_ids=None, fisher_score=body_fisher):
    layers = []

    def add_hooks(module, index):
        normalized = {}

        def capture(side):
            def read(_, _args, result):
                normalized[side] = result
            return read

        def analyze(attn, _, kwargs, _output):
            batch, length = tokens.shape
            heads, width = attn.config.num_attention_heads, attn.head_dim
            q, k = (normalized[role].reshape(batch, length, heads, width).transpose(1, 2) for role in ("q", "k"))
            rotation = kwargs["position_embeddings"]
            full = apply_rotary_pos_emb(q, k, *rotation)
            removed = base[index].reshape(2, heads, 1, width).to(q.device)
            kept = apply_rotary_pos_emb(q.masked_fill(removed[0], 0), k.masked_fill(removed[1], 0), *rotation)
            window = attn.sliding_window
            first = length - tail_queries if tail_queries else 2
            fishers, margins = [], []
            for each in zip(*full, *kept, strict=True):
                arrays = [x.float() for x in each]
                fishers.append(fisher_score(*arrays, attn.scaling, window, first_query=first))
                margin = margin_scores(*arrays, attn.scaling, window=window)
                if tail_queries:
                    margin -= margin_scores(*(x[:, :first] for x in arrays), attn.scaling, window=window)
                margins.append(margin.clamp_min(0))
            layers.append((torch.stack(fishers).cpu(), torch.stack(margins).cpu()))
            normalized.clear()

        return [module.q_norm.register_forward_hook(capture("q")),
                module.k_norm.register_forward_hook(capture("k")),
                module.register_forward_hook(analyze, with_kwargs=True)]

    handles = [hook for i, b in enumerate(model.model.layers) for hook in add_hooks(b.self_attn, i)]
    try:
        with olmo_layer_rope(model):
            model.model(input_ids=tokens, position_ids=position_ids, use_cache=False)
    finally:
        for hook in handles:
            hook.remove()
    if len(layers) != len(model.model.layers):
        raise RuntimeError("Expected paired metrics for every decoder layer")
    return tuple(torch.stack(per_layer, dim=1) for per_layer in zip(*layers, strict=True))


def mix_scores(fisher, margin, eligible, risk, maximum=False):
    pooled = []
    for statistic in (fisher, margin):
        normalizer = statistic[:, eligible].sum(-1).clamp_min(1e-30)
        normalized = statistic / normalizer[:, None, None, None]
        pooled.append(normalized.amax(0) if maximum else normalized.mean(0) + risk * normalized.std(0, unbiased=False))
    return ((pooled[0]+1e-20)*(pooled[1]+1e-20)).sqrt()


@torch.inference_mode()
def run(args):
    source = json.loads((args.teacher / "config.json").read_text())
    if (source["model_type"], source["num_attention_heads"], source["num_key_value_heads"]) != ("olmo3", 32, 32):
        raise ValueError("Expected the MHA OLMo 3 7B teacher")
    reference = json.loads((args.fisher_reference / "mapping.json").read_text())
    if reference["score_sha256"] != sha256(args.prior_scores):
        raise ValueError("The original reference score cache has changed")
    base = load_file(args.prior_scores)["base"]
    eligible = (~base).any(dim=(1, 3))
    model, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    pools, data, corpus_hash = cohorts(tokenizer, args.calibration, args.pools)
    args.output.mkdir(parents=True, exist_ok=True)
    scores, source_records, arrays = {}, {}, {}
    variants_by_pool = {
        "blocks": (("blockrankfisher512", 0),),
        "diverse": (("diverserankfisher512", 0), ("diverseguard512", 0.5)),
        "packed": (("packedrankfisher512", 0),),
        "tail": (("tailrankfisher512", 0),),
        "pairedtail": (("pairtailmean1024", 0), ("pairtailmax1024", 0)),
        "long": (("longrankfisher2048", 0), ("longfisher2048", 0)),
        "longblocks": (("splitrankfisher2048", 0),),
    }
    if len(set(args.pools)) != len(args.pools):
        raise ValueError("Each calibration comparison must be requested only once")
    for name in args.pools:
        pool = pools[name]
        tokens = torch.tensor([ids for _, _, ids in pool], device=args.device)
        if name == "packed":
            tokens = tokens.reshape(1, -1)
        tail_queries = 128 if name in {"tail", "pairedtail"} else None
        begin = time.monotonic()
        fisher, margin = collect(model, tokens, base, tail_queries=tail_queries)
        elapsed = time.monotonic() - begin
        record = {"dataset": data, "dataset_sha256": corpus_hash, "teacher_forward_tokens": tokens.numel(),
                  "batch_shape": list(tokens.shape), "selection": name, "analytic_score_seconds": elapsed,
                  "tail_queries": tail_queries,
                  "docs": [{"id": doc, "start_token": pos, "sha256": digest(ids)} for doc, pos, ids in pool]}
        for alias, risk in variants_by_pool[name]:
            maximum = alias == "pairtailmax1024"
            scores[alias] = (fisher[0].clone() if alias == "longfisher2048"
                             else mix_scores(fisher, margin, eligible, risk, maximum=maximum))
            source_records[alias] = {**record, "risk_weight": risk}
            if maximum:
                source_records[alias]["aggregation"] = "per-statistic maximum of document-normalized scores"
        arrays[name+"_fisher"], arrays[name+"_margin"] = fisher, margin
        print("SCORED", name, record, flush=True)
    save_file({name: value.contiguous() for name, value in {**scores, **arrays}.items()},
              args.output / "plane_scores.safetensors")
    dump(args.output / "calibration.json", source_records)
    state = {name: tensor.cpu().contiguous() for name, tensor in model.state_dict().items()}
    del model
    torch.cuda.empty_cache()
    cross = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    for name, score in scores.items():
        record = source_records[name]
        export(args, name, score, source, state, base, cross, record,
               {"calibration_tokens": record["teacher_forward_tokens"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fisher-reference", type=Path, required=True)
    parser.add_argument("--prior-scores", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--net-rows", type=int, default=106905)
    parser.add_argument("--pools", nargs="+",
                        choices=("blocks", "diverse", "packed", "tail", "pairedtail", "long", "longblocks"),
                        default=("blocks", "diverse"))
    run(parser.parse_args())
