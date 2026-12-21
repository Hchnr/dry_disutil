"""Distribute one fixed 512-token calibration budget across training documents."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from query_body_fisher import NET_ROWS, RANK, export, load_masks, select_planes
from query_plane_frontier import BASE_GAIN
from safetensors.torch import load_file, save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import read_jsonl, sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump, load


def verified_tokens(tokenizer, plan, pool):
    if sha256(plan["dataset"]) != plan["dataset_sha256"] or sha256(plan["tokenizer"]) != plan["tokenizer_sha256"]:
        raise ValueError("A frozen calibration input changed")
    documents = plan["pool_" + pool]
    source = read_jsonl(Path(plan["dataset"]))
    inputs = []
    for row, document in zip(source, documents):
        n = document["tokens"]
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids[:n]
        digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        if (row["id"], len(tokens), digest) != (document["id"], n, document["sha256"]):
            raise ValueError(f"Calibrated prefix changed for {document['id']}")
        inputs.append(tokens)
    if len(inputs) != len(documents) or sum(map(len, inputs)) != plan["token_count_per_pool"]:
        raise ValueError("Calibration token budget changed")
    return inputs


def plane_scores(attn, capture, position, chunk):
    batch, length, width = capture["q"].shape
    heads = width // attn.head_dim
    planes = attn.head_dim // 2
    q, k = [capture[name].view(batch, length, heads, attn.head_dim).transpose(1, 2) for name in ("q", "k")]
    ref_q, ref_k = apply_rotary_pos_emb(q, k, *position)
    masks = [
        getattr(attn, f"{name}_norm").weight.abs().view(1, heads, 1, attn.head_dim) >= BASE_GAIN
        for name in ("q", "k")
    ]
    masked_q, masked_k = apply_rotary_pos_emb(q * masks[0], k * masks[1], *position)
    q0, q1 = masked_q.float().chunk(2, dim=-1)
    k0, k1 = masked_k.float().chunk(2, dim=-1)
    ref_k = ref_k.float()
    indices = torch.arange(length, device=q.device)
    fisher = torch.zeros(batch, heads, length, planes, device=q.device)
    exact = torch.zeros_like(fisher)
    for lower in range(0, length, chunk):
        upper = min(lower + chunk, length)
        slots = indices[lower:upper, None]
        causal = indices[None] <= slots
        if attn.sliding_window:
            causal &= indices[None] > slots - attn.sliding_window
        body = causal & (indices[None] > 0) & (indices[None] < slots)
        logits = (ref_q[:, :, lower:upper].float() @ ref_k.mT) * attn.scaling
        masked = logits.masked_fill(~causal, -torch.inf)
        p = masked.softmax(-1)[..., None]
        delta = (
            q0[:, :, lower:upper, None] * k0[:, :, None] + q1[:, :, lower:upper, None] * k1[:, :, None]
        ) * attn.scaling
        delta *= body[None, None, :, :, None]
        mean = (p * delta).sum(-2)
        fisher[:, :, lower:upper] = ((p * delta.square()).sum(-2) - mean.square()).clamp_min(0)
        logp = masked.double().log_softmax(-1)[..., None]
        exact[:, :, lower:upper] = (
            torch.logsumexp(logp - delta, dim=-2) + (logp.exp() * delta).sum(-2)
        ).clamp_min(0)
    return fisher[:, :, 2:].mean(2).cpu().double(), exact[:, :, 2:].mean(2).cpu().double()


def collect(model, ids, chunk):
    observations = []
    hooks = []
    for block in model.model.layers:
        state = {}
        for name, norm in (("q", block.self_attn.q_norm), ("k", block.self_attn.k_norm)):
            def capture(_module, _args, value, *, key=name, target=state):
                target[key] = value
            hooks.append(norm.register_forward_hook(capture))
        def result(attn, _args, kwargs, _value, *, target=state):
            observations.append(plane_scores(attn, target, kwargs["position_embeddings"], chunk))
            target.clear()
        hooks.append(block.self_attn.register_forward_hook(result, with_kwargs=True))
    try:
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor(ids, device=model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {
        name: torch.stack([layer[i] for layer in observations], dim=1).contiguous()
        for i, name in enumerate(("fisher", "exact"))
    }


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    if (plan["net_qk_rows"], plan["rms_rank"]) != (NET_ROWS, RANK):
        raise ValueError("The frozen physical budget changed")
    if sha256(args.teacher / "tokenizer.json") != plan["tokenizer_sha256"]:
        raise ValueError("The selected teacher has a different tokenizer")
    model, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    model.requires_grad_(False)
    ids = verified_tokens(tokenizer, plan, args.pool)
    args.output.mkdir(parents=True, exist_ok=True)
    chunks = load_file(args.original_scores)
    base, prior = chunks["base"], chunks["prior"]
    config = json.loads((args.teacher / "config.json").read_text())
    cross_mask = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    reproduced, _ = select_planes(prior, base, NET_ROWS, RANK)
    if not torch.equal(cross_mask, reproduced):
        raise ValueError("The imported weight prior does not reproduce the frozen Cross6 support")
    cuda = str(model.device).startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats(model.device)
    started = time.monotonic()
    document_scores = collect(model, ids, args.query_chunk)
    elapsed = time.monotonic() - started
    pooled = {name: document_scores[key].mean(0).contiguous() for name, key in
              (("fisherpool512", "fisher"), ("exactpool512", "exact"))}
    data = {
        "pool": args.pool, "plan": str(args.plan), "plan_sha256": sha256(args.plan),
        "dataset": plan["dataset"], "dataset_sha256": plan["dataset_sha256"],
        "doc_id": "+".join(d["id"] for d in plan["pool_" + args.pool]),
        "documents": plan["pool_" + args.pool], "teacher_forward_tokens": sum(map(len, ids)),
        "teacher_forwards": 1, "analytic_score_seconds": elapsed,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(model.device) if cuda else None,
        "original_scores_sha256": sha256(args.original_scores),
    }
    save_file({**document_scores, "base": base.contiguous(), "prior": prior.contiguous()},
              args.output / "scores_per_document.safetensors")
    save_file({**pooled, "base": base.contiguous(), "prior": prior.contiguous()}, args.output / "plane_scores.safetensors")
    dump(args.output / "calibration.json", data)
    print("SCORED", data, flush=True)
    if args.scores_only:
        return
    state = {name: weights.cpu().contiguous() for name, weights in model.state_dict().items()}
    del model
    if cuda:
        torch.cuda.empty_cache()
    for name, score in pooled.items():
        export(args, name, score, config, state, base, cross_mask, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=("4x128", "2x256"), required=True)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--reference", type=Path, default=Path("/tmp/dry_disutil_20261218/query_layered_frontier/cross6"))
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/body_pool/calibration_plan.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-scores", type=Path,
                        default=Path("/tmp/dry_disutil_20261218/query_body_fisher/plane_scores.safetensors"))
    parser.add_argument("--query-chunk", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scores-only", action="store_true")
    parser.set_defaults(seed=20261218, net_rows=NET_ROWS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
