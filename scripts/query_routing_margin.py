"""Score RoPE plane deletions by the margins of highly ranked body keys."""

import argparse
import json
import time
from pathlib import Path

import torch
from query_body_fisher import export, load_masks, token_record
from query_layered_frontier import policy
from safetensors.torch import load_file, save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump, load


def margin_scores(teacher_query, teacher_key, kept_query, kept_key, scale, chunk=16, topk=8, window=None):
    """Penalize deleting planes that support selected keys over nearby competitors."""
    heads, length, width = teacher_query.shape
    if length < 4 * topk or width % 2:
        raise ValueError("Expected two ranking groups and paired rotary coordinates")
    planes = width // 2
    totals = teacher_query.new_zeros((heads, planes), dtype=torch.float64)
    for indices in torch.arange(4*topk-1, length, device=teacher_query.device).split(chunk):
        teacher = (teacher_query[:, indices] @ teacher_key.mT) * scale
        columns = torch.arange(length, device=teacher.device)
        body = (columns > 0) & (columns[None] < indices[:, None])
        if window is not None:
            body &= columns[None] >= indices[:, None] - window + 1
        logits, order = teacher.masked_fill(~body[None], -torch.inf).topk(2*topk, -1)
        winner = logits[:, :, :topk]
        margin = winner[:, :, :, None] - logits[:, :, None, topk:]
        probability = winner.softmax(-1)
        lookup = order[..., None].expand(-1, -1, -1, width)
        contexts = kept_key[:, None].expand(-1, len(indices), -1, -1).gather(2, lookup)
        selected_queries = kept_query[:, indices, None]
        contribution = ((selected_queries * contexts).view(heads, len(indices), 2*topk, 2, planes)).sum(-2)
        contrast = contribution[:, :, :topk, None] - contribution[:, :, None, topk:]
        damage = (contrast.clamp_min_(0) * scale / (margin[..., None] + 0.25)).square()
        totals += (damage * probability[:, :, :, None, None]).sum(dim=(1, 2, 3), dtype=torch.float64)
    return totals


@torch.inference_mode()
def run(args):
    cfg = json.loads((args.teacher / "config.json").read_text())
    if (cfg["model_type"], cfg["num_attention_heads"], cfg["num_key_value_heads"]) != ("olmo3", 32, 32):
        raise ValueError("Expected the OLMo 3 7B teacher")
    original_record = json.loads((args.fisher_reference / "mapping.json").read_text())
    if original_record["variant"] != "fisher512" or sha256(args.prior_scores) != original_record["score_sha256"]:
        raise ValueError("Use the original, unchanged Fisher512 score cache")
    source_scores = load_file(args.prior_scores)
    base = source_scores["base"]
    model, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    ids, record = token_record(tokenizer, args.calibration, 512)
    if record["token_ids_sha256"]["512"] != original_record["calibration"]["token_ids_sha256"]["512"]:
        raise ValueError("The margin and Fisher candidates must see identical calibration input")
    per_layer = []
    frequencies = policy(model.config, 2048, args.device) if args.rotary_stretch != 1 else None
    def observe(index):
        def hook(layer, _, kwargs):
            hidden = kwargs["hidden_states"]
            shape = (1, len(ids), 32, layer.head_dim)
            q = layer.q_norm(layer.q_proj(hidden)).reshape(shape).transpose(1, 2)
            k = layer.k_norm(layer.k_proj(hidden)).reshape(shape).transpose(1, 2)
            rotation = kwargs["position_embeddings"]
            max_visible = None
            if frequencies is not None:
                angles, multiplier = frequencies[index]
                span = min(layer.sliding_window or 2048, 2048)
                phase = kwargs["position_ids"].float()[..., None] * args.rotary_stretch * angles / span
                phase = phase.repeat(1, 1, 2)
                rotation = tuple((trig(phase) * multiplier).to(hidden.dtype) for trig in (torch.cos, torch.sin))
                if layer.sliding_window is not None:
                    max_visible = (layer.sliding_window - 1) // args.rotary_stretch + 1
            full = apply_rotary_pos_emb(q, k, *rotation)
            lost = base[index].reshape(2, 32, 1, layer.head_dim).to(hidden.device)
            reduced = apply_rotary_pos_emb(q.masked_fill(lost[0], 0), k.masked_fill(lost[1], 0), *rotation)
            arrays = [value[0].float() for value in (*full, *reduced)]
            per_layer.append(margin_scores(*arrays, scale=layer.scaling, window=max_visible).cpu())
        return hook

    begin = time.monotonic()
    with olmo_layer_rope(model):
        hooks = [block.self_attn.register_forward_pre_hook(observe(i), with_kwargs=True)
                 for i, block in enumerate(model.model.layers)]
        try:
            model.model(input_ids=torch.tensor([ids], device=args.device), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
    rank = torch.stack(per_layer)
    if rank.shape != source_scores["fisher512"].shape:
        raise ValueError("Missing normalized attention scores")
    eligible = (~base).any(dim=(1, 3))
    fisher = source_scores["fisher512"]
    normalized = (rank / rank[eligible].sum().clamp_min(1e-30), fisher / fisher[eligible].sum().clamp_min(1e-30))
    blended = ((normalized[0]+1e-20)*(normalized[1]+1e-20)).sqrt()
    estimates = ({"rank512": rank, "rankfisher512": blended} if args.rotary_stretch == 1 else
                 {"stretchrankfisher512": blended})
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(estimates, args.output / "plane_scores.safetensors")
    record.update({"analytic_score_seconds": time.monotonic()-begin, "positive_positions": 8,
                   "competing_positions": 8, "interval_floor": 0.25, "rotary_stretch": args.rotary_stretch,
                   "fisher_projection_sha256": sha256(args.prior_scores)})
    state = {name: tensor.cpu().contiguous() for name, tensor in model.state_dict().items()}
    del model
    torch.cuda.empty_cache()
    cross = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    for name, score in estimates.items():
        export(args, name, score, cfg, state, base, cross, record)
        if name.endswith("fisher512"):
            p = args.output / name / "mapping.json"
            meta = json.loads(p.read_text())
            meta.update(forward_passes=2, reused_forward_passes=1)
            dump(p, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fisher-reference", type=Path, required=True)
    parser.add_argument("--prior-scores", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--net-rows", type=int, default=106905)
    parser.add_argument("--rotary-stretch", type=int, choices=(1, 4), default=1)
    run(parser.parse_args())
