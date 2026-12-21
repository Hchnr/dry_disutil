"""Re-score a continuous passage using short score-only attention windows."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from query_body_fisher import NET_ROWS, RANK, export, load_masks, select_planes
from query_body_pool import plane_scores, verified_tokens
from safetensors.torch import load_file, save_file

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump, load


def score_history(model, ids, boundaries, chunk):
    observations = []
    handles = []
    width = boundaries[1] - boundaries[0]
    blocks = len(boundaries) - 1
    if len(ids) != 1 or [i * width for i in range(blocks + 1)] != boundaries or boundaries[-1] != len(ids[0]):
        raise ValueError("Expected one sequence with equal contiguous blocks")
    for block in model.model.layers:
        state = {}
        for key, norm in (("q", block.self_attn.q_norm), ("k", block.self_attn.k_norm)):
            def capture(_module, _args, result, *, name=key, target=state):
                target[name] = result.reshape(blocks, width, -1)
            handles.append(norm.register_forward_hook(capture))
        def finish(attn, _args, kwargs, _result, *, target=state):
            embeddings = tuple(t[:, :width] for t in kwargs["position_embeddings"])
            observations.append(plane_scores(attn, target, embeddings, chunk))
            target.clear()
        handles.append(block.self_attn.register_forward_hook(finish, with_kwargs=True))
    try:
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor(ids, device=model.device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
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
        raise ValueError("The teacher tokenizer does not match the protocol")
    config = json.loads((args.teacher / "config.json").read_text())
    model, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    model.requires_grad_(False)
    ids = verified_tokens(tokenizer, plan, "full")
    prior_scores = load_file(args.original_scores)
    base, prior = prior_scores["base"], prior_scores["prior"]
    zero_cfg = json.loads((args.reference / "config.json").read_text())
    zero_mask = load_masks(zero_cfg, base)
    reproduced, _ = select_planes(prior, base, NET_ROWS, RANK)
    if not torch.equal(reproduced, zero_mask):
        raise ValueError("Imported prior does not reproduce the fixed Cross6 mask")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.cached_blocks:
        if sha256(args.cached_blocks) != plan["source_scores_sha256"]:
            raise ValueError("Cached score bytes differ from the frozen plan")
        before = plan["score_only_block_boundaries"]
        for i, block in enumerate(plan["blocks"]):
            content = ids[0][before[i]:before[i + 1]]
            digest = hashlib.sha256(json.dumps(content, separators=(",", ":")).encode()).hexdigest()
            if (block["start_token"], block["sha256"]) != (before[i], digest):
                raise ValueError("Unexpected cached block")
        source_info = json.loads(args.cached_blocks.with_name("calibration.json").read_text())["blockrankfisher512"]
        if source_info["docs"] != plan["blocks"] or source_info["batch_shape"] != [4, 128]:
            raise ValueError("Cached scores used different token streams")
        scores = {"fisher": load_file(args.cached_blocks)[plan["source_score_key"]]}
        name = "fisherreset512"
    else:
        scores = score_history(model, ids, plan["score_only_block_boundaries"], args.query_chunk)
        name = "fisherhistory512"
    aggregate = scores["fisher"].mean(0).contiguous()
    record = {
        "dataset": plan["dataset"], "dataset_sha256": plan["dataset_sha256"], "doc_id": plan["pool_full"][0]["id"],
        "plan": str(args.plan), "plan_sha256": sha256(args.plan),
        "teacher_forward_tokens": len(ids[0]), "teacher_forwards": 1, "backward_steps": 0,
        "score_only_block_boundaries": plan["score_only_block_boundaries"],
        "analytic_score_seconds": time.monotonic() - started,
        "original_scores_sha256": sha256(args.original_scores),
    }
    if args.cached_blocks:
        record.update({"cached_scores": str(args.cached_blocks), "cached_scores_sha256": sha256(args.cached_blocks),
                       "cached_capture_seconds": source_info["analytic_score_seconds"], "new_teacher_forwards": 0})
    save_file({**scores, "base": base.contiguous(), "prior": prior.contiguous()},
              args.output / "scores_per_block.safetensors")
    save_file({name: aggregate, "base": base.contiguous(), "prior": prior.contiguous()},
              args.output / "plane_scores.safetensors")
    dump(args.output / "calibration.json", record)
    print("SCORED", record, flush=True)
    state = {n: p.cpu().contiguous() for n, p in model.state_dict().items()}
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    export(args, name, aggregate, config, state, base, zero_mask, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--reference", type=Path, default=Path("/tmp/dry_disutil_20261218/query_layered_frontier/cross6"))
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/body_pool/restricted_history_plan.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-scores", type=Path,
                        default=Path("/tmp/dry_disutil_20261218/query_body_fisher/plane_scores.safetensors"))
    parser.add_argument("--query-chunk", type=int, default=8)
    parser.add_argument("--cached-blocks", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(seed=20261218, net_rows=NET_ROWS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
