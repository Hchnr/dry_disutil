"""Calibrate two causal histories with identical tail tokens and absolute positions."""

import argparse
import json
import time
from pathlib import Path

import torch
from query_body_fisher import export, load_masks, token_record
from query_calibration_diversity import collect, digest, mix_scores
from safetensors.torch import load_file, save_file

from drydistill.eval_data import sha256
from drydistill.single_probe import dump, load

LONG, SHORT, TAIL = 2048, 512, 128


@torch.inference_mode()
def run(args):
    cfg = json.loads((args.teacher / "config.json").read_text())
    if (cfg["model_type"], cfg["num_attention_heads"], cfg["num_key_value_heads"]) != ("olmo3", 32, 32):
        raise ValueError("Expected the OLMo 3 7B MHA teacher")
    prior = json.loads((args.fisher_reference / "mapping.json").read_text())
    if prior["variant"] != "fisher512" or prior["score_sha256"] != sha256(args.prior_scores):
        raise ValueError("The original Q/K support cache changed")
    args.net_rows, args.seed = prior["net_qk_rows"], prior["seed"]
    base = load_file(args.prior_scores)["base"]
    eligible = (~base).any(dim=(1, 3))
    args.output.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    ids, provenance = token_record(tokenizer, args.calibration, LONG)
    tail_hash = digest(ids[-TAIL:])
    tokens = torch.tensor([ids], device=args.device)
    positions = torch.arange(LONG, device=args.device)[None]
    outputs, timings = {}, {}
    for name, n in (("local", SHORT), ("full", LONG)):
        begin = time.monotonic()
        outputs[name] = collect(model, tokens[:, -n:], base, tail_queries=TAIL, position_ids=positions[:, -n:])
        timings[name] = time.monotonic() - begin
    combined = tuple(torch.cat(values) for values in zip(outputs["local"], outputs["full"], strict=True))
    short = mix_scores(*outputs["local"], eligible, 0)
    long = mix_scores(*outputs["full"], eligible, 0)
    max_both = mix_scores(*combined, eligible, 0, maximum=True)
    variants = {"historylocal512": short, "historyfull2048": long, "historyguard2048": max_both}
    numbers = {
        "historylocal512": {"input_lengths": [SHORT], "first_positions": [LONG-SHORT], "unique_tokens": SHORT,
                            "scoring_rule": "last 128 queries, local history only"},
        "historyfull2048": {"input_lengths": [LONG], "first_positions": [0], "unique_tokens": LONG,
                            "scoring_rule": "last 128 queries, full history"},
        "historyguard2048": {"input_lengths": [SHORT, LONG], "first_positions": [LONG-SHORT, 0], "unique_tokens": LONG,
                             "scoring_rule": "per-statistic maximum of normalized short/full history scores"},
    }
    arrays = dict(variants)
    for label, (fisher, margin) in outputs.items():
        arrays[f"{label}_fisher"], arrays[f"{label}_margin"] = fisher, margin
    save_file({key: value.contiguous() for key, value in arrays.items()}, args.output / "plane_scores.safetensors")
    record = {**provenance, "query_token_sha256": tail_hash, "query_first_position": LONG-TAIL, "query_count": TAIL,
              "analytic_score_seconds": timings, "candidates": numbers}
    dump(args.output / "calibration.json", record)
    print("SCORED", json.dumps(record), flush=True)
    state = {key: tensor.cpu().contiguous() for key, tensor in model.state_dict().items()}
    del model
    torch.cuda.empty_cache()
    cross = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    for name, score in variants.items():
        spec = numbers[name]
        export(args, name, score, cfg, state, base, cross,
               {**provenance, **spec, "query_token_sha256": tail_hash, "query_count": TAIL},
               {"calibration_tokens": spec["unique_tokens"], "forward_passes": len(spec["input_lengths"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fisher-reference", type=Path, required=True)
    parser.add_argument("--prior-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    run(parser.parse_args())
