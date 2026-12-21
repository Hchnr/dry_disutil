"""Fold pruned BPE output probability into first surviving pieces, with no text."""

import argparse
import gc
import json
import time
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo2_ffn_diagonal_propagation import (
    attention_marginals,
    embedding_marginals,
    ffn_marginals,
    swiglu_marginals,
)
from olmo_bpe_weight_trim import compare, normalized_inputs, source_plan
from query_layered_frontier import write_student
from report_olmo_bpe_joint import scores
from report_query_frontier import save
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import quadrature

REPORT = Path("reports/query_compact/olmo3_bpe_prefix_fold")
HEAD = "lm_head.weight"


def bpe_pieces(token, ranks):
    """Replay the retained merge rules on a single byte-level vocabulary entry."""
    pieces = list(token)
    while len(pieces) > 1:
        adjacent = pairwise(pieces)
        pair = min((p for p in adjacent if p in ranks), default=None, key=ranks.__getitem__)
        if pair is None:
            break
        updated = []
        i = 0
        while i < len(pieces):
            if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
                updated.append("".join(pair))
                i += 2
            else:
                updated.append(pieces[i])
                i += 1
        pieces = updated
    return pieces


def last_marginals(net, plan):
    state = embedding_marginals(net.model.embed_tokens.weight, 8192)
    nodes, weights = quadrature(state.mean.device, order=24)
    for layer in net.model.layers:
        view = attention_marginals(state, layer, plan["self_mass"], plan["other_positions"])
        gate, up, down = (module.weight.float() for module in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_marginals(gate, up, view, nodes, weights)
        _, state = ffn_marginals(view, gate, up, down, moments, layer.post_feedforward_layernorm)
    gain = state.rms_gain(net.model.norm)
    return state.mean * gain, state.variance * gain.square()


def effective_log_mass(rows, mean, variance):
    return rows @ mean + 0.5 * (rows.square() @ variance)


def match_group(weights, root_ids, removed_ids, destination_ids, mean, variance, relative_cap):
    """Match first derivative and expected exponential mass with one native, bias-free row."""
    base = weights.index_select(0, root_ids).float()
    removed = weights.index_select(0, removed_ids).float()
    base_score = effective_log_mass(base, mean, variance)
    child_score = effective_log_mass(removed, mean, variance)
    peak = base_score.scatter_reduce(0, destination_ids, child_score, reduce="amax", include_self=True)
    main_mass = (base_score - peak).exp()
    child_mass = (child_score - peak[destination_ids]).exp()
    total = main_mass.index_add(0, destination_ids, child_mass)
    target = peak + total.log()
    average = (main_mass[:, None] * base).index_add(0, destination_ids, child_mass[:, None] * removed)
    average = average / total[:, None]
    offset = target - effective_log_mass(average, mean, variance)
    # A common mean direction supplies the needed offset without introducing a bias parameter.
    direction = mean / mean.square().sum().clamp_min(1e-12)
    linear = 1 + average @ (variance * direction)
    quadratic = 0.5 * (variance * direction.square()).sum()
    disc = (linear.square() + 4 * quadratic * offset).clamp_min(0).sqrt()
    # This stable form is the minimum-magnitude root when the derivative is positive.
    scalar = 2 * offset / (linear + disc).clamp_min(1e-8)
    corrected = average + scalar[:, None] * direction
    delta = corrected - base
    ratio = base.norm(dim=-1) * relative_cap / delta.norm(dim=-1).clamp_min(1e-14)
    folded = base + torch.minimum(ratio, torch.ones_like(ratio))[:, None] * delta
    return folded, target, base_score, ratio


def paths(args):
    plan = source_plan(args.plan)
    joint = Path(plan["joint_plan"])
    spec = source_plan(joint)
    teacher = Path(spec["teacher"])
    direct = Path(spec["candidates"]["weight"])
    target = Path(plan["candidate"])
    mapping = json.loads((direct / "mapping.json").read_text())
    if mapping["plan_sha256"] != sha256(joint) or mapping["tokenizer_sha256"] != sha256(direct / "tokenizer.json"):
        raise ValueError("The previously frozen direct student has changed")
    return plan, spec, teacher, direct, target, mapping


@torch.inference_mode()
def export(args):
    plan, spec, teacher_path, direct, target, mapping = paths(args)
    if target.exists() or mapping["model_sha256"] != sha256(direct / "model.safetensors"):
        raise ValueError("Expected an unmodified direct model and a fresh output directory")
    start = time.perf_counter()
    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(teacher_path, args.device)
    mean, variance = last_marginals(net, spec)
    old = json.loads((teacher_path / "tokenizer.json").read_text())["model"]
    new = json.loads((direct / "tokenizer.json").read_text())["model"]
    ranks = {tuple(pair): i for i, pair in enumerate(new["merges"])}
    string_by_id = {i: text for text, i in old["vocab"].items()}
    groups = defaultdict(list)
    for identifier in mapping["removed_teacher_ids"]:
        pieces = bpe_pieces(string_by_id[identifier], ranks)
        if len(pieces) < 2 or any(piece not in new["vocab"] for piece in pieces):
            raise ValueError("Could not decompose a pruned token into retained BPE pieces")
        groups[new["vocab"][pieces[0]]].append(identifier)
    roots = sorted(groups)
    removed_ids = [token for root in roots for token in groups[root]]
    slots = [i for i, root in enumerate(roots) for _ in groups[root]]
    original_roots = torch.tensor([mapping["student_to_teacher_ids"][i] for i in roots], device=args.device)
    replacement, target_mass, before, dose = match_group(
        net.lm_head.weight, original_roots, torch.tensor(removed_ids, device=args.device),
        torch.tensor(slots, device=args.device), mean, variance, plan["relative_cap"],
    )
    actual = effective_log_mass(replacement.to(net.lm_head.weight.dtype).float(), mean, variance)
    receipt = {"groups": len(roots), "removed_tokens": len(removed_ids), "capped_groups": int((dose < 1).sum()),
               "average_absolute_error_before": float((before - target_mass).abs().mean()),
               "average_absolute_error_after": float((actual - target_mass).abs().mean())}
    replacement = replacement.cpu()
    del net
    gc.collect()
    torch.cuda.empty_cache()
    state = read_weights(direct)
    state[HEAD] = state[HEAD].clone()
    state[HEAD][torch.tensor(roots)] = replacement.to(state[HEAD].dtype)
    config = json.loads((direct / "config.json").read_text())
    fingerprint = write_student(state, config, direct, target)
    dump(target / "mapping.json", {**mapping, "plan_sha256": sha256(args.plan), "model_sha256": fingerprint,
                                   "direct_model_sha256": mapping["model_sha256"], "prefix_mass": receipt,
                                   "construction_seconds": time.perf_counter() - start})
    dump(args.plan.parent / "construction.json", {**receipt, "model_sha256": fingerprint})
    print(receipt, flush=True)


@torch.inference_mode()
def evaluate(args):
    plan, spec, _, direct, target, mapping = paths(args)
    meta = json.loads((target / "mapping.json").read_text())
    if (meta["plan_sha256"] != sha256(args.plan) or meta["direct_model_sha256"] != mapping["model_sha256"]
            or meta["model_sha256"] != sha256(target / "model.safetensors")
            or sha256(target / "tokenizer.json") != sha256(direct / "tokenizer.json")):
        raise ValueError("Prefix-folded artifact or matching tokenizer changed")
    stage = args.action
    out = args.plan.parent
    registered = out / "development_decision.json"
    if stage == "holdout" and not json.loads(registered.read_text())["admitted"]:
        raise ValueError("Candidate did not pass development")
    base_plan = Path(plan["dense_reference_plan"])
    dense = json.loads(base_plan.read_text())
    if spec[stage] != dense[stage] or spec["input_rule"] != dense["input_rule"]:
        raise ValueError("The byte-scoring inputs do not match the dense teacher")
    orig = scores(base_plan.parent / f"{stage}_per_document.csv")
    same = scores(Path(plan["joint_plan"]).parent / "development_per_document.csv") if stage == "development" else None
    tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
    config = json.loads((target / "config.json").read_text())
    model = load_checkpoint(target, args.device)
    numeric, documents = [], []
    for domain, data in spec[stage].items():
        texts = normalized_inputs(data, spec["byte_limit"])
        ids = {key: tokenizer.encode(text, add_special_tokens=False).ids for key, text in texts.items()}
        if any(len(value) + 1 > spec["context"] for value in ids.values()):
            raise ValueError("Unexpected long byte span")
        batches_fixed = list(batches([next(wiki_windows(key, [config["eos_token_id"], *value], spec["context"]))
                                      for key, value in ids.items()], spec["tokens_per_batch"]))
        with olmo_layer_rope(model, enabled=True):
            current = score_task(model, batches_fixed, 4096, True)
        current = [{**row, "bytes": len(texts[row["id"]].encode("utf8"))} for row in current]
        comparisons = [("dense_teacher", orig["teacher", domain])]
        if same:
            comparisons.append(("direct_trim", same["weight", domain]))
            if [(r["id"], r["tokens"]) for r in current] != [(r["id"], r["tokens"]) for r in same["weight", domain]]:
                raise ValueError("The decoder tokenization changed")
        for name, rows in comparisons:
            bits, change, low, high = compare(current, rows)
            numeric.append({"cohort": domain, "reference": name, "bits_per_byte": bits, "change_percent": change,
                            "lower": low, "upper": high, "documents": len(current)})
        documents.extend({"cohort": domain, **row} for row in current)
        print(stage, domain, len(current), flush=True)
    save(out / f"{stage}.csv", numeric)
    save(out / f"{stage}_per_document.csv", documents)
    admitted = all(row["upper"] <= 2 for row in numeric if row["reference"] == "dense_teacher")
    dump(out / f"{stage}_decision.json", {"admitted": admitted, "plan_sha256": sha256(args.plan)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "development", "holdout"))
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    (export if args.action == "export" else evaluate)(args)
