"""Fit an output-head basis from closed-form residual moments and verify it in BF16."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo2_ffn_diagonal_propagation import (
    attention_marginals,
    embedding_marginals,
    ffn_marginals,
    swiglu_marginals,
)
from olmo_bpe_weight_trim import source_plan
from query_layered_frontier import write_student
from report_query_frontier import relative
from report_query_frontier import save as save_table
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import task_inputs
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.factored_output import load_factored_olmo
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import quadrature

REPORT = Path("reports/query_compact/olmo3_moment_head_factor")
HEAD = "lm_head.weight"


def head_moments(model, own, neighbors):
    state = embedding_marginals(model.model.embed_tokens.weight, 8192)
    nodes, weights = quadrature(state.mean.device, order=24)
    for layer in model.model.layers:
        inputs = attention_marginals(state, layer, own, neighbors)
        gate, up, down = (part.weight.float() for part in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moment = swiglu_marginals(gate, up, inputs, nodes, weights)
        _, state = ffn_marginals(inputs, gate, up, down, moment, layer.post_feedforward_layernorm)
    gain = state.rms_gain(model.model.norm)
    return state.mean * gain, state.variance * gain.square()


def input_and_vocabulary(weight, means, variances, settings):
    mixture = weight.new_tensor(settings["mixture"])
    variance = mixture @ variances
    isotropic = settings["isotropic_input_mix"]
    scale = ((1 - isotropic) * variance + isotropic * variance.mean()).sqrt()
    scale = scale / scale.square().mean().sqrt()
    logits = weight @ means.T + 0.5 * (weight.square() @ variances.T)
    log_mass = (logits + mixture.log()).logsumexp(dim=-1)
    uniform = settings["uniform_vocabulary_mix"]
    probability = (1 - uniform) * (log_mass / settings["temperature"]).softmax(dim=-1) + uniform / len(weight)
    return scale, probability


def protected_spectrum(weight, means, probability, scale):
    """Solve the projected weighted least-squares spectrum with exact mean directions."""
    center = probability @ weight
    # Each column of `means.T / scale` is a mean query in the whitened coordinates.
    vectors, singular, _ = torch.linalg.svd(means.T / scale[:, None], full_matrices=False)
    fixed = vectors[:, singular > singular.max() * 1e-5].contiguous()
    weighted = (weight - center) * scale
    weighted *= probability.sqrt()[:, None]
    gram = weighted.T @ weighted
    if fixed.shape[1]:
        axes = torch.eye(len(scale), device=weight.device, dtype=weight.dtype) - fixed @ fixed.T
        gram = axes @ gram @ axes
    eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (gram + gram.T))
    return center, fixed, eigenvalues, eigenvectors


def factors(weight, scale, spectrum, rank):
    center, fixed, values, choices = spectrum
    free = rank - fixed.shape[1]
    if not 0 < free < choices.shape[1] - fixed.shape[1]:
        raise ValueError("Insufficient rank for reserved directions or a strict truncation")
    basis = torch.cat((fixed, choices[:, -free:]), dim=1)
    project = (basis.T / scale).contiguous()
    readout = torch.cat([((part - center) * scale) @ basis for part in weight.split(8192)])
    diagnostics = {
        "fixed_mean_directions": fixed.shape[1],
        "normalized_tail_objective": float(values[:-free].clamp_min(0).sum() / values.clamp_min(0).sum()),
        "min_scale": float(scale.min()), "max_scale": float(scale.max()),
    }
    return project, readout, diagnostics


def audit(anchor, target):
    with (
        safe_open(anchor / "model.safetensors", framework="pt") as old,
        safe_open(target / "model.safetensors", framework="pt") as new,
    ):
        keys = set(old.keys()) - {HEAD}
        if set(new.keys()) != keys | {"lm_head.project.weight", "lm_head.readout.weight"}:
            raise ValueError("Incorrect independent factored checkpoint tensors")
        if any(not torch.equal(old.get_tensor(key), new.get_tensor(key)) for key in keys):
            raise ValueError("The non-head parameters changed")
        return len(keys)


@torch.inference_mode()
def export(args, plan):
    anchor = Path(plan["anchor"])
    if sha256(anchor / "model.safetensors") != plan["anchor_weights_sha256"]:
        raise ValueError("Anchor weights differ from the proven starting checkpoint")
    outputs = {name: Path(spec["path"]) for name, spec in plan["arms"].items()}
    if any(target.exists() for target in outputs.values()):
        raise ValueError("Use new artifact directories")
    start = time.perf_counter()
    torch.set_float32_matmul_precision("highest")
    anchor_model = load_checkpoint(anchor, args.device)
    first = head_moments(anchor_model, 1.0, 1)
    body = head_moments(anchor_model, plan["body_self_mass"], plan["body_neighbors"])
    means, variances = (torch.stack((a, b)) for a, b in zip(first, body, strict=True))
    weight = anchor_model.lm_head.weight.float()
    del anchor_model
    gc.collect()
    torch.cuda.empty_cache()
    config = json.loads((anchor / "config.json").read_text())
    source_weight = read_weights(anchor)
    del source_weight[HEAD]
    math_start = time.perf_counter()
    scale, probability = input_and_vocabulary(weight, means, variances, plan["moments"])
    receipts = {}
    for method in ("moment", "uniform"):
        scales = scale if method == "moment" else torch.ones_like(scale)
        probs = probability if method == "moment" else torch.full_like(probability, 1 / len(probability))
        spectrum = protected_spectrum(weight, means, probs, scales)
        for name, spec in plan["arms"].items():
            if spec["method"] != method:
                continue
            rank = spec["rank"]
            projected, decoded, evidence = factors(weight, scales, spectrum, rank)
            receipt = {
                **evidence, "rank": rank, "method": method, "max_vocabulary_mass_ratio": float(probs.max() * len(probs)),
                "calibration_tokens": 0, "model_forwards": 0, "backwards": 0,
            }
            # Audit the conserved projections in the format used on disk, including both roundings.
            query_original = (weight - spectrum[0]) @ means.T
            encoded = projected.to(torch.bfloat16)
            decoded = decoded.to(torch.bfloat16)
            query_bf16 = decoded.float() @ (encoded.float() @ means.T)
            receipt["mean_logit_nrmse_bf16"] = float((query_bf16 - query_original).norm() / query_original.norm())
            live = {**source_weight, "lm_head.project.weight": encoded.cpu(), "lm_head.readout.weight": decoded.cpu()}
            count = sum(value.numel() for value in live.values())
            if count != spec["parameters"]:
                raise ValueError("Actual factor width does not match the frozen parameter budget")
            target = outputs[name]
            receipt.update(parameters=count, plan_sha256=sha256(args.plan),
                           model_sha256=write_student(live, {**config, "output_head_rank": rank}, anchor, target),
                           unchanged_tensors=audit(anchor, target))
            dump(target / "mapping.json", receipt)
            receipts[name] = receipt
            print(name, receipt, flush=True)
    dump(args.plan.parent / "construction.json", {"arms": receipts, "seconds_total": time.perf_counter() - start,
                                                   "decomposition_and_writes_seconds": time.perf_counter() - math_start})


def batch_and_score(model, reference, tokenizer, spec, task, device):
    protocol = reference["protocol"]
    folder = Path(spec["data"])
    if not protocol.get("native_sliding_window"):
        prepared = task_inputs(folder, task, tokenizer, protocol, protocol, None)
        return score_task(model, prepared, protocol["logits_chunk"], True)
    from long_book_nll import collect

    # Match the frozen long-window scorer's exact sequence order and summation order.
    records = sorted(read_jsonl(folder / f"{task}.jsonl"), key=lambda row: hashlib.sha256(
        ("drydistill-long-ppl-v1/" + row["id"]).encode()
    ).digest())[:len(protocol["sources"])]
    if [row["id"] for row in records] != protocol["sources"]:
        raise ValueError("The 8K document selection differs from the reference")
    windows = (window for row in records for window in wiki_windows(
        row["id"], tokenizer.encode(row["text"], add_special_tokens=False).ids, protocol["context_length"],
    ))
    return collect(model, list(batches(windows, protocol["tokens_per_batch"])), protocol["logits_chunk"], device)


@torch.inference_mode()
def score(args, plan):
    holdout = args.action == "holdout"
    if holdout:
        admission = json.loads((args.plan.parent / "development_decision.json").read_text())
        eligible = admission["selected"]
        if not eligible or admission["plan_sha256"] != sha256(args.plan):
            raise ValueError("An admitted frozen candidate is required for holdout")
        arms = [eligible]
    else:
        arms = list(plan["arms"])
    spec = plan[args.action][args.cohort]
    teacher, scores = read_run(Path(spec["reference"]))
    ref = teacher["protocol"]
    task = ref["task"]
    dense = sorted(scores[task], key=lambda row: row["id"])
    if (sha256(Path(spec["data"]) / f"{task}.jsonl") != teacher["data"][task]["sha256"]
            or sha256("src/drydistill/olmo_rope.py") != ref["olmo_layer_rope"]):
        raise ValueError("The imported teacher and current cohort do not match")
    prepared_signature = sorted((row["id"], row["tokens"]) for row in dense)
    out = args.plan.parent / f"{args.action}_{args.cohort}.json"
    if out.exists():
        raise ValueError("The cohort has already been scored")
    records = {"teacher": dense}
    for name in arms:
        target = Path(plan["arms"][name]["path"])
        receipt = json.loads((target / "mapping.json").read_text())
        if (receipt["plan_sha256"] != sha256(args.plan) or receipt["model_sha256"] != sha256(target / "model.safetensors")
                or teacher["tokenizer_sha256"] != sha256(target / "tokenizer.json")):
            raise ValueError("Checkpoint or tokenizer has changed")
        model = load_factored_olmo(target, args.device)
        tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
        with olmo_layer_rope(model):
            rows = batch_and_score(model, teacher, tokenizer, spec, task, args.device)
        rows.sort(key=lambda row: row["id"])
        if sorted((row["id"], row["tokens"]) for row in rows) != prepared_signature:
            raise ValueError("Candidate did not score the same target tokens as the dense teacher")
        records[name] = rows
        print(args.action, args.cohort, name, len(rows), relative(rows, dense), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    dump(out, {"plan_sha256": sha256(args.plan), "records": records})


def summarize(args, plan):
    stage = args.action.removeprefix("summarize-")
    summary, documents = [], []
    for cohort in plan[stage]:
        result = json.loads((args.plan.parent / f"{stage}_{cohort}.json").read_text())
        if result["plan_sha256"] != sha256(args.plan):
            raise ValueError("The experiment changed after scoring")
        data = result["records"]
        contrasts = [(name, "teacher") for name in data if name != "teacher"]
        if "uniform_3312" in data:
            contrasts.append(("moment_3312", "uniform_3312"))
        for name, baseline in contrasts:
            ppl, increase, low, high = relative(data[name], data[baseline])
            summary.append({"cohort": cohort, "name": name, "reference": baseline, "ppl": ppl,
                            "change_percent": increase, "lower": low, "upper": high})
        documents.extend({"cohort": cohort, "name": name, **row} for name, rows in data.items() for row in rows)
    save_table(args.plan.parent / f"{stage}.csv", summary)
    save_table(args.plan.parent / f"{stage}_per_document.csv", documents)
    candidates = {row["name"] for row in summary}
    passing = [name for name in plan["priority"] if name in candidates and all(
        row["upper"] <= 2 for row in summary if row["name"] == name and row["reference"] == "teacher"
    )]
    selected = passing[0] if passing else None
    dump(args.plan.parent / f"{stage}_decision.json", {"plan_sha256": sha256(args.plan), "selected": selected,
                                                     "all_passing": passing})
    print(stage, selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "development", "holdout", "summarize-development", "summarize-holdout"))
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--cohort")
    args = parser.parse_args()
    plan = source_plan(args.plan)
    if args.action == "export":
        export(args, plan)
    elif args.action.startswith("summarize"):
        summarize(args, plan)
    else:
        score(args, plan)
