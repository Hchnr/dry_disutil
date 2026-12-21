"""Freeze, export, and independently assess two exact-budget Qwen2 GQA value mappings."""

import argparse
import gc
import heapq
import json
import math
import shutil
from hashlib import file_digest
from pathlib import Path

import torch
from compression_nll import fingerprint, load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.qwen_gqa_value import load_qwen_gqa_value

SOURCE = Path("data/models/qwen-1.5b")
ORIGINAL = Path("reports/query_compact/qwen15b_ffn_moment_transfer/plan.json")
REFERENCE = Path("reports/query_compact/olmo2_bounded_axes/holdout/freeze.json")
REPORT = Path("reports/query_compact/qwen15b_gqa_value")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_gqa_value")
ARMS = ("uniform", "balanced")
TEACHER_COUNT = 1_543_714_304
LAYERS, HIDDEN, KV, GROUP, DIM = 28, 1536, 2, 6, 128
UNIFORM, MIN_WIDTH, LAYER_CAP, RIDGE = 112, 104, 40, 0.05
DROPS = LAYERS * KV * (DIM - UNIFORM)
SAVED = DROPS * (HIDDEN * (1 + GROUP) + 1)
PARAMETERS = TEACHER_COUNT - SAVED


def read(path):
    return json.loads(path.read_text())


def hash_weight(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def freeze(args):
    previous = read(ORIGINAL)
    previous_holdout = read(REFERENCE)
    cfg = read(SOURCE / "config.json")
    if ((cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_key_value_heads"], cfg["num_attention_heads"])
            != (HIDDEN, LAYERS, KV, KV * GROUP) or cfg["model_type"] != "qwen2" or not cfg["tie_word_embeddings"]
            or previous["teacher_parameters"] != TEACHER_COUNT or sha256(REFERENCE) != previous["independent_cohorts_source_sha256"]):
        raise ValueError("Expected the same native Qwen2.5-1.5B and the previously frozen independent corpora")
    source = {name: previous["files"][str(SOURCE / name)] for name in ("source.json", "config.json", "tokenizer.json", "model.safetensors")}
    if any(sha256(SOURCE / name) != digest for name, digest in source.items() if name != "model.safetensors"):
        raise ValueError("Changed official checkpoint metadata or tokenizer")
    development = {}
    for task, rule in previous["development"].items():
        folder = Path(previous["results"]) / task / "teacher"
        marker, score = folder / "collected.json", folder / f"{task}.jsonl"
        metadata, rows = read_run(folder)
        path = Path(rule["data"])
        if sha256(path / f"{task}.jsonl") != rule["sha256"] or metadata["tokenizer_sha256"] != source["tokenizer.json"]:
            raise ValueError("The old measured Qwen development teacher cache has changed")
        development[task] = {"task": task, "data": str(path), "documents": len(rows[task]),
                             "corpus_sha256": rule["sha256"], "manifest_sha256": sha256(path / "manifest.json"),
                             "teacher_cache": str(folder), "teacher_files": {name.name: sha256(name) for name in (marker, score)}}
    for spec in previous_holdout["cohorts"].values():
        base = Path(spec["data"])
        if sha256(base / "manifest.json") != spec["manifest_sha256"] or sha256(base / f"{spec['task']}.jsonl") != spec["corpus_sha256"]:
            raise ValueError("Changed original held-out text")
    code = (f"scripts/{Path(__file__).name}", "scripts/compression_nll.py", "scripts/report_query_frontier.py",
            "src/drydistill/qwen_gqa_value.py", "src/drydistill/value_compact.py", "src/drydistill/eval_data.py",
            "src/drydistill/eval_score.py", "src/drydistill/eval_run.py", "src/drydistill/eval_report.py")
    return {
        "source": str(SOURCE), "source_revision": previous["source_revision"], "source_sha256": source,
        "prior_negative_ffn_protocol_sha256": sha256(ORIGINAL), "independent_population_protocol_sha256": sha256(REFERENCE),
        "device": args.device, "work": str(args.work), "parameters": PARAMETERS, "teacher_parameters": TEACHER_COUNT,
        "saved_parameters": SAVED, "dropped_value_directions": DROPS, "per_direction_weight_and_bias_parameters": SAVED // DROPS,
        "uniform_value_rank": UNIFORM, "minimum_value_rank": MIN_WIDTH, "max_layer_dropped_directions": LAYER_CAP,
        "downstream_ridge_fraction_of_mean": RIDGE, "arms": list(ARMS),
        "method": "shared GQA value basis in pooled O-column metric, weighted by pre-attention RMS gains, preserve the learned V bias vector, balance two factors before BF16 export",
        "balanced": "layer-normalized marginal residual spectral energy; smallest current tail first, anchored per-head and per-layer widths",
        "not_modified": "Q/K, rotary embeddings, FFN, tied embedding and tokenizer",
        "calibration_tokens": 0, "teacher_forward_passes_for_construction": 0, "backward_steps": 0,
        "development": development, "independent": previous_holdout["cohorts"], "window": previous["window"],
        "bootstrap": previous["bootstrap"], "paired_ratio_upper": previous["paired_ratio_upper"],
        "decision": "each immutable arm independently needs both original development ratio upper bounds <=1.02 before original independent PG-19 and C4",
        "code_sha256": {name: sha256(name) for name in code},
    }


def basis(value, bias, output, gain):
    """Diagonalize the residual covariance after preserving the affine V offset."""
    metric = output.mT @ output
    eig, rotation = torch.linalg.eigh(metric)
    eig = eig.clamp_min(0) + RIDGE * eig.mean().clamp_min(1e-20)
    root = (rotation * eig.sqrt()[None, :]) @ rotation.mT
    inverse = (rotation * eig.rsqrt()[None, :]) @ rotation.mT
    scaled = root @ (value * gain)
    offset = root @ bias
    if not bool(offset.square().sum() > 1e-20):
        raise ValueError("Expected this official checkpoint's learned value bias to be nonzero")
    rotation, _ = torch.linalg.qr(offset[:, None], mode="complete")
    complement = rotation[:, 1:]
    residual = complement.mT @ scaled
    eigenvalues, directions = torch.linalg.eigh(residual @ residual.mT)
    scores = torch.cat(((rotation[:, :1].mT @ scaled).square().sum().reshape(1), eigenvalues.flip(0).clamp_min(0)))
    axes = torch.cat((rotation[:, :1], complement @ directions.flip(1)), dim=1)
    return axes.mT @ root, inverse @ axes, scores


def allocate(scores):
    dimension, omits = [[DIM for _ in range(KV)] for _ in range(LAYERS)], [0] * LAYERS
    budgets = scores / scores.sum((1, 2), keepdim=True)
    waiting = [(float(budgets[i, g, -1]), i, g) for i in range(LAYERS) for g in range(KV)]
    heapq.heapify(waiting)
    remaining = DROPS
    while remaining:
        if not waiting:
            raise ValueError("The frozen per-head or per-layer cap made the budget infeasible")
        _, i, g = heapq.heappop(waiting)
        if omits[i] >= LAYER_CAP:
            continue
        dimension[i][g] -= 1
        omits[i] += 1
        remaining -= 1
        if dimension[i][g] > MIN_WIDTH:
            heapq.heappush(waiting, (float(budgets[i, g, dimension[i][g] - 1]), i, g))
    return dimension


def compact(value, bias, output, factors, r):
    if r == DIM:
        return value.bfloat16(), bias.bfloat16(), output.bfloat16()
    project, recover, _ = factors
    v, b, o = project[:r] @ value, project[:r] @ bias, output @ recover[:, :r]
    energy = (v.square().sum(1) + b.square()).clamp_min(1e-30).sqrt()
    scale = (o.norm(dim=0).clamp_min(1e-20) / energy).sqrt()
    return (v * scale[:, None]).bfloat16(), (b * scale).bfloat16(), (o / scale).bfloat16()


def errors(value, bias, output, v, b, o, gain):
    narrow, original = v.double() * gain, value * gain
    small = o.double()
    expected = ((output.mT @ output) * (original @ original.mT)).sum()
    observed = ((small.mT @ small) * (narrow @ narrow.mT)).sum()
    cross = ((output.mT @ small) * (original @ narrow.mT)).sum()
    affine = output @ bias
    return (float(((expected + observed - 2 * cross).clamp_min(0) / expected).sqrt()),
            float((affine - small @ b.double()).norm() / affine.norm().clamp_min(1e-20)))


def source_layer(state, layer, device):
    root = f"model.layers.{layer}."
    stem = root + "self_attn."
    v = state[stem + "v_proj.weight"].to(device, torch.float64).reshape(KV, DIM, HIDDEN)
    b = state[stem + "v_proj.bias"].to(device, torch.float64).reshape(KV, DIM)
    o = state[stem + "o_proj.weight"].to(device, torch.float64).reshape(HIDDEN, KV, GROUP, DIM)
    output = o.permute(1, 2, 0, 3).reshape(KV, GROUP * HIDDEN, DIM)
    gain = state[root + "input_layernorm.weight"].to(device, torch.float64)
    return stem, v, b, output, gain


@torch.inference_mode()
def export(args, plan, plan_path):
    state = load_file(SOURCE / "model.safetensors")
    if sum(v.numel() for v in state.values()) != TEACHER_COUNT or "lm_head.weight" in state:
        raise ValueError("Unexpected independent teacher parameter count")
    factors = []
    for layer in range(LAYERS):
        _, value, bias, output, gain = source_layer(state, layer, args.device)
        factors.append([basis(v, b, o, gain) for v, b, o in zip(value, bias, output, strict=True)])
    scores = torch.stack([torch.stack([entry[2] for entry in layer]) for layer in factors]).cpu()
    widths = {"uniform": [[UNIFORM] * KV for _ in range(LAYERS)], "balanced": allocate(scores)}
    candidates = {}
    for arm, ranks in widths.items():
        if sum(DIM - r for layer in ranks for r in layer) != DROPS:
            raise ValueError("Wrong independently computed compact parameter budget")
        physical = dict(state)
        layer_rows = []
        for index, spec in enumerate(ranks):
            stem, value, bias, output, gain = source_layer(state, index, args.device)
            v_parts, b_parts, o_parts = [], [], []
            for group, rank in enumerate(spec):
                fact = factors[index][group]
                v, b, o = compact(value[group], bias[group], output[group], fact, rank)
                v_parts.append(v.cpu())
                b_parts.append(b.cpu())
                o_parts.append(o.reshape(GROUP, HIDDEN, rank).permute(1, 0, 2).reshape(HIDDEN, GROUP * rank).cpu())
                slope, affine = errors(value[group], bias[group], output[group], v, b, o, gain)
                layer_rows.append({"layer": index + 1, "value_group": group + 1, "rank": rank,
                                   "weighted_vo_relative_frobenius": slope, "bias_relative_frobenius": affine,
                                   "pooled_spectral_tail_fraction": float(scores[index, group, rank:].sum() / scores[index, group].sum())})
            physical[stem + "v_proj.weight"] = torch.cat(v_parts)
            physical[stem + "v_proj.bias"] = torch.cat(b_parts)
            physical[stem + "o_proj.weight"] = torch.cat(o_parts, dim=1)
        path = args.work / arm
        path.mkdir(exist_ok=True)
        save(path / "config.json", {**read(SOURCE / "config.json"), "drydistill_gqa_value_widths": ranks})
        for name in ("tokenizer.json", "generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
            shutil.copyfile(SOURCE / name, path / name)
        model = path / "model.safetensors"
        tmp = model.with_suffix(".partial")
        save_file(physical, tmp, metadata={"format": "pt"})
        tmp.replace(model)
        changed = {f"model.layers.{i}.self_attn.{label}" for i in range(LAYERS)
                   for label in ("v_proj.weight", "v_proj.bias", "o_proj.weight")}
        with safe_open(model, framework="pt") as saved:
            physical_count = sum(math.prod(saved.get_slice(name).get_shape()) for name in saved.keys())
            if physical_count != PARAMETERS or set(saved.keys()) != set(state):
                raise ValueError("Physical key tie or parameter budget changed")
            for name in saved.keys():
                expected = physical[name] if name in changed else state[name]
                if not saved.get_tensor(name).equal(expected):
                    raise ValueError(f"Unexpected physical weight in {arm}: {name}")
        net = load_qwen_gqa_value(path, args.device)
        ids = torch.arange(17, device=args.device)[None] + 87
        dense = net(ids, use_cache=False, logits_to_keep=1).logits
        native = net(ids[:, :-1], use_cache=True, logits_to_keep=1)
        cached = net(ids[:, -1:], past_key_values=native.past_key_values, use_cache=True, logits_to_keep=1)
        generated = net.generate(ids, do_sample=False, min_new_tokens=2, max_new_tokens=2)
        if not cached.logits.isfinite().all() or generated.shape[-1] != 19 or sum(p.numel() for p in net.parameters()) != PARAMETERS:
            raise ValueError("Native tied Qwen did not reload or decode from the physical value representation")
        if any(tuple(layer.values.shape[-2:]) != (17, DIM) for layer in cached.past_key_values.layers):
            raise ValueError("Expected native full-width padded values in the unchanged cache")
        receipt = {"plan_sha256": sha256(plan_path), "model_sha256": hash_weight(model), "parameters": PARAMETERS,
                   "ranks": ranks, "changed_weight_or_bias_tensors": len(changed), "unchanged_tensors": len(state) - len(changed),
                   "calibration_tokens": 0, "teacher_forward_passes_for_construction": 0,
                   "native_probe_steps": 2, "native_value_cache_width": DIM,
                   "full_vs_cached_max_logit_delta": float((dense.float() - cached.logits.float()).abs().max()),
                   "layers": layer_rows}
        save(path / "mapping.json", receipt)
        candidates[arm] = {name: sha256(path / name) for name in ("mapping.json", "config.json", "tokenizer.json")}
        candidates[arm]["model.safetensors"] = receipt["model_sha256"]
        csv_save(args.report / f"{arm}_layers.csv", layer_rows)
        print("Qwen GQA export", arm, PARAMETERS, receipt["model_sha256"], flush=True)
        del net, cached, native, generated, dense, physical
        gc.collect()
        torch.cuda.empty_cache()
    save(args.report / "construction.json", {"plan_sha256": sha256(plan_path), "candidates": candidates})


def verified_data(spec):
    folder, task = Path(spec["data"]), spec["task"]
    if sha256(folder / "manifest.json") != spec["manifest_sha256"] or sha256(folder / f"{task}.jsonl") != spec["corpus_sha256"]:
        raise ValueError(f"Changed frozen {task} data")
    return read(folder / "manifest.json")[task]


@torch.inference_mode()
def score(args, plan, stage, arms):
    groups = plan[stage]
    raw = args.work / "raw" / stage
    output = args.report / stage
    output.mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    window = plan["window"]
    corpora = {label: verified_data(spec) for label, spec in groups.items()}
    for arm in ("teacher", *arms):
        if arm == "teacher" and stage == "development":
            for label, spec in groups.items():
                source = Path(spec["teacher_cache"])
                if any(sha256(source / name) != digest for name, digest in spec["teacher_files"].items()):
                    raise ValueError("The frozen development teacher cache changed")
            continue
        checkpoint = SOURCE if arm == "teacher" else args.work / arm
        net = load_checkpoint(checkpoint, args.device) if arm == "teacher" else load_qwen_gqa_value(checkpoint, args.device)
        for label, spec in groups.items():
            task = spec["task"]
            folder = raw / label / arm
            marker = folder / "collected.json"
            if marker.is_file():
                continue
            settings = {"context_length": window["context"], "tokens_per_batch": window["tokens_per_batch"]}
            prepared = task_inputs(Path(spec["data"]), task, tokenizer, settings, settings, None)
            rows = score_task(net, prepared, window["logits_chunk"], window["fused"])
            if len(rows) != spec["documents"]:
                raise ValueError(f"Incomplete native score for {stage}/{label}/{arm}")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{task}.jsonl"
            save(path, rows, lines=True)
            save(marker, {"alias": arm, "checkpoint": str(checkpoint), "source_hashes": fingerprint(checkpoint),
                          "parameters": sum(p.numel() for p in net.parameters()), "tokenizer_sha256": plan["source_sha256"]["tokenizer.json"],
                          "protocol": {"task": task, **settings, "logits_chunk": window["logits_chunk"],
                                       "fused_cross_entropy": window["fused"], "precision": "bfloat16",
                                       "scorer": sha256("src/drydistill/eval_score.py")},
                          "data": {task: corpora[label]}, "limit": None,
                          "tasks": {task: {"items": len(rows), "sha256": sha256(path)}}})
            print("Qwen native", stage, label, arm, len(rows), flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    summary, differences, docs = [], [], []
    for label, spec in groups.items():
        task = spec["task"]
        reference = Path(spec["teacher_cache"]) if stage == "development" else raw / label / "teacher"
        ref, scores = read_run(reference)
        teacher = scores[task]
        outcomes = {"teacher": teacher}
        for arm in ("teacher", *arms):
            meta, rows = (ref, scores) if arm == "teacher" else read_run(raw / label / arm)
            identity = [(r["id"], r["tokens"]) for r in rows[task]]
            if identity != [(r["id"], r["tokens"]) for r in teacher] or any(meta[k] != ref[k] for k in ("protocol", "data", "tokenizer_sha256")):
                raise ValueError(f"Unpaired {stage}/{label}/{arm} scores")
            expected = TEACHER_COUNT if arm == "teacher" else PARAMETERS
            if meta["parameters"] != expected:
                raise ValueError(f"Wrong paired checkpoint size for {arm}")
            outcomes[arm] = rows[task]
            ppl, change, low, high = relative(rows[task], teacher)
            summary.append({"cohort": label, "arm": arm, "documents": len(identity), "tokens": sum(n for _, n in identity),
                            "parameters": expected, "ppl": ppl, "teacher_relative_percent": change, "lower": low, "upper": high})
        if set(arms) == set(ARMS):
            _, change, lo, hi = relative(outcomes["balanced"], outcomes["uniform"])
            differences.append({"cohort": label, "balanced_relative_to_uniform_percent": change, "lower": lo, "upper": hi})
        for i, row in enumerate(teacher):
            docs.append({"cohort": label, "id": row["id"], "tokens": row["tokens"],
                         **{f"{name}_nll": values[i]["nll"] for name, values in outcomes.items()}})
    csv_save(output / "summary.csv", summary)
    csv_save(output / "per_document.csv", docs)
    if differences:
        csv_save(output / "paired_same_budget.csv", differences)
    cutoff = 100 * (plan["paired_ratio_upper"] - 1)
    accepted = [arm for arm in arms if all(row["upper"] <= cutoff for row in summary if row["arm"] == arm)]
    save(output / "decision.json", {"tested": list(arms), "passed": accepted, "upper_percent_limit": cutoff,
                                    "summary_sha256": sha256(output / "summary.csv"), "per_document_sha256": sha256(output / "per_document.csv")})
    print("Qwen stage", stage, accepted, flush=True)
    return accepted


def run(args):
    plan = freeze(args)
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan_path = args.report / "plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("The frozen Qwen GQA experiment changed")
    if not plan_path.exists():
        save(plan_path, plan)
    if args.freeze_only:
        return
    if hash_weight(SOURCE / "model.safetensors") != plan["source_sha256"]["model.safetensors"]:
        raise ValueError("The official Qwen weight file changed")
    candidate_record = args.report / "construction.json"
    if not candidate_record.exists():
        export(args, plan, plan_path)
    record = read(candidate_record)
    if record["plan_sha256"] != sha256(plan_path):
        raise ValueError("The prepared Qwen models came from a different frozen plan")
    for name, files in record["candidates"].items():
        if any(hash_weight(args.work / name / file) != digest for file, digest in files.items()):
            raise ValueError(f"Changed physical checkpoint {name}")
    accepted = score(args, plan, "development", ARMS)
    if accepted:
        score(args, plan, "independent", accepted)
    else:
        print("Original +2% development rule closed the independent stage", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:6",), default="cuda:6")
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
