"""Compare a matched tied-vocabulary and feed-forward budget on SmolLM2."""

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

import prepare_c4_host_holdout as c4
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import compare, normalized_inputs, source_plan
from prepare_olmo_bpe_context_risk import calibration_inputs
from report_query_frontier import save as save_table
from smollm2_context_vocab_transfer import check_runtime, score, write_tied

from drydistill.single_export import file_hash
from drydistill.single_probe import dump
from drydistill.width_search import optimal_widths


ARMS = ("teacher", "vocab_only", "uniform", "joint")
PROJECTIONS = {"gate_proj": 0, "up_proj": 0, "down_proj": 1}


def fresh_c4(plan_path):
    plan = source_plan(plan_path)
    controls = plan["fresh_c4"]
    output = Path(controls["path"])
    receipt = plan_path.parent / "fresh_c4_manifest.json"
    if output.exists() or receipt.exists():
        raise ValueError("The new held-out C4 draw is already sealed")
    c4.SALT = controls["salt"]
    c4.PER_SHARD = controls["per_shard"]
    dev = Path("data/compression_cross_domain")
    second = Path("data/query_frontier_confirmation")
    a, ta = c4.previous_hosts(dev, "wiki_c4_validation", c4.C4)
    b, tb = c4.previous_hosts(second, c4.TASK, c4.C4_SECOND)
    excluded_hosts, excluded_text = a | b, ta | tb
    previous_inputs = (dev / "wiki_c4_validation.jsonl", second / "wiki_c4_confirmation.jsonl")
    old_prefixes = {c4.text_id(text) for path in previous_inputs
                    for text in normalized_inputs(path, plan["byte_limit"]).values()}
    for folder in map(Path, controls["excluded_manifests"]):
        previous = json.loads((folder / "provenance.json").read_text())
        excluded_hosts.update(row["canonical_hostname"] for row in previous)
        excluded_text.update(row["sha256"] for row in previous)
        path = folder / "wiki_c4_confirmation.jsonl"
        old_prefixes.update(c4.text_id(text) for text in normalized_inputs(path, plan["byte_limit"]).values())
    source_files, rows, provenance = {}, [], []
    excluded_count = len(excluded_hosts)
    for index, spec in enumerate(c4.SHARDS, start=2):
        path = Path(controls["cache"]) / spec.filename
        if path.stat().st_size != spec.size or file_hash(path) != spec.sha256:
            raise ValueError(f"Local fixed C4 shard does not match the source: {path}")
        source_files[str(path)] = spec.sha256
        docs, selected = c4.pick(path, index, excluded_hosts, excluded_text)
        rows.extend({**row, "id": "smol-joint-" + row["id"]} for row in docs)
        provenance.extend({**row, "id": "smol-joint-" + row["id"]} for row in selected)
    prefixes = [row["text"].encode()[:plan["byte_limit"]].decode(errors="ignore") for row in rows]
    if len(set(prefixes)) != len(rows) or any(c4.text_id(text) in old_prefixes for text in prefixes):
        raise ValueError("The new C4 draw overlaps an earlier scored excerpt")
    native = Tokenizer.from_file(str(Path(plan["teacher"]["path"]) / "tokenizer.json"))
    if any(native.decode(e.ids, skip_special_tokens=False) != s
           for s, e in zip(prefixes, native.encode_batch(prefixes, add_special_tokens=False), strict=True)):
        raise ValueError("The fixed C4 draw is not losslessly representable by the native tokenizer")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    dump(receipt, {
        "plan_sha256": file_hash(plan_path), "source_shards": source_files, "path": str(output),
        "sha256": file_hash(output), "items": len(rows), "previous_hosts_excluded": excluded_count,
        "salt": c4.SALT, "per_shard": c4.PER_SHARD, "previous_4k_prefix_overlap": 0, "rows": provenance,
    })


@torch.inference_mode()
def gram_candidates(net, sequences, count, device):
    """Measure native block-relative deletion risks for each separate training document."""
    tokens = torch.tensor(sequences, dtype=torch.long, device=device)
    matrices, positions = [], []
    handles = []
    for block in net.model.layers:
        current = {}

        def remember_input(_module, args, cache=current):
            cache["hidden"] = args[0]

        def risk_for_block(_module, _args, outputs, cache=current, down=block.mlp.down_proj.weight, max_pool=count):
            out = outputs[0] if isinstance(outputs, tuple) else outputs
            h = cache.pop("hidden").float()
            if h.shape[:2] != tokens.shape or out.shape[:2] != tokens.shape:
                raise ValueError("All training positions must contribute independently")
            weight = down.float()
            normalizer = out.float().square().sum(-1).clamp_min(1e-12).rsqrt()
            h = h * normalizer.unsqueeze(-1)
            diagonal = h.square().mean(dim=1) * weight.square().sum(0)
            pool = diagonal.amax(dim=0).argsort(stable=True)[:max_pool]
            local = h.index_select(-1, pool)
            columns = weight.index_select(1, pool)
            input_gram = local.transpose(-1, -2) @ local / local.shape[1]
            down_gram = columns.T @ columns
            joint = (input_gram * down_gram).double()
            if not joint.isfinite().all().item():
                raise ValueError("Nonfinite document-wise joint deletion cost")
            matrices.append(joint.cpu().numpy())
            positions.append(pool.cpu().numpy())

        handles += [block.mlp.down_proj.register_forward_pre_hook(remember_input),
                    block.register_forward_hook(risk_for_block)]
    try:
        net.model(input_ids=tokens, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if len(matrices) != len(net.model.layers):
        raise ValueError("The training forward did not visit all FFNs")
    return matrices, positions


def greedy_robust(grams, pool, options):
    """Choose a common nested order using the maximum loss over the four documents."""
    remaining = np.ones(len(pool), dtype=bool)
    costs_by_doc = np.zeros(grams.shape[0], dtype=np.float64)
    diag = np.diagonal(grams, axis1=1, axis2=2)
    cumulative = np.zeros_like(diag)
    chosen, curves = [], [costs_by_doc.tolist()]
    for step in range(1, max(options) + 1):
        totals = costs_by_doc[:, None] + diag + 2 * cumulative
        robust = totals.max(axis=0)
        index = int(np.lexsort((pool, np.where(remaining, robust, np.inf)))[0])
        costs_by_doc = totals[:, index]
        cumulative += grams[:, index, :]
        remaining[index] = False
        chosen.append(int(pool[index]))
        if step in options:
            curves.append(costs_by_doc.tolist())
    return chosen, curves


def checked_file_set(path, names):
    return {name: file_hash(path / name) for name in names}


@torch.inference_mode()
def export(plan_path, device):
    plan = source_plan(plan_path)
    t0 = time.perf_counter()
    source = Path(plan["teacher"]["path"])
    source_cfg = json.loads((source / "config.json").read_text())
    generation = json.loads((source / "generation_config.json").read_text())
    prior = plan["vocab_only"]
    prior_map = json.loads((Path(prior["path"]) / "mapping.json").read_text())
    if any(file_hash(Path(prior["path"]) / f) != sha for f, sha in prior["files"].items()):
        raise ValueError("The original vocabulary-only entity changed")
    count, width = source_cfg["num_hidden_layers"], source_cfg["intermediate_size"]
    options = list(range(0, plan["maximum_cut_per_layer"] + 1, plan["granularity"]))
    drop = prior_map["removed_teacher_ids"][:plan["vocab_rows"]]
    removed = set(drop)
    keep = sorted(set(range(source_cfg["vocab_size"])) - removed)
    budget = plan["total_ffn_channels"]
    units = source_cfg["hidden_size"]
    if (len(removed) != len(drop) or len(prior_map["removed_teacher_ids"]) - len(drop) != budget * 3
            or plan["teacher"]["parameters"] - units * (len(drop) + budget * 3) != prior["parameters"]
            or count * plan["uniform_cut"] != budget):
        raise ValueError("The nested vocabulary and actual FFN channel counts are not budget matched")
    outputs = {arm: Path(path) for arm, path in plan["outputs"].items()}
    if any(path.exists() for path in outputs.values()):
        raise ValueError("The pre-registered candidates have already been exported")
    sequences, receipts = calibration_inputs(source / "tokenizer.json", plan["calibration"])
    net = load_checkpoint(source, device)
    check_runtime(net, plan["teacher"]["parameters"])
    torch.cuda.reset_peak_memory_stats(device)
    began = time.perf_counter()
    matrices, positions = gram_candidates(net, sequences, plan["ffn_candidate_pool"], device)
    forward_seconds = time.perf_counter() - began
    peak_memory = torch.cuda.max_memory_allocated(device)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    rankings, group_curves = zip(*(greedy_robust(g, pool, options) for g, pool in zip(matrices, positions, strict=True)))
    costs = [[max(x) for x in curve] for curve in group_curves]
    assigned = optimal_widths([options] * count, costs, budget)
    selections = {"uniform": [plan["uniform_cut"]] * count, "joint": assigned}
    state = load_file(source / "model.safetensors")
    results = {}
    for arm, cuts in selections.items():
        sliced = dict(state)
        widths = [width - n for n in cuts]
        for layer, (rank, cut) in enumerate(zip(rankings, cuts, strict=True)):
            indices = torch.tensor(sorted(set(range(width)) - set(rank[:cut])))
            for proj, dim in PROJECTIONS.items():
                name = f"model.layers.{layer}.mlp.{proj}.weight"
                sliced[name] = state[name].index_select(dim, indices)
        new_cfg = dict(source_cfg)
        if len(set(widths)) == 1:
            new_cfg["intermediate_size"] = widths[0]
        else:
            new_cfg["intermediate_sizes"] = widths
        selected_risk = [costs[layer][options.index(cut)] for layer, cut in enumerate(cuts)]
        record = {
            "arm": arm, "plan_sha256": file_hash(plan_path), "parameters": prior["parameters"],
            "original_parameters": plan["teacher"]["parameters"], "global_channels_removed": sum(cuts),
            "ffn_widths": widths, "estimated_robust_branch_risk_sum": sum(selected_risk),
            "ffn_calibration_tokens": sum(map(len, sequences)), "ffn_calibration_forwards": 1,
            "vocab_calibration_tokens": plan["calibration"]["total_tokens"], "removed_rules": 0,
            "backward_steps": 0, "unchanged_non_vocab_tensors": len(state) - 1 - 3 * sum(n > 0 for n in cuts),
            "source_vocab_checkpoint_sha256": prior["files"]["model.safetensors"],
        }
        sha = write_tied(source, outputs[arm], sliced, new_cfg, generation, keep, drop, record)
        loaded = load_checkpoint(outputs[arm], device)
        check_runtime(loaded, prior["parameters"])
        physical_widths = [layer.mlp.down_proj.weight.shape[-1] for layer in loaded.model.layers]
        if physical_widths != widths:
            raise ValueError("Physical loaded FFN widths disagree with the allocation")
        del loaded
        results[arm] = {**record, "model_sha256": sha, "physical_widths_checked": True, "tied_alias_checked": True}
    dump(plan_path.parent / "construction.json", {
        "plan_sha256": file_hash(plan_path), "training_documents": receipts, "arms": results,
        "layerwise_budget_options": options, "layerwise_four_document_curve": group_curves,
        "layerwise_nested_removed_order": rankings, "ffn_forward_seconds": forward_seconds,
        "ffn_forward_peak_allocated_bytes_including_model": peak_memory,
        "construction_seconds": time.perf_counter() - t0,
        "old_vocab_rows_restored": len(prior_map["removed_teacher_ids"]) - len(drop),
        "removed_vocab_ids": drop,
    })


def seal(plan_path, stage):
    plan = source_plan(plan_path)
    folder = plan_path.parent / stage
    evaluation = folder / "evaluation.json"
    if evaluation.exists():
        raise ValueError("This stage is already frozen")
    if stage == "holdout":
        dev = plan_path.parent / "development"
        decision = json.loads((dev / "decision.json").read_text())
        if not decision["admitted"] or decision["evaluation_sha256"] != file_hash(dev / "evaluation.json"):
            raise ValueError("The paired development gate has not admitted the fixed primary entity")
    names = ("config.json", "generation_config.json", "mapping.json", "model.safetensors", "merge_graph.json", "visibility.json")
    models = {kind: plan[kind] for kind in ("teacher", "vocab_only")}
    construction = plan_path.parent / "construction.json"
    declaration = json.loads(construction.read_text())
    if declaration["plan_sha256"] != file_hash(plan_path):
        raise ValueError("The entities did not come from the pre-registered plan")
    for arm, path in plan["outputs"].items():
        files = checked_file_set(Path(path), names)
        if files["model.safetensors"] != declaration["arms"][arm]["model_sha256"]:
            raise ValueError(f"Immutable checkpoint changed: {arm}")
        models[arm] = {"path": path, "files": files, "parameters": plan["vocab_only"]["parameters"]}
    corpus = plan[stage]["corpora"]
    checks = {**plan["checksums"], str(plan_path): file_hash(plan_path)}
    if stage == "holdout":
        original = plan_path.parent / "development" / "evaluation.json"
        prior = json.loads(original.read_text())
        if models != prior["models"]:
            raise ValueError("Changed model artifacts between development and confirmation")
        fresh = plan_path.parent / "fresh_c4_manifest.json"
        receipt = json.loads(fresh.read_text())
        if receipt["sha256"] != file_hash(Path(corpus["c4_fresh"]["path"])) or receipt["plan_sha256"] != file_hash(plan_path):
            raise ValueError("The fixed new C4 draw changed")
        checks.update({str(fresh): file_hash(fresh), str(original): file_hash(original)})
    checks.update({spec["path"]: file_hash(Path(spec["path"])) for spec in corpus.values()})
    folder.mkdir(parents=True, exist_ok=True)
    dump(evaluation, {
        "corpora": corpus, "models": models, "checksums": checks,
        **{name: plan[name] for name in ("byte_limit", "context", "tokens_per_batch", "upper_bound_percent")},
    })


def summarize(path):
    spec = source_plan(path)
    folder = path.parent
    evidence = {arm: json.loads((folder / f"{arm}.json").read_text()) for arm in ARMS}
    evaluation_sha = file_hash(path)
    if any(row["plan_sha256"] != evaluation_sha or not row["tied_runtime_alias"] for row in evidence.values()):
        raise ValueError("Mismatched evaluation receipt or shared input/output storage")
    results, documents = [], []
    for cohort, meta in spec["corpora"].items():
        group = {arm: row["cohorts"][cohort] for arm, row in evidence.items()}
        pairs = [(arm, "teacher") for arm in ARMS[1:]] + [("joint", "uniform"), ("joint", "vocab_only")]
        for arm, ref in pairs:
            cur, prev = group[arm], group[ref]
            if len(cur) != meta["documents"] or any(x["utf8_sha256"] != y["utf8_sha256"]
                    for x, y in zip(cur, prev, strict=True)):
                raise ValueError(f"Data mismatch in paired cohort {cohort}")
            bits, diff, low, high = compare(cur, prev)
            results.append({"cohort": cohort, "name": arm, "reference": ref, "documents": len(cur), "bits_per_byte": bits,
                            "change_percent": diff, "lower": low, "upper": high,
                            "tokens": sum(x["tokens"] for x in cur), "reference_tokens": sum(x["tokens"] for x in prev)})
            print(cohort, arm, ref, f"{diff:+.6f}% [{low:+.6f}%, {high:+.6f}%]", flush=True)
        documents.extend({"cohort": cohort, "name": arm, **row} for arm, rows in group.items() for row in rows)
    upper = {r["cohort"]: r["upper"] for r in results if (r["name"], r["reference"]) == ("joint", "teacher")}
    if not all(math.isfinite(x) for x in upper.values()):
        raise ValueError("Invalid primary estimate")
    save_table(folder / "summary.csv", results)
    save_table(folder / "per_document.csv", documents)
    dump(folder / "decision.json", {
        "evaluation_sha256": evaluation_sha, "upper_by_cohort": upper,
        "admitted": all(x <= spec["upper_bound_percent"] for x in upper.values()),
        "threshold": spec["upper_bound_percent"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fresh-c4", "export", "seal", "score", "summarize"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--stage", choices=("development", "holdout"), default="development")
    args = parser.parse_args()
    if args.action == "fresh-c4":
        fresh_c4(args.plan)
    elif args.action == "export":
        export(args.plan, args.device)
    elif args.action == "seal":
        seal(args.plan, args.stage)
    elif args.action == "score":
        if args.arm is None:
            parser.error("--arm is required for scoring")
        score(args.plan, args.arm, args.device)
    else:
        summarize(args.plan)


if __name__ == "__main__":
    main()
