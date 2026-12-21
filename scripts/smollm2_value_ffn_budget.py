"""Measure two matched compact GQA value bases with the same FFN budget."""

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import compare, normalized_inputs, source_plan
from prepare_olmo_bpe_context_risk import calibration_inputs
from report_query_frontier import save as save_table
from smollm2_context_vocab_transfer import check_runtime, write_tied
from smollm2_ffn_sparse_fold import PROJECTIONS, TOKENIZER_FILES

from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.llama_value_compact import load_llama_value_compact
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


ARMS = ("teacher", "static", "conditional")


def metric_basis(second, outputs, rank, ridge):
    """Find a rank-constrained projection in a pooled downstream column metric."""
    out = outputs.double()
    metric = torch.einsum("kgod,kgoe->kde", out, out)
    eig, basis = torch.linalg.eigh(metric)
    eig = eig.clamp_min(0) + ridge * eig.mean(dim=-1, keepdim=True).clamp_min(1e-20)
    root = (basis * eig.sqrt()[:, None, :]) @ basis.mT
    inverse = (basis * eig.rsqrt()[:, None, :]) @ basis.mT
    weighted = root @ second.double() @ root
    variance, directions = torch.linalg.eigh((weighted + weighted.mT) / 2)
    chosen = directions[..., -rank:]
    projection = chosen.mT @ root
    reconstruction = inverse @ chosen
    fraction = variance[..., :-rank].clamp_min(0).sum(-1) / variance.clamp_min(0).sum(-1).clamp_min(1e-20)
    return projection.float(), reconstruction.float(), fraction.tolist()


def compact_weights(value, output, project, reconstruct):
    narrow_v = project @ value
    narrow_o = output @ reconstruct[:, None]
    scale = (narrow_o.square().sum(dim=(1, 2)).sqrt() / narrow_v.norm(dim=-1).clamp_min(1e-12)).clamp_min(1e-12).sqrt()
    return narrow_v * scale[:, :, None], narrow_o / scale[:, None, None, :], scale


@torch.inference_mode()
def value_weights(net, sequences, plan, device):
    tokens = torch.tensor(sequences, dtype=torch.long, device=device)
    kept_width = plan["value_width"]
    results, receipts, handles = {arm: {} for arm in ARMS[1:]}, [], []
    n_kv = net.config.num_key_value_heads
    groups = net.config.num_attention_heads // n_kv
    head_dim = net.config.head_dim
    for index, item in enumerate(net.model.layers):
        def capture(_module, args, attn=item.self_attn, layer=index):
            head_context = args[0].float().reshape(*tokens.shape, n_kv, groups, head_dim)
            value = attn.v_proj.weight.float().view(n_kv, head_dim, -1)
            dim = value.shape[-1]
            output = attn.o_proj.weight.float().view(dim, n_kv, groups, head_dim).permute(1, 2, 0, 3)
            mean = torch.einsum("btkhd,btkhe->kde", head_context, head_context) / (tokens.numel() * groups)
            static = value @ value.mT
            evidence = {"layer": layer}
            full = F.linear(args[0], attn.o_proj.weight).float()
            denom = full.square().sum().clamp_min(1e-20)
            for arm, moment in (("static", static), ("conditional", mean)):
                projection, reconstruction, fraction = metric_basis(moment, output, kept_width, plan["metric_ridge"])
                v, o, scale = compact_weights(value, output, projection, reconstruction)
                saved_v = v.reshape(n_kv * kept_width, dim).to(torch.bfloat16)
                saved_o = o.permute(2, 0, 1, 3).reshape(dim, n_kv * groups * kept_width).to(torch.bfloat16)
                if not saved_v.isfinite().all().item() or not saved_o.isfinite().all().item():
                    raise ValueError("Nonfinite compact weights")
                prefix = f"model.layers.{layer}.self_attn."
                results[arm][prefix + "v_proj.weight"] = saved_v.cpu()
                results[arm][prefix + "o_proj.weight"] = saved_o.cpu()
                # The rebalanced factor maps the dense head states into the stored basis.
                projected = torch.einsum("btkhd,krd->btkhr", head_context, projection * scale[:, :, None])
                proxy = F.linear(projected.flatten(-3).to(torch.bfloat16), saved_o).float()
                evidence[arm] = {"pooled_metric_tail_fraction": fraction,
                                 "train_output_relative_mse": float((proxy - full).square().sum() / denom)}
            receipts.append(evidence)

        handles.append(item.self_attn.o_proj.register_forward_pre_hook(capture))
    try:
        net.model(input_ids=tokens, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if len(receipts) != len(net.model.layers):
        raise ValueError("Incomplete calibrated value hook sequence")
    return results, receipts


@torch.inference_mode()
def runtime_probe(net, tokens, width, parameters):
    check_runtime(net, parameters)
    ids = tokens[:, :32]
    plain = net(ids, use_cache=False).logits[:, -1].float()
    pre = net(ids[:, :-1], use_cache=True)
    dynamic = net(ids[:, -1:], past_key_values=pre.past_key_values, use_cache=True)
    cache = dynamic.past_key_values
    if len(cache.layers) != len(net.model.layers) or any(
            kv.keys.shape[-2:] != (32, net.config.head_dim) or kv.values.shape[-2:] != (32, width) for kv in cache.layers
    ):
        raise ValueError("The cache did not retain true thin values and native keys")
    maximum = float((plain - dynamic.logits[:, -1].float()).abs().max())
    if not 0 <= maximum <= 0.25:
        raise ValueError(f"Full and cached BF16 outputs disagree beyond the fixed tolerance: {maximum}")
    generated = net.generate(ids, do_sample=False, min_new_tokens=2, max_new_tokens=2)
    if generated.shape[-1] != 34 or not torch.equal(ids, generated[:, :32]):
        raise ValueError("Ordinary generate did not use this physical compact checkpoint")
    return {"cache_key_width": net.config.head_dim, "cache_value_width": width,
            "cache_vs_full_max_abs_logits": maximum, "native_generate_steps": 2}


@torch.inference_mode()
def export(path, device):
    plan = source_plan(path)
    source = Path(plan["teacher"]["path"])
    config = json.loads((source / "config.json").read_text())
    generation = json.loads((source / "generation_config.json").read_text())
    if any(Path(output).exists() for output in plan["outputs"].values()):
        raise ValueError("Use registered empty paths")
    start = time.perf_counter()
    teacher = load_checkpoint(source, device)
    check_runtime(teacher, plan["teacher"]["parameters"])
    sequences, docs = calibration_inputs(source / "tokenizer.json", plan["calibration"])
    torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    patches, diagnostics = value_weights(teacher, sequences, plan, device)
    last = time.perf_counter() - begin
    peak = torch.cuda.max_memory_allocated(device)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    order = json.loads(Path(plan["frozen_ffn_order"]).read_text())["layerwise_nested_removed_order"]
    source_state = load_file(source / "model.safetensors")
    common = dict(source_state)
    width, remove = config["intermediate_size"], plan["removed_ffn_per_layer"]
    cut_receipts = []
    for layer, ranking in enumerate(order):
        gone = set(ranking[:remove])
        if len(gone) != remove or not gone <= set(range(width)):
            raise ValueError("Inconsistent registered FFN indices")
        keep = torch.tensor(sorted(set(range(width)) - gone))
        for name, axis in PROJECTIONS.items():
            key = f"model.layers.{layer}.mlp.{name}.weight"
            common[key] = source_state[key].index_select(axis, keep)
        cut_receipts.append(sorted(gone))
    config["intermediate_size"] -= remove
    config["drydistill_value_width"] = plan["value_width"]
    count = config["num_hidden_layers"]
    if len(order) != count or len(patches["conditional"]) != 2 * count:
        raise ValueError("Invalid compact checkpoint support")
    receipt = {}
    for arm, folder in plan["outputs"].items():
        target = Path(folder)
        state = common | patches[arm]
        actual = sum(t.numel() for t in state.values())
        if actual != plan["parameters"]:
            raise ValueError("The mixed V/O and FFN budget is not physically matched")
        meta = {"arm": arm, "plan_sha256": file_hash(path), "parameters": actual,
                "original_parameters": plan["teacher"]["parameters"], "calibration_positions": 2048 if arm == "conditional" else 0,
                "forward_passes_for_value_selection": int(arm == "conditional"), "backward_steps": 0,
                "value_width": plan["value_width"], "ffn_width": config["intermediate_size"]}
        sha = write_tied(source, target, state, config, generation, list(range(config["vocab_size"])), [], meta)
        for name in TOKENIZER_FILES:
            shutil.copyfile(source / name, target / name)
        net = load_llama_value_compact(target, device)
        samples = torch.tensor(sequences[:1], device=device)
        probe = runtime_probe(net, samples, plan["value_width"], plan["parameters"])
        receipt[arm] = {**meta, "weights_sha256": sha, "runtime": probe}
        del net
        torch.cuda.empty_cache()
    dump(path.parent / "construction.json", {"plan_sha256": file_hash(path), "checkpoints": receipt,
         "layer_diagnostics": diagnostics, "removed_ffn_indices": cut_receipts, "training_documents": docs,
         "value_capture_and_fit_seconds": last, "capture_peak_cuda_allocated_bytes": peak,
         "construction_seconds": time.perf_counter() - start})


def seal(path, stage):
    plan = source_plan(path)
    work = path.parent
    output = work / stage / "evaluation.json"
    if output.exists():
        raise ValueError("The evaluation is already frozen")
    receipt_path = work / "construction.json"
    measured = json.loads(receipt_path.read_text())
    if measured["plan_sha256"] != file_hash(path):
        raise ValueError("The physical entity was exported under another plan")
    models = {"teacher": plan["teacher"]}
    for arm, folder in plan["outputs"].items():
        files = ("config.json", "generation_config.json", "mapping.json", "model.safetensors", *TOKENIZER_FILES)
        fingerprints = {name: file_hash(Path(folder) / name) for name in files}
        if fingerprints["model.safetensors"] != measured["checkpoints"][arm]["weights_sha256"]:
            raise ValueError("The artifact changed after export")
        models[arm] = {"path": folder, "files": fingerprints, "parameters": plan["parameters"]}
    checks = {**plan["checksums"], str(path): file_hash(path), str(receipt_path): file_hash(receipt_path)}
    if stage == "holdout":
        prior = work / "development" / "evaluation.json"
        decision = work / "development" / "decision.json"
        item = json.loads(decision.read_text())
        if (not item["admitted"] or item["plan_sha256"] != file_hash(prior)
                or json.loads(prior.read_text())["models"] != models):
            raise ValueError("The fixed development gate did not admit this physical checkpoint")
        checks.update({str(prior): file_hash(prior), str(decision): file_hash(decision)})
    output.parent.mkdir(parents=True, exist_ok=True)
    dump(output, {"models": models, "corpora": plan[stage], "checksums": checks,
         **{key: plan[key] for key in ("context", "byte_limit", "tokens_per_batch", "upper_bound_percent")}})


@torch.inference_mode()
def score(path, arm, device):
    plan = source_plan(path)
    spec = plan["models"][arm]
    folder = Path(spec["path"])
    target = path.parent / f"{arm}.json"
    if target.exists() or any(file_hash(folder / name) != sha for name, sha in spec["files"].items()):
        raise ValueError("This arm has already been scored or differs from the frozen checkpoint")
    if file_hash(folder / "tokenizer.json") != plan["models"]["teacher"]["files"]["tokenizer.json"]:
        raise ValueError("The native tokenizer must match the true teacher")
    net = (load_checkpoint if arm == "teacher" else load_llama_value_compact)(folder, device)
    check_runtime(net, spec["parameters"])
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    results = {}
    for cohort, meta in plan["corpora"].items():
        texts = normalized_inputs(Path(meta["path"]), plan["byte_limit"])
        registered, evidence = [], {}
        items = tokenizer.encode_batch(list(texts.values()), add_special_tokens=False)
        for (doc, text), encoded in zip(texts.items(), items, strict=True):
            ids = encoded.ids
            if not ids or len(ids) + 1 > plan["context"] or tokenizer.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("The native input bytes do not fit or roundtrip")
            registered.append(next(wiki_windows(doc, [net.config.eos_token_id, *ids], plan["context"])))
            utf8 = text.encode("utf8")
            evidence[doc] = {"bytes": len(utf8), "utf8_sha256": hashlib.sha256(utf8).hexdigest()}
        rows = score_task(net, list(batches(registered, plan["tokens_per_batch"])), 4096, True)
        if len(rows) != meta["documents"] or [r["id"] for r in rows] != sorted(texts):
            raise ValueError("The fixed paired cohort was incomplete")
        results[cohort] = [{**row, **evidence[row["id"]]} for row in rows]
        print(arm, cohort, len(rows), sum(r["tokens"] for r in rows), flush=True)
    dump(target, {"plan_sha256": file_hash(path), "cohorts": results})


def summarize(path):
    plan = source_plan(path)
    runs = {arm: json.loads((path.parent / f"{arm}.json").read_text()) for arm in ARMS}
    if any(run["plan_sha256"] != file_hash(path) for run in runs.values()):
        raise ValueError("A score was produced under a different protocol")
    all_rows, docs, bounds = [], [], {}
    for name, spec in plan["corpora"].items():
        group = {arm: run["cohorts"][name] for arm, run in runs.items()}
        for current, ref in (("static", "teacher"), ("conditional", "teacher"), ("conditional", "static")):
            rows, base = group[current], group[ref]
            if len(rows) != spec["documents"] or any(a["utf8_sha256"] != b["utf8_sha256"] or a["tokens"] != b["tokens"]
                    for a, b in zip(rows, base, strict=True)):
                raise ValueError("The raw UTF-8 and native tokens did not pair")
            bits, change, low, high = compare(rows, base)
            print(name, current, ref, f"{change:+.6f}% [{low:+.6f}%, {high:+.6f}%]", flush=True)
            all_rows.append({"cohort": name, "name": current, "reference": ref, "documents": len(rows),
                             "bits_per_byte": bits, "change_percent": change, "lower": low, "upper": high})
            if (current, ref) == ("conditional", "teacher"):
                bounds[name] = high
        docs.extend({"cohort": name, "name": arm, **row} for arm, rows in group.items() for row in rows)
    threshold = plan["upper_bound_percent"]
    save_table(path.parent / "summary.csv", all_rows)
    save_table(path.parent / "per_document.csv", docs)
    dump(path.parent / "decision.json", {"plan_sha256": file_hash(path), "upper_by_cohort": bounds,
         "threshold": threshold, "admitted": all(bound <= threshold for bound in bounds.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "seal", "score", "summarize"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--stage", choices=("development", "holdout"), default="development")
    args = parser.parse_args()
    if args.action == "export":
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
