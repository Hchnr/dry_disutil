"""Exchange half the Qwen FFN cuts for a tied, low-risk vocabulary subspace."""

import argparse
import gc
import math
import shutil
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from report_query_quality_gate import checked_runs, run as quality_report
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_ffn_kl_fold import contents, verified
from score_qwen15b_ffn_ridge_fold import capture, calibration, retain, token_hash
from score_qwen15b_tied_tail import EMBED, candidate, hash_weight, read
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import interval, paired_accuracy, read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.qwen_vocab_subspace import restore_subspace_vocabulary

PRIOR = Path("reports/query_compact/qwen15b_ffn_tied_readout")
RIDGE = Path("reports/query_compact/qwen15b_ffn_ridge_fold")
EXACT = Path("reports/query_compact/qwen15b_full_vocab_dedup")
FOLD = Path("reports/query_compact/qwen15b_ffn_kl_fold")
JOINT = Path("reports/query_compact/qwen15b_ffn_joint_mask")
REPORT = Path("reports/query_compact/qwen15b_vocab_subspace")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_tail_subspace")
TRAIN = Path("data/eval/wiki_train.jsonl")
TRAIN_MANIFEST = TRAIN.parent / "manifest.json"
PRIMARY, CONTROL, MATCHED = "subspace", "restored_ffn_control", "readout"
FIT, AUDIT, CONTEXT = 4, 4, 384
LAYERS, HIDDEN, CUT, RANK, SUBSET = 28, 1536, 64, 1024, 27264
COMMON = 8192
RIDGE_MIX = .5
ASSETS = ("tokenizer.json", "generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json")
FILES = ("config.json", "model.safetensors", "mapping.json", "tokenizer.json")


def train_windows(source, registered):
    if sha256(TRAIN) != read(TRAIN_MANIFEST)["wiki_train"]["sha256"]:
        raise ValueError("Changed original WikiText-2 training snapshot")
    blocked = {f"train-{i:04d}" for i in range(4)}
    blocked.update(row["id"] for collection in registered for row in collection)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    examples = sorted(read_jsonl(TRAIN), key=lambda row: digest(f"qwen-vocab-subspace-v1/{row['id']}".encode()).digest())
    records, windows = [], []
    for row in examples:
        if row["id"] in blocked or not row["id"].startswith("train-"):
            continue
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids[:CONTEXT]
        if len(tokens) != CONTEXT:
            continue
        records.append({"id": row["id"], "role": "fit" if len(records) < FIT else "audit",
                        "token_sha256": token_hash(tokens)})
        windows.append(tokens)
        if len(windows) == FIT + AUDIT:
            break
    if len(windows) != FIT + AUDIT:
        raise ValueError("Expected eight disjoint official training documents")
    return {"path": str(TRAIN), "sha256": sha256(TRAIN), "documents": records,
            "excluded_training_ids": sorted(blocked), "windows_sha256": token_hash(windows),
            "tokens_total": len(windows) * CONTEXT, "fit_tokens": FIT * CONTEXT,
            "audit_tokens": AUDIT * CONTEXT}, windows


def freeze(args):
    previous, ridge, exact, kl, joint = [read(root / "plan.json") for root in (PRIOR, RIDGE, EXACT, FOLD, JOINT)]
    exact_build = read(EXACT / "construction.json")
    source = Path(previous["source"])
    fresh, windows = train_windows(source, (previous["train"]["rows"], ridge["calibration"]["segments"],
                                           kl["training"]["documents"], joint["calibration"]["span"]))
    prior_root = Path(previous["work"]) / "scores"
    old_formal = read(PRIOR / "general_quality/protocol.json")
    comparisons = {"development": {}, "formal": {}}
    for task in previous["development"]:
        _, _, mark = contents(prior_root / "development", task, MATCHED)
        comparisons["development"][task] = mark
    for task in old_formal["datasets"]:
        comparisons["formal"][task] = {}
        for role in ("teacher", MATCHED):
            checked_runs(old_formal, prior_root / "formal", role, task)
            _, _, mark = contents(prior_root / "formal", task, role)
            comparisons["formal"][task][role] = mark
    refs = [root / "plan.json" for root in (PRIOR, RIDGE, EXACT, FOLD, JOINT)]
    refs += [EXACT / "construction.json", PRIOR / "general_quality/protocol.json", RIDGE / "construction.json", TRAIN_MANIFEST]
    source_files = ["scripts/compression_nll.py", "scripts/score_qwen15b_ffn_ridge_fold.py",
                    "scripts/report_query_quality_gate.py", "src/drydistill/eval_score.py",
                    "src/drydistill/qwen_vocab_subspace.py", str(Path(__file__).resolve().relative_to(Path.cwd()))]
    teacher_parameters = previous["teacher_parameters"]
    ffn = 3 * HIDDEN * CUT * LAYERS
    exact_saved = teacher_parameters - exact_build["parameters"]
    subspace_saved = SUBSET * (HIDDEN - RANK) - RANK * HIDDEN
    total = teacher_parameters - exact_saved - ffn - subspace_saved
    if total != previous["parameters"][MATCHED] or exact_build["logical_size"] != 151936:
        raise ValueError("The one frozen structure must exactly match the prior 1.549% entity")
    return {**{key: previous[key] for key in ("source", "source_sha256", "teacher_parameters", "development",
                                             "independent", "paired_ratio_upper")},
            "device": args.device, "work": str(args.work), "training": fresh, "training_rank_replay": ridge["calibration"],
            "references": {str(path): sha256(path) for path in refs},
            "code_sha256": {path: sha256(path) for path in source_files}, "comparison_cache": comparisons,
            "parameters": {PRIMARY: total, CONTROL: teacher_parameters - exact_saved - ffn},
            "dictionary": exact_build["model_path"],
            "dictionary_files": {name: exact_build[key] for name, key in
                                 (("model.safetensors", "model_sha256"), ("mapping.json", "mapping_sha256"),
                                  ("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256"))},
            "saved_parameters": {"ffn": ffn, "exact_vocabulary": exact_saved, "subspace": subspace_saved},
            "ffn": {"retained_width": 8960 - CUT, "drop_per_layer": CUT,
                    "selection": "replay original 128-channel ranking, prove its exact old indices, then remove only the first 64"},
            "vocabulary": {"protected_prefix": COMMON, "rows": SUBSET, "rank": RANK,
                           "ridge_trace_mix": RIDGE_MIX, "fit": "protect all previously common and added IDs and all "
                           "actual fit input IDs, including their exact aliases; select fixed number by norm times "
                           "1 + sqrt(vocabulary size times max per-document mean teacher probability), stable ties; "
                           "fit probability-weighted SVD in ridge-blended final-state second moment; no gradient"},
            "rules": {"strict_holdout": "both original development upper limits <= +2%",
                      "formal": "all original WikiText-2 and 14,256 choice tasks irrespective of strict development",
                      "audit": "four held-aside training windows do not affect any choice"}}, windows


def model_for(args, arm):
    path = args.work / arm
    if arm == CONTROL:
        return candidate(path, args.device, "logical")
    return restore_subspace_vocabulary(load_checkpoint(path, args.device), path)


@torch.inference_mode()
def compact_weights(inputs, train_ids, embedding, original_ids, physical_ids, added_start):
    n = physical_ids.numel()
    probs = torch.zeros(n, device=embedding.device, dtype=torch.float32)
    states = []
    for hidden in inputs:
        hidden = hidden[:-1].contiguous()
        states.append(hidden.float() / hidden.float().square().mean().sqrt())
        logits = torch.nn.functional.linear(hidden, embedding)
        mass = logits.float().softmax(dim=-1).mean(0)
        average = torch.zeros_like(probs).scatter_add_(0, original_ids, mass)
        probs = torch.maximum(probs, average)
    importance = 1 + (original_ids.numel() * probs).sqrt()
    weight = embedding.index_select(0, physical_ids).float()
    risk = weight.norm(dim=-1) * importance
    protected = torch.cat((original_ids[:COMMON], original_ids[added_start:], original_ids[train_ids.flatten()]))
    risk[protected] = torch.inf
    compressed = risk.argsort(stable=True)[:SUBSET].sort().values
    if not risk[compressed].isfinite().all():
        raise ValueError("Not enough remaining rows outside all protected IDs")
    mask = torch.ones(n, device=embedding.device, dtype=torch.bool)
    mask[compressed] = False
    dense = mask.nonzero().squeeze(1)
    selected = weight[compressed]
    fit = torch.cat(states)
    metric = fit.T @ fit / fit.size(0)
    metric = (1 - RIDGE_MIX) * metric + RIDGE_MIX * metric.diagonal().mean() * torch.eye(HIDDEN, device=fit.device)
    lower = torch.linalg.cholesky(metric)
    metric_rows = selected @ lower
    weighted = metric_rows * importance[compressed, None].sqrt()
    eigen, vectors = torch.linalg.eigh(weighted.T @ weighted)
    component = vectors[:, -RANK:].contiguous()
    coefficients = metric_rows @ component
    basis = torch.linalg.solve_triangular(lower.T, component, upper=True).T.contiguous()
    scale = (basis.square().mean(1).sqrt() / coefficients.square().mean(0).sqrt()).sqrt()
    coefficients = (coefficients * scale).to(torch.bfloat16)
    basis = (basis / scale[:, None]).to(torch.bfloat16)
    residual = selected - coefficients.float() @ basis.float()
    plain_residual = residual.square().sum(-1) / selected.square().sum(-1)
    full_reindex = torch.empty_like(physical_ids)
    full_reindex[dense] = torch.arange(dense.numel(), device=dense.device)
    full_reindex[compressed] = dense.numel() + torch.arange(compressed.numel(), device=dense.device)
    stats = {"protected_physical_rows": int(protected.unique().numel()),
             "seen_input_physical_rows_compressed": int(torch.isin(compressed, original_ids[train_ids.flatten()]).sum()),
             "compressed_fit_expected_probability_by_max_document": float(probs[compressed].sum()),
             "frobenius_error_median": float(plain_residual.median().sqrt()),
             "relative_weighted_metric_energy_error": float(((residual @ lower) * importance[compressed, None].sqrt()).square().sum()
                                                           / weighted.square().sum()),
             "relative_metric_spectrum_tail": float(eigen[:-RANK].sum() / eigen.sum())}
    return dense.cpu(), compressed.cpu(), full_reindex[original_ids].cpu(), {"basis": basis.cpu(), "coefficients": coefficients.cpu()}, stats


@torch.inference_mode()
def build(args, plan, windows):
    source, dictionary = Path(plan["source"]), Path(plan["dictionary"])
    for root, files in ((source, plan["source_sha256"]), (dictionary, plan["dictionary_files"])):
        if any(hash_weight(root / name) != value for name, value in files.items()):
            raise ValueError("One pinned physical source file changed")
    net = load_checkpoint(source, args.device)
    record, old_ids = calibration(source)
    if record != plan["training_rank_replay"]:
        raise ValueError("Original FFN ranking inputs no longer match")
    ranking, discarded, inverse, profile = capture(net, torch.tensor(old_ids, device=args.device))
    del discarded, inverse
    old_masks = read(Path(read(RIDGE / "plan.json")["work"]) / "uniform" / "mapping.json")
    ordered = [ranking[i].argsort(stable=True) for i in range(LAYERS)]
    if any(not order[:128].sort().values.equal(torch.tensor(old["dropped"]))
           for order, old in zip(ordered, old_masks["layers"], strict=True)):
        raise ValueError("The old physical FFN masks are not exactly recovered")
    ids = torch.tensor(windows, device=args.device)
    hidden = net.model(input_ids=ids, use_cache=False).last_hidden_state
    exact_map = read(dictionary / "mapping.json")
    original_ids = torch.tensor(exact_map["tail_to_prototype"], device=args.device)
    physical_ids = torch.full((exact_map["physical_size"],), original_ids.numel(), dtype=torch.long, device=args.device)
    physical_ids.scatter_reduce_(0, original_ids, torch.arange(original_ids.numel(), device=args.device), reduce="amin")
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    dense, compressed, mapped, factors, stats = compact_weights(hidden[:FIT], ids[:FIT], net.lm_head.weight,
                                                              original_ids, physical_ids, tokenizer.get_vocab_size(False))
    all_audit = []
    compressed_logical = torch.isin(original_ids, compressed.to(ids.device))
    for window, row in zip(hidden[FIT:], ids[FIT:], strict=True):
        window = window[:-1].contiguous()
        targets = row[1:]
        raw = net.lm_head(window).float()
        all_audit.append({"teacher_nll": float(cross_entropy(raw, targets)), "targets": len(targets),
                          "input_selected": int(compressed_logical[row].sum()),
                          "selected_teacher_mass": float(raw.softmax(-1)[:, compressed_logical].sum(-1).mean())})
    del net, hidden
    torch.cuda.empty_cache()
    state = load_file(source / "model.safetensors")
    with safe_open(dictionary / "model.safetensors", framework="pt") as stored:
        exact = stored.get_tensor(EMBED)
    if not exact.view(torch.int16).equal(state[EMBED].index_select(0, physical_ids.cpu()).view(torch.int16)):
        raise ValueError("The pinned exact vocabulary lost any original prototype")
    slim = {**state}
    cuts = [order[:CUT].sort().values for order in ordered]
    for layer, dropped in enumerate(cuts):
        for name, axis in (("gate", 0), ("up", 0), ("down", 1)):
            key = f"model.layers.{layer}.mlp.{name}_proj.weight"
            slim[key] = state[key].index_select(axis, retain(dropped))
    entries = {}
    for arm in (PRIMARY, CONTROL):
        path = args.work / arm
        path.mkdir(exist_ok=True)
        save(path / "config.json", {**read(source / "config.json"), "intermediate_size": 8960 - CUT,
                                   "vocab_size": len(dense) if arm == PRIMARY else len(exact)})
        for name in ASSETS:
            shutil.copyfile(source / name, path / name)
        slim[EMBED] = exact.index_select(0, dense) if arm == PRIMARY else exact
        output = path / "model.safetensors"
        pending = output.with_suffix(".partial")
        save_file(slim, pending, metadata={"format": "pt"})
        pending.replace(output)
        if arm == PRIMARY:
            output_factors = path / "vocabulary.safetensors"
            pending_factors = output_factors.with_suffix(".partial")
            save_file(factors, pending_factors, metadata={"format": "pt"})
            pending_factors.replace(output_factors)
            restored_factors = load_file(output_factors)
            if not all(restored_factors[key].view(torch.int16).equal(value.view(torch.int16))
                       for key, value in factors.items()):
                raise ValueError("Changed stored BF16 vocabulary factors")
        with safe_open(output, framework="pt") as file:
            actual = sum(math.prod(file.get_slice(key).get_shape()) for key in file.keys())
            if set(file.keys()) != set(state) or any(not file.get_tensor(k).view(torch.int16).equal(v.view(torch.int16))
                                                     for k, v in slim.items()):
                raise ValueError("Corrupted original body tensors or physical FFN slices")
        if arm == PRIMARY:
            actual += sum(value.numel() for value in restored_factors.values())
        if actual != plan["parameters"][arm]:
            raise ValueError("The true physical parameter count changed")
        mapping = {**exact_map, "parameters": actual, "plan_sha256": sha256(args.report / "plan.json"),
                   "model_sha256": hash_weight(output)}
        if arm == PRIMARY:
            mapping.update(physical_size=len(dense), tail_to_prototype=mapped.tolist(), subspace_rank=RANK,
                           subspace_rows=SUBSET, subspace_original_physical_ids=compressed.tolist())
        save(path / "mapping.json", mapping)
        entries[arm] = {name: hash_weight(path / name) for name in (*FILES, "vocabulary.safetensors")} if arm == PRIMARY else {
            name: hash_weight(path / name) for name in FILES}
        reloaded = model_for(args, arm)
        if (sum(p.numel() for p in reloaded.parameters()) != actual or reloaded.config.vocab_size != 151936
                or reloaded.get_input_embeddings().weight is not reloaded.lm_head.weight or reloaded.dtype != torch.bfloat16):
            raise ValueError("Native loading lost the physical parameter count or original tied IDs")
        if arm == PRIMARY and any(getattr(reloaded.get_input_embeddings(), name) is not getattr(reloaded.lm_head, name)
                                  for name in ("basis", "coefficients")):
            raise ValueError("Both physical factors must also be shared between input and output")
        for window, audit in zip(ids[FIT:], all_audit, strict=True):
            logits = reloaded(window.unsqueeze(0), use_cache=False).logits[0, :-1].float()
            audit[f"{arm}_nll"] = float(cross_entropy(logits, window[1:]))
        first = ids[FIT:FIT + 1, :17]
        one = reloaded(first, use_cache=True, logits_to_keep=1)
        generated = reloaded.generate(first, min_new_tokens=4, max_new_tokens=4, do_sample=False, pad_token_id=151643)
        if one.logits.shape != (1, 1, 151936) or not one.logits.isfinite().all() or generated.size(1) != 21:
            raise ValueError("Full original native output, KV and greedy paths must work")
        del reloaded
        gc.collect()
        torch.cuda.empty_cache()
        print("Qwen vocabulary budget", arm, actual, entries[arm]["model.safetensors"], flush=True)
    save(args.report / "audit.json", {"construction_gradients": 0, "replay_profile": profile,
         "new_teacher_fit_and_audit_body_calls": 1, "vocabulary_statistics": stats, "held_aside_training": all_audit})
    save(args.report / "construction.json", {"plan_sha256": sha256(args.report / "plan.json"),
         "weights": entries, "parameters": plan["parameters"], "ffn_deleted_original_indices": [x.tolist() for x in cuts],
         "unchanged_body_tensors": len(state) - 3 * LAYERS - 1, "vocabulary_decode_logical_size": 151936})


@torch.inference_mode()
def collect(args, plan, arm, stage, spec, teacher_folder):
    meta, teacher_rows = read_run(teacher_folder)
    task, settings = spec["task"], meta["protocol"]
    path = args.work / arm
    target = args.work / "scores" / stage / task / arm
    data = Path(spec["data"])
    if (sha256(data / f"{task}.jsonl") != meta["data"][task]["sha256"]
            or sha256(path / "tokenizer.json") != meta["tokenizer_sha256"]):
        raise ValueError("Changed the original evaluation data or tokenizer")
    output_meta = {key: meta[key] for key in ("protocol", "data", "tokenizer_sha256", "limit")}
    output_meta.update(alias=arm, checkpoint=str(path), parameters=plan["parameters"][arm],
                       source_hashes={name: sha256(path / name) for name in ("config.json", "mapping.json", "tokenizer.json")})
    if (target / "collected.json").exists():
        prior_meta, scores = read_run(target)
        if any(prior_meta[key] != value for key, value in output_meta.items()):
            raise ValueError("Cached evaluation differs from the frozen inputs")
        return scores[task]
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    net = model_for(args, arm)
    prepared = task_inputs(data, task, tokenizer, settings, settings, None)
    scores = score_task(net, prepared, settings["logits_chunk"], settings["fused_cross_entropy"])
    if [(r["id"], r["tokens"], r.get("label")) for r in scores] != [(r["id"], r["tokens"], r.get("label")) for r in teacher_rows[task]]:
        raise ValueError("Ordered document/question IDs and token boundaries must match the teacher")
    target.mkdir(parents=True, exist_ok=True)
    output = target / f"{task}.jsonl"
    save(output, scores, lines=True)
    save(target / "collected.json", {**output_meta, "tasks": {task: {"items": len(scores), "sha256": sha256(output)}}})
    del net
    gc.collect()
    torch.cuda.empty_cache()
    print("Qwen vocab subspace scored", stage, arm, task, len(scores), flush=True)
    return scores


def language(args, plan, stage):
    directory = args.report / stage
    directory.mkdir(exist_ok=True)
    output, items = [], []
    for spec in plan[stage].values():
        task = spec["task"]
        a, b = ("teacher_cache", "teacher_files") if stage == "development" else ("cached_teacher_reference", "cached_teacher_hashes")
        teacher = verified({"path": spec[a], "hashes": spec[b]})
        result = collect(args, plan, PRIMARY, stage, spec, teacher)
        controls = {"teacher": read_run(teacher)[1][task]}
        if stage == "development":
            controls[CONTROL] = collect(args, plan, CONTROL, stage, spec, teacher)
            controls[MATCHED] = read_run(verified(plan["comparison_cache"][stage][task]))[1][task]
        for name, rows in controls.items():
            _, delta, low, high = relative(result, rows)
            output.append({"task": task, "reference": name, "relative_percent": delta, "lower": low,
                           "upper": high, "items": len(rows)})
        items.extend({"task": task, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                      **{f"{role}_nll": rows[i]["nll"] for role, rows in controls.items()}} for i, row in enumerate(result))
        csv_save(directory / "summary.csv", output)
        csv_save(directory / "per_document.csv", items)
    limit = 100 * (plan["paired_ratio_upper"] - 1)
    passed = all(row["upper"] <= limit for row in output if row["reference"] == "teacher")
    save(directory / "decision.json", {"passed": passed, "upper_percent": limit,
         "summary_sha256": sha256(directory / "summary.csv")})
    return passed


def formal(args, plan, construction):
    prior = read(PRIOR / "general_quality/protocol.json")
    directory = args.report / "general_quality"
    directory.mkdir(exist_ok=True)
    path = directory / "protocol.json"
    protocol = {**prior, "model_paths": {"teacher": plan["source"], PRIMARY: str(args.work / PRIMARY)},
                "frozen_files": {"teacher": prior["frozen_files"]["teacher"],
                    PRIMARY: {key: {"sha256": value} for key, value in construction["weights"][PRIMARY].items()}},
                "plan_sha256": sha256(args.report / "plan.json"), "construction_sha256": sha256(args.report / "construction.json")}
    if path.exists() and read(path) != protocol:
        raise ValueError("Changed pre-declared formal scoring protocol")
    if not path.exists():
        save(path, protocol)
    results = args.work / "scores" / "formal"
    paired, macro, rng = [], [], np.random.default_rng(20261218)
    for task, spec in protocol["datasets"].items():
        teacher, matched = (verified(plan["comparison_cache"]["formal"][task][key]) for key in ("teacher", MATCHED))
        if not (results / task / "teacher").exists():
            shutil.copytree(teacher, results / task / "teacher")
        scores = collect(args, plan, PRIMARY, "formal", {**spec, "task": task}, teacher)
        old = read_run(matched)[1][task]
        if [(r["id"], r["tokens"], r.get("label")) for r in scores] != [(r["id"], r["tokens"], r.get("label")) for r in old]:
            raise ValueError("Changed paired comparison choices")
        if task == "wiki_test":
            _, delta, low, high = relative(scores, old)
        else:
            a, b = ([r["correct"] for r in values] for values in (scores, old))
            delta, sample = 100 * (np.mean(a) - np.mean(b)), paired_accuracy(a, b, 10_000, rng)
            low, high = interval(sample)
            macro.append((delta, sample))
        paired.append({"task": task, "delta": delta, "lower": low, "upper": high, "items": len(scores)})
    low, high = interval(np.mean([samples for _, samples in macro], axis=0))
    paired.append({"task": "accuracy_macro", "delta": float(np.mean([delta for delta, _ in macro])),
                   "lower": low, "upper": high, "items": sum(row["items"] for row in paired if row["task"] != "wiki_test")})
    quality_report(SimpleNamespace(protocol=path, output=directory, results=results))
    csv_save(directory / "paired_same_budget.csv", paired)


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan, windows = freeze(args)
    path = args.report / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Changed frozen Qwen tied-subspace budget or inputs")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    checkpoint = args.report / "construction.json"
    if not checkpoint.exists():
        build(args, plan, windows)
    construction = read(checkpoint)
    if construction["plan_sha256"] != sha256(path) or any(hash_weight(args.work / arm / name) != value
            for arm, files in construction["weights"].items() for name, value in files.items()):
        raise ValueError("Reloaded artifact differs from the pinned construction")
    passed = language(args, plan, "development")
    if passed:
        language(args, plan, "independent")
    formal(args, plan, construction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:0",), default="cuda:0")
    run(parser.parse_args())
