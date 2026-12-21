"""Reallocate the frozen Qwen vocabulary subspace using only separate training texts."""

import argparse
import gc
import math
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_vocab_subspace import (ASSETS, CONTROL, EMBED, FILES, PRIMARY, RANK, REPORT as ENGLISH, SUBSET,
                                         formal, hash_weight, language, model_for, read, token_hash)
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

REPORT = ENGLISH.parent / "qwen15b_multilingual_subspace"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_multilingual_subspace")
OPUS_TRAIN = Path("data/opus100_body_exchange_train/manifest.json")
OPUS_TEST = Path("data/opus100_context_rebalanced_fresh/manifest.json")
EARLY_ID, CONTEXT, WINDOWS, RIDGE = 32768, 256, 2, .5


def dataset(tokenizer, previous):
    train = read(OPUS_TRAIN)
    if train["split"] != "train":
        raise ValueError("Expected officially split OPUS training rows")
    groups, protection, train_texts, specs = {}, [], defaultdict(set), {}
    for locale, pair in train["language_pairs"].items():
        spec = train["sources"][pair]
        path = Path(spec["path"])
        if sha256(path) != spec["sha256"]:
            raise ValueError("Changed reference OPUS train snapshot")
        rows = read(path)["rows"]
        if [row["row_idx"] for row in rows] != list(range(spec["first_row_index"], spec["first_row_index"] + spec["rows"])):
            raise ValueError("Changed the official OPUS training row IDs")
        texts = [row["row"]["translation"][locale].strip() for row in rows]
        if any(not text for text in texts):
            raise ValueError("Empty OPUS training example")
        train_texts[locale].update(normalized(text) for text in texts)
        tokenized = tokenizer.encode_batch(texts, add_special_tokens=False)
        alternate = tokenizer.encode_batch([" " + text for text in texts], add_special_tokens=False)
        protection.extend(item for enc in (*tokenized, *alternate) for item in enc.ids)
        positions = tokenizer.encode("\n".join(texts), add_special_tokens=False).ids
        if len(positions) < CONTEXT * WINDOWS:
            raise ValueError("Too short an independent OPUS train snapshot")
        groups[locale] = [positions[start:start + CONTEXT] for start in range(0, CONTEXT * WINDOWS, CONTEXT)]
        specs[locale] = {"pair": pair, "source_rows": len(rows), "path": str(path), "sha256": spec["sha256"],
                         "positions_for_frequency": sum(len(value.ids) for value in tokenized),
                         "extra_space_prefix_positions": sum(len(value.ids) for value in alternate),
                         "teacher_tokens": CONTEXT * WINDOWS, "teacher_windows_sha256": token_hash(groups[locale])}
    wiki = previous["training"]
    docs = {row["id"]: row["text"] for row in read_jsonl(Path(wiki["path"]))}
    fit_ids = [row["id"] for row in wiki["documents"] if row["role"] == "fit"]
    same_fit = [tokenizer.encode(docs[key], add_special_tokens=False).ids[:384] for key in fit_ids]
    fit_records = [row for row in wiki["documents"] if row["role"] == "fit"]
    if any(token_hash(value) != row["token_sha256"] for value, row in zip(same_fit, fit_records, strict=True)):
        raise ValueError("Changed the previously frozen WikiText train leg")
    groups["en"].extend(same_fit)
    protection.extend(value for row in same_fit for value in row)
    return groups, sorted(set(protection)), specs, train_texts


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def freeze(args):
    previous = read(ENGLISH / "plan.json")
    source = Path(previous["source"])
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    groups, protected, specs, text = dataset(tokenizer, previous)
    frozen_build = read(ENGLISH / "construction.json")
    old_loaded = Path(previous["work"])
    scorer = (Path(__file__), Path("scripts/score_qwen15b_vocab_subspace.py"),
              Path("src/drydistill/qwen_vocab_subspace.py"), Path("src/drydistill/eval_run.py"),
              Path("src/drydistill/eval_score.py"))
    return {**previous, "device": args.device, "work": str(args.work),
            "prior_fixed": {str(path): sha256(path) for path in
                            (ENGLISH / "plan.json", ENGLISH / "construction.json",
                             ENGLISH / "opus_exposure/protocol.json", ENGLISH / "opus_exposure/per_document.csv",
                             ENGLISH / "opus_exposure/paired.csv")},
            "reuse_unchanged_body": str(old_loaded / CONTROL), "reuse_body_hashes": frozen_build["weights"][CONTROL],
            "old_english_same_budget": str(old_loaded / PRIMARY),
            "old_english_same_budget_hashes": frozen_build["weights"][PRIMARY],
            "training": {"opus_train": str(OPUS_TRAIN), "opus_train_sha256": sha256(OPUS_TRAIN),
                         "source": specs, "official_source_positions": sum(item["positions_for_frequency"] for item in specs.values()),
                         "new_teacher_positions": len(specs) * WINDOWS * CONTEXT,
                         "old_english_wiki_teacher_positions": sum(len(row) for row in groups["en"][WINDOWS:]),
                         "total_teacher_positions": sum(len(row) for rows in groups.values() for row in rows),
                         "training_protected_ids": len(protected), "training_protected_sha256": token_hash(protected),
                         "previous_ffn_reused_no_new_ranking": True},
            "subspace_selection": {"unchanged_rank": RANK, "unchanged_rows": SUBSET,
                                   "protected_early_logical_id": EARLY_ID, "ridge_trace_mix": RIDGE,
                                   "rule": "protect all original and space-prefix IDs in six official OPUS train "
                                   "cohorts, original Wiki fit and special/added IDs; exact aliases share protection; "
                                   "choose remaining rows of lowest norm times BPE merge-rank prior and square-root "
                                   "max document teacher probability across the six training groups; fit with "
                                   "equally weighted language state moments; no backpropagation"},
            "fixed_opus_test_manifest_sha256": sha256(OPUS_TEST),
            "code_sha256": {str(path.resolve().relative_to(Path.cwd())): sha256(path) for path in scorer}}, groups, protected, text


@torch.inference_mode()
def fit(args, plan, groups, protection):
    device = args.device
    model = load_checkpoint(Path(plan["source"]), device)
    embedding = model.lm_head.weight
    control = Path(plan["reuse_unchanged_body"])
    old_map = read(control / "mapping.json")
    logical = torch.tensor(old_map["tail_to_prototype"], device=device)
    n = old_map["physical_size"]
    full_range = torch.arange(logical.numel(), device=device)
    first = torch.full((n,), len(logical), dtype=torch.long, device=device)
    first.scatter_reduce_(0, logical, full_range, "amin")
    probabilities = torch.zeros((len(groups), n), device=device)
    metric = torch.zeros((embedding.size(1), embedding.size(1)), device=device)
    for lang_index, (lang, windows) in enumerate(groups.items()):
        states = []
        for window in windows:
            ids = torch.tensor(window, device=device)[None]
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1].contiguous()
            raw = linear(hidden, embedding).float()
            p = raw.softmax(-1).mean(0)
            physical = torch.zeros(n, device=device).scatter_add_(0, logical, p)
            probabilities[lang_index] = torch.maximum(probabilities[lang_index], physical)
            states.append(hidden.float())
        layer = torch.cat(states)
        layer /= layer.square().mean().sqrt()
        metric += layer.T @ layer / (len(groups) * layer.size(0))
        print("Multilingual fit states", lang, len(windows), len(layer), flush=True)
    metric = (1 - RIDGE) * metric + RIDGE * metric.diagonal().mean() * torch.eye(embedding.size(1), device=device)
    p_max = probabilities.amax(0)
    importance = (1 + (p_max * len(logical)).sqrt()) * (1 + (65536 / (first.float() + 1)).sqrt())
    weight = embedding[first].float()
    risk = weight.norm(dim=1) * importance
    tokenizer = Tokenizer.from_file(str(control / "tokenizer.json"))
    protected = torch.cat((logical[:EARLY_ID], logical[tokenizer.get_vocab_size(False):],
                           logical[torch.tensor(protection, device=device)]))
    risk[protected] = torch.inf
    selected = risk.argsort(stable=True)[:SUBSET].sort().values
    if not risk[selected].isfinite().all():
        raise ValueError("Not enough unprotected physical vocabulary rows")
    keep = torch.ones(n, device=device, dtype=torch.bool)
    keep[selected] = False
    dense = keep.nonzero().squeeze(1)
    lower = torch.linalg.cholesky(metric)
    weighted = (weight[selected] @ lower) * importance[selected, None].sqrt()
    eigen, axes = torch.linalg.eigh(weighted.T @ weighted)
    axis = axes[:, -RANK:].contiguous()
    basis = torch.linalg.solve_triangular(lower.T, axis, upper=True).T.contiguous()
    coeff = weight[selected] @ lower @ axis
    magnitudes = (basis.square().mean(1).sqrt() / coeff.square().mean(0).sqrt()).sqrt()
    coeff, basis = (coeff * magnitudes).to(torch.bfloat16), (basis / magnitudes[:, None]).to(torch.bfloat16)
    error = (weight[selected] - coeff.float() @ basis.float()).norm(dim=1) / weight[selected].norm(dim=1)
    remap = torch.empty_like(first)
    remap[dense] = torch.arange(len(dense), device=device)
    remap[selected] = len(dense) + torch.arange(len(selected), device=device)
    previous = read(Path(plan["old_english_same_budget"]) / "mapping.json")
    english_selected = torch.tensor(previous["subspace_original_physical_ids"], device=device)
    stats = {"protected_physical_rows": len(protected.unique()), "protected_original_english_selected_rows":
             int(torch.isin(english_selected, protected).sum()), "common_selected_with_old_arm":
             int(torch.isin(english_selected, selected).sum()), "bf16_row_relative_l2_median": float(error.median()),
             "weighted_metric_tail": float(eigen[:-RANK].sum() / eigen.sum()),
             "selected_teacher_probability_envelope_by_language":
             {lang: float(probabilities[i, selected].sum()) for i, lang in enumerate(groups)},
             "gradients": 0, "english_retained_fit": True}
    return dense.cpu(), selected.cpu(), remap[logical].cpu(), {"basis": basis.cpu(), "coefficients": coeff.cpu()}, stats


def export(args, plan, groups, protected):
    control = Path(plan["reuse_unchanged_body"])
    if any(hash_weight(control / name) != digest for name, digest in plan["reuse_body_hashes"].items()):
        raise ValueError("Changed pinned exact-vocabulary control or FFN")
    dense, selected, mapped, factors, stats = fit(args, plan, groups, protected)
    gc.collect()
    torch.cuda.empty_cache()
    exact = load_file(control / "model.safetensors")
    exact_count = sum(v.numel() for v in exact.values())
    exact[EMBED] = exact[EMBED].index_select(0, dense)
    state, path = exact, args.work / PRIMARY
    path.mkdir(exist_ok=True)
    save(path / "config.json", {**read(control / "config.json"), "vocab_size": len(dense)})
    for name in ASSETS:
        shutil.copyfile(control / name, path / name)
    for name, weights in (("model.safetensors", state), ("vocabulary.safetensors", factors)):
        target = path / name
        pending = target.with_suffix(".partial")
        save_file(weights, pending, metadata={"format": "pt"})
        pending.replace(target)
    count = 0
    for saved, reference in (("model.safetensors", state), ("vocabulary.safetensors", factors)):
        with safe_open(path / saved, framework="pt") as checkpoint:
            if set(checkpoint.keys()) != set(reference) or not all(checkpoint.get_tensor(key).view(torch.int16).equal(value.view(torch.int16))
                                                                   for key, value in reference.items()):
                raise ValueError("Physical BF16 weights changed during export")
            count += sum(math.prod(checkpoint.get_slice(key).get_shape()) for key in checkpoint.keys())
    if count != plan["parameters"][PRIMARY] or exact_count != plan["parameters"][CONTROL]:
        raise ValueError("Physical weight budget changed")
    mapping = {**read(control / "mapping.json"), "parameters": count, "plan_sha256": sha256(args.report / "plan.json"),
               "model_sha256": hash_weight(path / "model.safetensors"), "physical_size": len(dense),
               "tail_to_prototype": mapped.tolist(), "subspace_rank": RANK, "subspace_rows": SUBSET,
               "subspace_original_physical_ids": selected.tolist()}
    save(path / "mapping.json", mapping)
    link = args.work / CONTROL
    if not link.exists():
        link.symlink_to(control.resolve(), target_is_directory=True)
    if link.resolve() != control.resolve():
        raise ValueError("Changed exact FFN-matched control")
    net = model_for(args, PRIMARY)
    ids = torch.tensor(groups["hi"][0][:21], device=args.device)[None]
    result = net(ids, use_cache=True, logits_to_keep=1)
    generated = net.generate(ids, attention_mask=torch.ones_like(ids), min_new_tokens=4, max_new_tokens=4,
                             pad_token_id=151643, do_sample=False)
    if (any(getattr(net.get_input_embeddings(), field) is not getattr(net.lm_head, field)
            for field in ("weight", "basis", "coefficients")) or sum(p.numel() for p in net.parameters()) != count
            or result.logits.shape != (1, 1, 151936) or not result.logits.isfinite().all() or generated.size(1) != 25):
        raise ValueError("Failed to reproduce the original native BF16 Qwen interface")
    del net
    gc.collect()
    torch.cuda.empty_cache()
    record = {"plan_sha256": sha256(args.report / "plan.json"), "parameters": plan["parameters"],
              "weights": {PRIMARY: {name: hash_weight(path / name) for name in (*FILES, "vocabulary.safetensors")},
                          CONTROL: plan["reuse_body_hashes"]}, "native_greedy": True,
              "exact_body_tensors": len(state) - 1, "unchanged_full_logical_size": 151936, "fit_audit": stats}
    save(args.report / "construction.json", record)
    print("Multilingual physical BF16", count, record["weights"][PRIMARY]["model.safetensors"], flush=True)


@torch.inference_mode()
def opus(args, plan, train_text):
    import csv

    output = args.report / "opus"
    output.mkdir(exist_ok=True)
    if sha256(OPUS_TEST) != plan["fixed_opus_test_manifest_sha256"]:
        raise ValueError("Changed official six-language test manifest")
    test = read(OPUS_TEST)["cohorts"]
    baseline, overlap = defaultdict(dict), {}
    with (ENGLISH / "opus_exposure/per_document.csv").open() as file:
        for row in csv.DictReader(file):
            baseline[row["task"]][row["id"]] = row
    tokenizer = Tokenizer.from_file(str(args.work / PRIMARY / "tokenizer.json"))
    mapping = read(args.work / PRIMARY / "mapping.json")
    net = model_for(args, PRIMARY)
    settings = read(ENGLISH / "opus_exposure/protocol.json")["settings"]
    packing = args.work / "opus_lm_data"
    packing.mkdir(exist_ok=True)
    output_rows, per_doc = [], []
    for lang, spec in test.items():
        data = Path(spec["path"])
        if sha256(data) != spec["sha256"]:
            raise ValueError("One frozen original OPUS evaluation corpus changed")
        docs = list(read_jsonl(data))
        comparison_lines = {normalized(line) for doc in docs for line in doc["text"].splitlines() if line.strip()}
        overlap[lang] = len(comparison_lines.intersection(train_text[lang]))
        task = f"wiki_opus_{lang}"
        link = packing / f"{task}.jsonl"
        if not link.exists():
            link.symlink_to(data.resolve())
        if link.resolve() != data.resolve():
            raise ValueError("Evaluation packing dataset identity changed")
        result = score_task(net, task_inputs(packing, task, tokenizer, settings, settings, None), settings["logits_chunk"], True)
        if len(result) != spec["documents"]:
            raise ValueError("Incomplete paired language data")
        cohort = [baseline[lang][row["id"]] for row in result]
        if [int(row["tokens"]) for row in cohort] != [row["tokens"] for row in result]:
            raise ValueError("Changed exact original token targets across entities")
        original = tokenizer.encode_batch([doc["text"] for doc in docs], add_special_tokens=False)
        total = sum(len(doc.ids) for doc in original)
        hits = sum(mapping["tail_to_prototype"][i] >= mapping["physical_size"] for enc in original for i in enc.ids)
        for key, role in (("control_nll", "exact_same_ffn"), ("candidate_nll", "english_selected")):
            teacher = [{"id": value["id"], "tokens": int(value["tokens"]), "nll": float(value[key])}
                       for value in cohort]
            ppl, diff, lo, hi = relative(result, teacher)
            output_rows.append({"language": lang, "reference": role, "items": len(result), "hit_percent": 100 * hits / total,
                                "ppl": ppl, "relative_percent": diff, "lower": lo, "upper": hi})
        per_doc.extend({"language": lang, "id": row["id"], "tokens": row["tokens"], "multilingual_nll": row["nll"],
                        "exact_same_ffn_nll": prior["control_nll"], "english_selected_nll": prior["candidate_nll"]}
                       for row, prior in zip(result, cohort, strict=True))
        print("Multilingual holdout", lang, output_rows[-2]["relative_percent"], output_rows[-1]["relative_percent"], flush=True)
        csv_save(output / "summary.csv", output_rows)
        csv_save(output / "per_document.csv", per_doc)
    save(output / "audit.json", {"test_manifest_sha256": sha256(OPUS_TEST),
         "train_test_exact_normalized_sentence_overlap_checked_after_freeze": overlap,
         "roles": ["exact_same_ffn", "english_selected", "new_multilingual_selected"], "documents": len(per_doc),
         "summary_sha256": sha256(output / "summary.csv")})
    del net
    gc.collect()
    torch.cuda.empty_cache()


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan, groups, protected, train = freeze(args)
    path = args.report / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Changed frozen budget, source, selection or protocol")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    checkpoint = args.report / "construction.json"
    if not checkpoint.exists():
        export(args, plan, groups, protected)
    construction = read(checkpoint)
    if construction["plan_sha256"] != sha256(path) or any(hash_weight(args.work / arm / name) != value
            for arm, files in construction["weights"].items() for name, value in files.items()):
        raise ValueError("The candidate or fixed comparison no longer matches its physical fingerprint")
    opus(args, plan, train)
    if language(args, plan, "development"):
        language(args, plan, "independent")
    formal(args, plan, construction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    run(parser.parse_args())
