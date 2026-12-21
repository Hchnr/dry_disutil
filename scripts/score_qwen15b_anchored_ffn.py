"""Protect English C4 risk with one constrained swap at a frozen multilingual FFN budget."""

import argparse
import csv
import gc
import gzip
import json
import math
import shutil
from collections import defaultdict
from hashlib import sha256 as digest
from pathlib import Path
from urllib.parse import urlparse

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_ffn_ridge_fold import calibration, retain
from score_qwen15b_multilingual_ffn import (BASELINE, CUT, DOCS, MAX_TOKENS, OPUS_TEST, REPORT as PREVIOUS, SETTINGS,
                                           TEACHER, VALIDATION, check_rows, formal, language, text_keys, trace)
from score_qwen15b_multilingual_subspace import ENGLISH, dataset
from score_qwen15b_vocab_subspace import ASSETS, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import batches, score_task, wiki_windows

ARM, BALANCED = "anchored", "balanced_response"
REPORT = PREVIOUS.parent / "qwen15b_anchored_ffn"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_anchor_ffn")
SHA_TRAIN = "b4859470649322a0b5a2cb7f5a12b51ffca067cc09a040ba77dabc50307fe7cd"
SHA_VALID = "37c2ce46864db0b6f1fe89220ebf4ef811ea10485c8336f1712227bbbdb530e1"
REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
TRAIN_FILE, VALIDATION_FILE = "c4_train_prefix.gz", "c4_validation_shard04.gz"
WEB_TRAIN, WEB_TRAIN_LENGTH, WEB_DOCS, WEB_LENGTH = 4, 512, 128, 2048
BY_TRAIN_LANG = ("ar", "hi", "ja", "ru", "zh")
SWAP_LIMIT, RISK_CAP = 16, 1.25


def host(record):
    return (urlparse(record["url"]).hostname or "").lower().removeprefix("www.")


def old_c4_hosts_and_texts():
    folders = ("compression_cross_domain", "query_frontier_confirmation")
    files = ("wiki_c4_validation.jsonl", "wiki_c4_confirmation.jsonl")
    hosts, texts, marks = set(), set(), {}
    for shard, (name, file) in enumerate(zip(folders, files, strict=True)):
        base = Path("data") / name
        data = base / file
        selected = list(read_jsonl(data))
        indices = {int(row["id"].rsplit("-", 1)[1]) for row in selected}
        cache = base / "cache" / f"c4-validation.{shard:05d}-of-00008.json.gz"
        with gzip.open(cache, "rt", encoding="utf-8") as source:
            hosts.update(host(json.loads(line)) for i, line in enumerate(source) if i in indices)
        texts.update(digest(row["text"].strip().encode()).hexdigest() for row in selected)
        marks[str(data)] = sha256(data)
    for name in ("query_c4_host_holdout", "olmo3_reserved_c4_hosts"):
        base = Path("data") / name
        provenance = base / "provenance.json"
        data = base / "wiki_c4_confirmation.jsonl"
        hosts.update(row["canonical_hostname"] for row in read(provenance))
        texts.update(digest(row["text"].strip().encode()).hexdigest() for row in read_jsonl(data))
        marks.update({str(path): sha256(path) for path in (provenance, data)})
    return hosts, texts, marks


def web_splits(args, tok):
    train, validation = args.work / TRAIN_FILE, args.work / VALIDATION_FILE
    if sha256(train) != SHA_TRAIN or sha256(validation) != SHA_VALID or train.stat().st_size != 4194304:
        raise ValueError("Changed pinned train prefix or complete blind validation shard")
    hosts, excluded_text, refs = old_c4_hosts_and_texts()
    initial_hosts = len(hosts)
    windows, selected = [], []
    with gzip.open(train, "rt", encoding="utf-8") as source:
        for i, line in enumerate(source):
            row = json.loads(line)
            domain = host(row)
            key = digest(row["text"].strip().encode()).hexdigest()
            if not domain or domain in hosts or key in excluded_text:
                continue
            tokens = tok.encode(row["text"], add_special_tokens=False).ids[:WEB_TRAIN_LENGTH]
            if len(tokens) < WEB_TRAIN_LENGTH:
                continue
            hosts.add(domain)
            excluded_text.add(key)
            windows.append(tokens)
            selected.append({"id": f"c4-train-00004-{i:06d}", "host": domain, "text_sha256": key,
                             "token_sha256": token_hash(tokens), "positions": len(tokens)})
            if len(windows) == WEB_TRAIN:
                break
    if len(windows) != WEB_TRAIN:
        raise ValueError("Did not find the locked number of distinct C4 training hosts")
    with gzip.open(validation, "rt", encoding="utf-8") as source:
        documents = [(i, json.loads(line)) for i, line in enumerate(source)]
    documents.sort(key=lambda row: digest(f"qwen-anchored-ffn-c4-blind/{row[0]}".encode()).digest())
    test, test_records = [], []
    for i, row in documents:
        domain = host(row)
        key = digest(row["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or key in excluded_text:
            continue
        tokens = tok.encode(row["text"], add_special_tokens=False).ids[:WEB_LENGTH]
        if len(tokens) < 1024:
            continue
        name = f"c4-val-blind-04-{i:06d}"
        hosts.add(domain)
        excluded_text.add(key)
        test.append((name, tokens))
        test_records.append({"id": name, "host": domain, "text_sha256": key, "target_tokens": len(tokens) - 1,
                             "token_sha256": token_hash(tokens)})
        if len(test) == WEB_DOCS:
            break
    if len(test) != WEB_DOCS:
        raise ValueError("Insufficient blind instances from the official unused C4 shard")
    urls = {name: f"https://huggingface.co/datasets/allenai/c4/resolve/{REVISION}/en/{slug}" for name, slug in
            (("train", "c4-train.00004-of-01024.json.gz"), ("test", "c4-validation.00004-of-00008.json.gz"))}
    return {"sources": urls, "files": {str(train): SHA_TRAIN, str(validation): SHA_VALID},
            "excluded_official_c4_hosts": initial_hosts, "exclusion_references": refs,
            "train": selected, "blind_validation": test_records}, windows, test


def fresh_opus(extra, tok, train_text):
    docs, traces = {}, {}
    for lang, spec in read(VALIDATION)["cohorts"].items():
        path = Path(spec["path"])
        original = Path(extra["old_opus"][lang]["path"])
        if sha256(path) != spec["sha256"] or sha256(original) != extra["old_opus"][lang]["sha256"]:
            raise ValueError("Changed an official OPUS source")
        old_ids = {r["id"] for r in extra["new_opus"][lang]["selection"]}
        rows = list(read_jsonl(path))
        forbid = set(train_text[lang]).union(*(text_keys(r["text"]) for r in read_jsonl(original)),
                                                *(text_keys(r["text"]) for r in rows if r["id"] in old_ids))
        ranked = sorted(rows, key=lambda r: digest(f"qwen-ffn-anchor-opus-independent-v1/{r['id']}".encode()).digest())
        picked, tokens = [], []
        for row in ranked:
            if row["id"] in old_ids or forbid.intersection(text_keys(row["text"])):
                continue
            ids = tok.encode(row["text"], add_special_tokens=False).ids[:MAX_TOKENS]
            if len(ids) < 32:
                continue
            picked.append({"id": row["id"], "target_tokens": len(ids) - 1, "token_sha256": token_hash(ids)})
            tokens.append((row["id"], ids))
            if len(tokens) == DOCS:
                break
        if len(tokens) != DOCS:
            raise ValueError("No truly separate six-language OPUS sample of the fixed size")
        docs[lang], traces[lang] = {"sha256": spec["sha256"], "holdout": picked}, tokens
    return docs, traces


def freeze(args):
    prior = read(PREVIOUS / "plan.json")
    weights = read(PREVIOUS / "construction.json")
    tok = Tokenizer.from_file(str(Path(prior["source"]) / "tokenizer.json"))
    groups, _, _, train_text = dataset(tok, read(ENGLISH / "plan.json"))
    groups["en"] = groups["en"][:2]
    _, wiki = calibration(Path(prior["source"]))
    groups["wiki_en"] = wiki[:8]
    if any(token_hash(docs) != prior["training"]["token_sha256"][lang] for lang, docs in groups.items()):
        raise ValueError("Changed the frozen seven original training traces")
    web, fresh_train, c4 = web_splits(args, tok)
    opus, international = fresh_opus(prior, tok, train_text)
    refs = [PREVIOUS / p for p in ("plan.json", "construction.json", "new_opus/per_document.csv",
            "old_opus/per_document.csv", "independent/per_document.csv", "general_quality/quality_gate.csv")]
    refs += [VALIDATION, OPUS_TEST, Path(__file__), Path("scripts/score_qwen15b_multilingual_ffn.py"),
             Path("scripts/score_qwen15b_vocab_subspace.py")]
    plan = {**prior, "device": args.device, "work": str(args.work),
            "parameters": {**prior["parameters"], ARM: prior["parameters"][BALANCED]},
            "balanced_source": str(Path(prior["work"]) / BALANCED), "balanced_hashes": weights["files"][BALANCED],
            "c4_new": web, "opus_new": opus, "candidate": {"per_layer_cut": CUT, "swap_max_each_layer": SWAP_LIMIT,
              "max_absolute_worsening_train_non_english_scale": RISK_CAP,
              "c4_train_gap_fraction_to_recover": .5,
              "rule": "start from balanced mask; only swap a removed balanced-only channel to one cut by "
              "old English but retained by balanced; maximize local C4 normalized risk reduction divided by "
              "1 + positive worst fractional non-English risk change; preserve cumulative five-domain risk cap "
              "and aim halfway to old English where the old English C4 training risk is lower",
              "primary_gates": "new six-language OPUS all upper <= +2%; blind C4 and original C4/PG tested "
              "separately; original dual dev gate controls original independent; complete formal via original frozen settings"},
            "references": {str(path): sha256(path) for path in refs}}
    return plan, {**groups, "web_c4": fresh_train}, {"blind_c4": c4, **international}


def protected_swaps(english, baseline, web, languages):
    English = english.tolist()
    cuts = baseline.tolist()
    restored = torch.tensor(sorted(set(cuts) - set(English)), dtype=torch.long)
    removed = torch.tensor(sorted(set(English) - set(cuts)), dtype=torch.long)
    before = languages[:, baseline].sum(-1).clamp_min(1e-30)
    consumed = before.clone()
    web_before, web_english = float(web[baseline].sum()), float(web[english].sum())
    web_now = web_before
    target = web_before - .5 * max(0, web_before - web_english)
    swapped = []
    while web_now > target and len(swapped) < SWAP_LIMIT and len(restored):
        gain = web[restored][:, None] - web[removed][None, :]
        costs = languages[:, removed][:, None, :] - languages[:, restored][:, :, None]
        valid = (gain > 0) & ((consumed[:, None, None] + costs) <= RISK_CAP * before[:, None, None]).all(0)
        ratio = 1 + (costs / before[:, None, None]).amax(0).clamp_min(0)
        choice = (gain / ratio).masked_fill(~valid, -torch.inf)
        if not choice.isfinite().any():
            break
        r, d = divmod(int(choice.argmax()), len(removed))
        prior, current = int(restored[r]), int(removed[d])
        cuts.remove(prior)
        cuts.append(current)
        swapped.append([prior, current])
        consumed += costs[:, r, d]
        web_now -= float(gain[r, d])
        restored = restored[torch.arange(len(restored)) != r]
        removed = removed[torch.arange(len(removed)) != d]
    return sorted(cuts), {"swapped_restored_and_closed": swapped, "web_before": web_before, "web_target": target,
                          "web_after": web_now, "web_old_english": web_english,
                          "non_english_risk_ratios": dict(zip(BY_TRAIN_LANG, (consumed / before).tolist(), strict=True))}


@torch.inference_mode()
def export(args, plan, groups):
    balanced = Path(plan["balanced_source"])
    for path, records in ((balanced, plan["balanced_hashes"]), (Path(plan["old_model"]), plan["old_files"])):
        if any(hash_weight(path / name) != val for name, val in records.items()):
            raise ValueError("Changed one preregistered source weight")
    model = load_checkpoint(Path(plan["source"]), args.device)
    traces = {}
    for key, windows in groups.items():
        _, trajectories = trace(model, windows, args.device)
        traces[key] = trajectories
        print("Anchored FFN training positions", key, sum(map(len, windows)), flush=True)
    del model
    torch.cuda.empty_cache()
    old = read(PREVIOUS / "construction.json")
    records, cuts = [], []
    for i, (english, original) in enumerate(zip(old["old_ffn"], old["masks"][BALANCED], strict=True)):
        mask, detail = protected_swaps(torch.tensor(english), torch.tensor(original), traces["web_c4"][i],
                                       torch.stack([traces[lang][i] for lang in BY_TRAIN_LANG]))
        if len(set(mask)) != CUT:
            raise ValueError("The confidence-constrained swap changed FFN width")
        cuts.append(mask)
        records.append({"layer": i, **detail})
    if not any(row["swapped_restored_and_closed"] for row in records):
        raise ValueError("No authentic swap met the frozen probe rule")
    state = load_file(balanced / "model.safetensors")
    with safe_open(Path(plan["source"]) / "model.safetensors", framework="pt") as original:
        for i, positions in enumerate(cuts):
            for projection, axis in (("gate", 0), ("up", 0), ("down", 1)):
                name = f"model.layers.{i}.mlp.{projection}_proj.weight"
                state[name] = original.get_tensor(name).index_select(axis, retain(torch.tensor(positions)))
    path = args.work / ARM
    path.mkdir(exist_ok=True)
    for name in (*ASSETS, "mapping.json", "config.json", "vocabulary.safetensors"):
        shutil.copyfile(balanced / name, path / name)
    output = path / "model.safetensors"
    pending = output.with_suffix(".partial")
    save_file(state, pending, metadata={"format": "pt"})
    pending.replace(output)
    with safe_open(output, framework="pt") as body, safe_open(path / "vocabulary.safetensors", framework="pt") as vocab:
        actual = sum(math.prod(f.get_slice(k).get_shape()) for f in (body, vocab) for k in f.keys())
        if (actual != plan["parameters"][ARM] or set(body.keys()) != set(state)
                or any(not body.get_tensor(k).view(torch.int16).equal(v.view(torch.int16)) for k, v in state.items())):
            raise ValueError("The native physical result changed budget or BF16 values")
    mapping = read(path / "mapping.json")
    mapping.update(plan_sha256=sha256(args.report / "plan.json"), model_sha256=hash_weight(output))
    save(path / "mapping.json", mapping)
    new = model_for(args, ARM)
    ids = torch.tensor(groups["web_c4"][0][:13], device=args.device).unsqueeze(0)
    logits = new(ids, use_cache=True, logits_to_keep=1).logits
    if logits.shape != (1, 1, 151936) or not logits.isfinite().all() or sum(p.numel() for p in new.parameters()) != actual:
        raise ValueError("Changed native BF16 scoring/KV entry point")
    record = {"plan_sha256": sha256(args.report / "plan.json"), "is_native_bfloat16": new.dtype == torch.bfloat16,
              "files": {ARM: {name: hash_weight(path / name) for name in (*FILES, "vocabulary.safetensors")}},
              "parameters": actual, "swaps": records, "masks": cuts}
    save(args.report / "construction.json", record)
    print("Anchored physical width 8896", actual, record["files"][ARM]["model.safetensors"], flush=True)
    del new
    gc.collect()
    torch.cuda.empty_cache()


def earlier_708():
    rows = defaultdict(lambda: defaultdict(list))
    fields = {TEACHER: "teacher_nll", BASELINE: "same_vocab_english_ffn_nll", BALANCED: "balanced_response_nll"}
    with (PREVIOUS / "old_opus/per_document.csv").open() as file:
        for row in csv.DictReader(file):
            for role, key in fields.items():
                rows[row["language"]][role].append({"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row[key])})
    return {lang: {role: sorted(values, key=lambda r: r["id"]) for role, values in roles.items()} for lang, roles in rows.items()}


def score(args, plan, fresh, stage):
    report = args.report / stage
    report.mkdir(exist_ok=True)
    output = defaultdict(dict, earlier_708() if stage == "shared_opus" else {})
    roles = (ARM,) if stage == "shared_opus" else (TEACHER, BASELINE, BALANCED, ARM)
    source = Path(plan["source"])
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    locales = list(output) if stage == "shared_opus" else list(fresh)
    for role in roles:
        directory = args.work / "scores" / stage
        cache = directory / f"{role}.json"
        if cache.exists():
            scored = read(cache)
        else:
            net = load_checkpoint(source, args.device) if role == TEACHER else model_for(args, role)
            scored = {}
            for key in locales:
                if stage == "shared_opus":
                    source_data = Path(plan["old_opus"][key]["path"])
                    local = args.work / "shared_opus_data"
                    local.mkdir(exist_ok=True)
                    task = f"wiki_opus_{key}"
                    link = local / f"{task}.jsonl"
                    if not link.exists():
                        link.symlink_to(source_data.resolve())
                    if sha256(link) != plan["old_opus"][key]["sha256"]:
                        raise ValueError("The original 708 document source changed")
                    packed = task_inputs(local, task, tokenizer, SETTINGS, SETTINGS, None)
                else:
                    length = WEB_LENGTH if key == "blind_c4" else MAX_TOKENS
                    instances = [part for name, ids in fresh[key] for part in wiki_windows(name, ids, length)]
                    packed = list(batches(instances, SETTINGS["tokens_per_batch"]))
                scored[key] = score_task(net, packed, SETTINGS["logits_chunk"], True)
                expected = (plan["old_opus"][key]["documents"] if stage == "shared_opus" else len(fresh[key]))
                if len(scored[key]) != expected:
                    raise ValueError("Failed to fully score one frozen source")
                print("Anchored paired score", stage, role, key, len(scored[key]), flush=True)
            directory.mkdir(parents=True, exist_ok=True)
            save(cache, scored)
            del net
            gc.collect()
            torch.cuda.empty_cache()
        for key, values in scored.items():
            output[key][role] = values
    items, differences = [], []
    for key, outcomes in output.items():
        for role in (TEACHER, BASELINE, BALANCED):
            check_rows(outcomes[ARM], outcomes[role])
            ppl, change, low, high = relative(outcomes[ARM], outcomes[role])
            differences.append({"cohort": key, "reference": role, "items": len(outcomes[ARM]), "ppl": ppl,
                                "relative_percent": change, "lower": low, "upper": high})
        items.extend({"cohort": key, "id": row["id"], "tokens": row["tokens"],
                      **{f"{role}_nll": value[i]["nll"] for role, value in outcomes.items()}}
                     for i, row in enumerate(outcomes[ARM]))
    csv_save(report / "summary.csv", differences)
    csv_save(report / "per_document.csv", items)
    decision = {row["cohort"]: row["upper"] <= 2 for row in differences if row["reference"] == TEACHER}
    save(report / "decisions.json", decision)
    return decision


def run(args):
    args.work.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    plan, training, fresh = freeze(args)
    path = args.report / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Changed preregistered anchored FFN rules or documents")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    for name, old in ((BASELINE, plan["old_model"]), (BALANCED, plan["balanced_source"])):
        link = args.work / name
        if not link.exists():
            link.symlink_to(Path(old).resolve(), target_is_directory=True)
        if link.resolve() != Path(old).resolve():
            raise ValueError("Changed one fixed comparison")
    construction = args.report / "construction.json"
    if not construction.exists():
        export(args, plan, training)
    build = read(construction)
    if build["plan_sha256"] != sha256(path) or any(hash_weight(args.work / ARM / name) != h
                                                   for name,h in build["files"][ARM].items()):
        raise ValueError("Changed the frozen physical FFN candidate")
    score(args, plan, fresh, "new_blind")
    score(args, plan, fresh, "shared_opus")
    passed = language(args, plan, "development", [ARM])
    if passed:
        language(args, plan, "independent", passed)
    formal(args, plan, build, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", default="cuda:7", choices=("cuda:7",))
    run(parser.parse_args())
