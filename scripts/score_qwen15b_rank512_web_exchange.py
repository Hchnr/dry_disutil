"""Protect web-exposed vocabulary rows at the same rank-512 Qwen budget."""

import argparse
import csv
import gc
import gzip
import json
import math
import shutil
from hashlib import sha256 as digest
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_anchored_ffn import REPORT as ANCHOR, REVISION, host, old_c4_hosts_and_texts
from score_qwen15b_ffn_kl_fold import verified
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal, language
from score_qwen15b_multilingual_subspace import ENGLISH, dataset
from score_qwen15b_rank512_subspace import ARM as CONTROL, REPORT as PRIOR
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = PRIOR.parent / "qwen15b_rank512_web_exchange"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_web_vocab_exchange")
EXACT = PRIOR.parent / "qwen15b_full_vocab_dedup"
ARM = "web_exchange"
TRAIN_FILE, VALID_FILE = "train05-prefix.gz", "validation06.gz"
TRAIN_HASH = "564751919fee6960a08958386f316d5d2fa9a16a3b901484b05d04c458870113"
VALID_HASH = "86896a9baffe0ab9df39a2901f0e515009989ca1fec9a42583d718ce16166b5a"
SWAPS, TRAIN_DOCS, TRAIN_LIMIT, TRACE_DOCS, TRACE_LIMIT, TEST_DOCS = 4096, 128, 2048, 8, 512, 128
VOCAB_PREFIX, LOGICAL_SIZE = 32768, 151936


def web_data(args, tokenizer, previous):
    train, valid = args.work / TRAIN_FILE, args.work / VALID_FILE
    if sha256(train) != TRAIN_HASH or sha256(valid) != VALID_HASH or train.stat().st_size != 8388608:
        raise ValueError("Changed pinned official C4 train prefix or verification shard")
    blocked, hashes, source_refs = old_c4_hosts_and_texts()
    anchor = read(ANCHOR / "plan.json")["c4_new"]
    earlier = previous["factorial_inputs"]["data"]["blind_c4"]["docs"]
    for row in (*anchor["train"], *anchor["blind_validation"], *earlier):
        blocked.add(row["host"])
        hashes.add(row.get("text_sha256") or row["source_text_sha256"])
    prior_count = len(blocked)
    tokens, records = [], []
    with gzip.open(train, "rt", encoding="utf-8") as file:
        for index, line in enumerate(file):
            row = json.loads(line)
            domain, h = host(row), digest(row["text"].strip().encode()).hexdigest()
            if not domain or domain in blocked or h in hashes:
                continue
            ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:TRAIN_LIMIT]
            if len(ids) < TRACE_LIMIT:
                continue
            blocked.add(domain)
            hashes.add(h)
            docs = {"id": f"c4-train-05-{index:06d}", "host": domain, "text_sha256": h, "tokens": len(ids),
                    "token_sha256": token_hash(ids)}
            records.append(docs)
            tokens.append(ids)
            if len(tokens) == TRAIN_DOCS:
                break
    if len(tokens) != TRAIN_DOCS:
        raise ValueError("Insufficient fixed distinct train hosts")
    ordered = sorted(range(len(tokens)), key=lambda i: digest(f"qwen-r512-web-trace/{records[i]['id']}".encode()).digest())
    trace = [tokens[i][:TRACE_LIMIT] for i in ordered[:TRACE_DOCS]]
    with gzip.open(valid, "rt", encoding="utf-8") as file:
        source = [(i, json.loads(line)) for i, line in enumerate(file)]
    source.sort(key=lambda row: digest(f"qwen-r512-web-valid06-v1/{row[0]}".encode()).digest())
    test, selected = [], []
    for i, row in source:
        domain, h = host(row), digest(row["text"].strip().encode()).hexdigest()
        if not domain or domain in blocked or h in hashes:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:2048]
        if len(ids) < 1024:
            continue
        blocked.add(domain)
        hashes.add(h)
        name = f"c4-val-web-06-{i:06d}"
        test.append((name, ids))
        selected.append({"id": name, "host": domain, "source_text_sha256": h,
                         "positions": len(ids)-1, "token_sha256": token_hash(ids)})
        if len(test) == TEST_DOCS:
            break
    if len(test) != TEST_DOCS:
        raise ValueError("Insufficient fresh host-excluded C4 validation documents")
    source_urls = [f"https://huggingface.co/datasets/allenai/c4/resolve/{REVISION}/en/{name}" for name in
                   ("c4-train.00005-of-01024.json.gz", "c4-validation.00006-of-00008.json.gz")]
    return {"files": {str(train): TRAIN_HASH, str(valid): VALID_HASH}, "urls": source_urls,
            "historic_excluded_hosts": prior_count, "historic_c4_sources": source_refs, "train_records": records,
            "frequency_only_positions": sum(map(len, tokens)), "trace_documents": [records[i]["id"] for i in ordered[:TRACE_DOCS]],
            "trace_token_sha256": token_hash(trace), "teacher_trace_positions": TRACE_DOCS * TRACE_LIMIT,
            "blind_records": selected}, tokens, trace, test


def freeze(args):
    prior, built = (read(PRIOR / f) for f in ("plan.json", "construction.json"))
    exact = read(EXACT / "construction.json")
    anchor = Path(prior["work"]) / CONTROL
    tok = Tokenizer.from_file(str(anchor / "tokenizer.json"))
    protection_train, old_protection, _, _ = dataset(tok, read(ENGLISH / "plan.json"))
    web_plan, text_ids, web_trace, test = web_data(args, tok, prior)
    references = [PRIOR / f for f in ("plan.json", "construction.json", "recent_confirmation/per_document.csv",
                                      "general_quality/quality_gate.csv")]
    references += [EXACT / "construction.json", ANCHOR / "plan.json", Path(__file__),
                   Path("scripts/score_qwen15b_multilingual_subspace.py"), Path("src/drydistill/eval_score.py")]
    frozen_rank512 = {}
    for stage in ("development", "independent", "formal"):
        for folder in (Path(prior["work"]) / "scores" / stage).iterdir():
            path = folder / CONTROL
            target = ("collected.json", f"{folder.name}.jsonl")
            if all((path / f).exists() for f in target):
                frozen_rank512[f"{stage}/{folder.name}"] = {"path": str(path),
                                                           "hashes": {f: sha256(path / f) for f in target}}
    plan = {**prior, "work": str(args.work), "device": args.device,
            "parameters": {ARM: built["parameters"], CONTROL: built["parameters"]},
            "fixed_rank512": str(anchor), "fixed_rank512_files": built["files"][CONTROL],
            "exact_prototypes": exact["model_path"],
            "exact_prototypes_files": {"model.safetensors": exact["model_sha256"], "mapping.json": exact["mapping_sha256"]},
            "old_heldout_raw": frozen_rank512, "new_web": web_plan,
            "old_protected_physical_data_ids_sha256": token_hash(old_protection),
            "old_teacher_trace_hashes": {l: [token_hash(w) for w in docs] for l,docs in protection_train.items()},
            "references": {str(p): sha256(p) for p in references},
            "selection": {"swap_count": SWAPS, "basis_unchanged": True,
                          "number_of_low_rows_unchanged": 27264, "rank_unchanged": 512,
                          "protected_id_floor_for_replacements": VOCAB_PREFIX,
                          "return_to_exact": "restore original BF16 prototype for the highest observed new C4 training "
                          "frequency; break by max teacher document probability times actual old rank512 L2 residual energy",
                          "new_low_rows": "exclude all seen new C4/previous OPUS and Wiki training ids, early and added ids "
                          "with exact aliases; fixed ascending residual energy after weighted projection times "
                          "1 + sqrt(total logical token count times maximum teacher document probability over web and six languages)",
                          "projection": "solve in frozen BF16 rank512 basis with equal weight web vs six-language "
                          "hidden-state second moments blended 50-50 with trace-matched identity; preserve all retained "
                          "old coefficient rows and basis out-of-sample"},
            "gate": "fresh C4+six-language teacher-relative +2% all confidence upper for original utility; "
                    "old C4 and PG confirmation always measured without loosening original criteria"}
    return plan, (protection_train, old_protection, text_ids, web_trace, test)


@torch.inference_mode()
def traces(args, plan, physical_map, num, web, old):
    model = load_checkpoint(Path(plan["source"]), args.device)
    results, metrics = {}, {}
    for domain, docs in {"web": web, **old}.items():
        probabilities = torch.zeros(num, device=args.device, dtype=torch.float32)
        second = torch.zeros((1536, 1536), device=args.device)
        for words in docs:
            x = torch.tensor(words, device=args.device)[None]
            hidden = model.model(input_ids=x, use_cache=False).last_hidden_state[0].contiguous()
            logits = model.lm_head(hidden).float()
            mass = logits.softmax(-1).mean(0)
            probabilities = torch.maximum(probabilities, torch.zeros_like(probabilities).scatter_add_(0, physical_map, mass))
            f = hidden.float() / hidden.float().square().mean().sqrt()
            second += (f.T @ f) / (len(f) * len(docs))
        results[domain], metrics[domain] = probabilities, second
        print("Vocabulary train projection sources", domain, sum(len(doc) for doc in docs), flush=True)
    del model
    torch.cuda.empty_cache()
    return results, metrics


@torch.inference_mode()
def build(args, plan, train):
    old, exact = Path(plan["fixed_rank512"]), Path(plan["exact_prototypes"])
    for path, files in ((old, plan["fixed_rank512_files"]), (exact, plan["exact_prototypes_files"])):
        if any(hash_weight(path / name) != h for name, h in files.items()):
            raise ValueError("Changed physically frozen basis or exact original vocabulary")
    old_map, exact_map = (read(path / "mapping.json") for path in (old, exact))
    device = args.device
    physical = torch.tensor(exact_map["tail_to_prototype"], device=device)
    count = exact_map["physical_size"]
    selected = torch.tensor(old_map["subspace_original_physical_ids"], device=device)
    is_low = torch.zeros(count, device=device, dtype=torch.bool)
    is_low[selected] = True
    original_dense = (~is_low).nonzero().flatten()
    ordering = torch.empty_like(is_low, dtype=torch.long)
    ordering[original_dense] = torch.arange(len(original_dense), device=device)
    ordering[selected] = len(original_dense) + torch.arange(len(selected), device=device)
    if not ordering[physical].equal(torch.tensor(old_map["tail_to_prototype"], device=device)):
        raise ValueError("The current rank512 checkpoint doesn't match the exact prototype dictionary")
    with safe_open(exact / "model.safetensors", framework="pt") as weights:
        prototypes = weights.get_tensor(EMBED).to(device)
    with safe_open(old / "model.safetensors", framework="pt") as source:
        if not source.get_tensor(EMBED).view(torch.int16).equal(prototypes[original_dense].cpu().view(torch.int16)):
            raise ValueError("An old fully stored row was not exact")
    factors = load_file(old / "vocabulary.safetensors", device=device)
    basis, coeff = factors["basis"], factors["coefficients"]
    if basis.shape != (512, 1536) or coeff.shape != (len(selected), 512) or len(selected) != 27264:
        raise ValueError("The frozen basis or low row count changed")
    train_old, protection, web_windows, trace_web, _ = train
    tokenizer = Tokenizer.from_file(str(old / "tokenizer.json"))
    probabilities, metrics = traces(args, plan, physical, count, trace_web, train_old)
    web = torch.tensor([token for ids in web_windows for token in ids], device=device)
    hits = torch.bincount(physical[web], minlength=count)
    bf16_error = prototypes[selected].float() - coeff.float() @ basis.float()
    score = probabilities["web"][selected] * bf16_error.square().sum(-1)
    # Two stable orders implement a lexicographic pair: occurrence then tail loss.
    protected_order = score.argsort(descending=True, stable=True)
    protected_order = protected_order[hits[selected[protected_order]].argsort(descending=True, stable=True)]
    restored = selected[protected_order[:SWAPS]].sort().values
    prior_protected = physical[torch.tensor(protection, device=device)]
    hard = torch.cat((physical[:VOCAB_PREFIX], physical[tokenizer.get_vocab_size(False):], prior_protected, physical[web])).unique()
    can_replace = (~is_low).clone()
    can_replace[hard] = False
    candidates = can_replace.nonzero().flatten()
    if candidates.numel() < SWAPS:
        raise ValueError("Insufficient eligible new subspace rows")
    mixed = .5 * metrics["web"] + .5 * torch.stack([v for k, v in metrics.items() if k != "web"]).mean(0)
    mixed = .5 * mixed + .5 * mixed.diagonal().mean() * torch.eye(1536, device=device)
    trans = mixed @ basis.float().T
    chol = torch.linalg.cholesky(basis.float() @ trans)
    max_probability = torch.stack(list(probabilities.values())).amax(0)
    proposed, risks = [], []
    for block in candidates.split(8192):
        x = prototypes[block].float()
        c = torch.cholesky_solve((x @ trans).T, chol).T.to(torch.bfloat16)
        e = x - c.float() @ basis.float()
        score = ((e @ mixed) * e).sum(1) * (1 + (LOGICAL_SIZE * max_probability[block]).sqrt())
        proposed.append(c)
        risks.append(score)
    choice = torch.cat(risks).argsort(stable=True)[:SWAPS]
    new_low = candidates[choice]
    adjusted = {int(row): c for row, c in zip(new_low.tolist(), torch.cat(proposed)[choice], strict=True)}
    preserve = selected[~torch.isin(selected, restored)]
    final_low = torch.cat((preserve, new_low)).sort().values
    exact_remaining = torch.ones(count, dtype=torch.bool, device=device)
    exact_remaining[final_low] = False
    exact_rows = exact_remaining.nonzero().flatten()
    final_coeff = coeff.new_empty((len(final_low), 512))
    old_slots = torch.searchsorted(final_low, preserve)
    new_slots = torch.searchsorted(final_low, new_low)
    final_coeff[old_slots] = coeff[torch.searchsorted(selected, preserve)]
    final_coeff[new_slots] = torch.stack([adjusted[int(row)] for row in new_low.tolist()])
    if not final_coeff[old_slots].view(torch.int16).equal(coeff[torch.searchsorted(selected,preserve)].view(torch.int16)):
        raise ValueError("A previously kept low row coefficient changed")
    reordered = torch.empty(count, dtype=torch.long, device=device)
    reordered[exact_rows] = torch.arange(len(exact_rows), device=device)
    reordered[final_low] = len(exact_rows) + torch.arange(len(final_low), device=device)
    # Audit the exact prototypes used before/after for every logical tokenizer ID.
    if (len(final_low) != 27264 or len(exact_rows) != 122541 or torch.isin(new_low, hard).any()
            or not (torch.cat((exact_rows, final_low))[reordered[physical]] == physical).all()):
        raise ValueError("Vocabulary exchange changed exact identities or the frozen physical row budget")
    path = args.work / ARM
    path.mkdir(exist_ok=True)
    with safe_open(old / "model.safetensors", framework="pt") as source:
        state = {key: source.get_tensor(key) for key in source.keys()}
    state[EMBED] = prototypes[exact_rows].cpu()
    tensors = {"basis": basis.cpu(), "coefficients": final_coeff.cpu()}
    output, subdata = path / "model.safetensors", path / "vocabulary.safetensors"
    for file, payload in ((output, state), (subdata, tensors)):
        temporary = file.with_suffix(".partial")
        save_file(payload, temporary, metadata={"format": "pt"})
        temporary.replace(file)
    for name in (*ASSETS, "config.json"):
        shutil.copyfile(old / name, path / name)
    hashed = hash_weight(output)
    new_map = {**old_map, "model_sha256": hashed, "tail_to_prototype": reordered[physical].tolist(),
               "subspace_original_physical_ids": final_low.tolist(), "plan_sha256": sha256(args.report / "plan.json")}
    save(path / "mapping.json", new_map)
    n = 0
    for file, check in ((output, state), (subdata, tensors)):
        with safe_open(file, framework="pt") as written:
            n += sum(math.prod(written.get_slice(key).get_shape()) for key in written.keys())
            if not all(written.get_tensor(name).view(torch.int16).equal(value.view(torch.int16)) for name, value in check.items()):
                raise ValueError("Changed one physically stored row or the stock FFN")
    if n != plan["parameters"][ARM] or not tensors["basis"].view(torch.int16).equal(basis.cpu().view(torch.int16)):
        raise ValueError("The real BF16 bitwise basis or fixed physical budget changed")
    model = model_for(args, ARM)
    proof = torch.tensor([i for i, slot in enumerate(new_map["tail_to_prototype"][:151665]) if slot >= 122541][:9],
                         device=device)[None]
    real = model(proof, use_cache=True, logits_to_keep=1)
    if (real.logits.shape != (1, 1, LOGICAL_SIZE) or not real.logits.isfinite().all()
            or sum(p.numel() for p in model.parameters()) != n or model.lm_head.basis is not model.get_input_embeddings().basis):
        raise ValueError("Failed the original all-ID Qwen BF16 entry point")
    record = {"plan_sha256": sha256(args.report / "plan.json"), "files": {
                  ARM: {f: hash_weight(path / f) for f in (*FILES, "vocabulary.safetensors")}},
              "parameters": n, "basis_bitwise_same": True, "old_low_rows_preserved": len(preserve), "swapped_rows": len(restored),
              "restored_rows_with_web_train_hits": int((hits[restored] > 0).sum()),
              "restored_web_train_positions": int(hits[restored].sum()),
              "original_low_rows_web_train_positions": int(hits[selected].sum()),
              "replacement_web_train_positions": int(hits[new_low].sum()),
              "restored_original_physical_ids": restored.tolist(), "new_low_original_physical_ids": new_low.tolist()}
    save(args.report / "construction.json", record)
    print("C4 exchange physical entity", n, hashed, "web direct hits fixed", record["restored_web_train_positions"],
          "all original low hits", record["original_low_rows_web_train_positions"], flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return record


def evaluate(args, plan, test):
    output = args.report / "fresh_and_languages"
    output.mkdir(exist_ok=True)
    prior_evidence = {}
    with (PRIOR / "recent_confirmation/per_document.csv").open() as f:
        for row in csv.DictReader(f):
            if row["cohort"] != "blind_c4":
                prior_evidence.setdefault(row["cohort"], []).append(row)
    plan_inputs = plan["factorial_inputs"]
    # The source manifest is previously locked. Old languages are confirmations;
    # only C4 shard06 is first opened at this stage.
    packed = fixed_inputs(plan_inputs)
    packed.pop("blind_c4")
    blind = [p for ident, ids in test for p in wiki_windows(ident, ids, 2048)]
    packed["fresh_c4"] = list(batches(blind, SETTINGS["tokens_per_batch"]))
    new_scores, others = {}, {}
    for name in ("teacher", CONTROL, ARM):
        model = load_checkpoint(Path(plan["source"]), args.device) if name == "teacher" else model_for(args, name)
        if name == ARM:
            for key, windows in packed.items():
                new_scores[key] = score_task(model, windows, SETTINGS["logits_chunk"], True)
                print("Web exchange paired", key, len(new_scores[key]), flush=True)
        else:
            others[name] = score_task(model, packed["fresh_c4"], SETTINGS["logits_chunk"], True)
            print("Fresh web C4 matched", name, len(others[name]), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    values, documents = [], []
    for cohort, scores in new_scores.items():
        refs = others if cohort == "fresh_c4" else {role: [{"id": row["id"], "tokens": int(row["tokens"]),
            "nll": float(row["teacher_nll" if role == "teacher" else "candidate_nll"])}
            for row in prior_evidence[cohort]] for role in ("teacher", CONTROL)}
        for role, previous in refs.items():
            check_rows(scores, previous)
            ppl, delta, low, high = relative(scores, previous)
            values.append({"cohort": cohort, "reference": role, "items": len(scores), "ppl": ppl, "relative_percent": delta,
                           "lower": low, "upper": high})
        documents.extend({"cohort": cohort, "id": row["id"], "tokens": row["tokens"], "new_nll": row["nll"],
                          **{f"{role}_nll": docs[i]["nll"] for role, docs in refs.items()}} for i, row in enumerate(scores))
    csv_save(output / "summary.csv", values)
    csv_save(output / "per_document.csv", documents)
    passed = all(row["upper"] <= 2 for row in values if row["reference"] == "teacher")
    save(output / "decisions.json", {"all_teacher_upper_percent_le_2": passed, "summary_sha256": sha256(output / "summary.csv")})
    return passed


def english(args, plan):
    language(args, plan, "development", [ARM])
    language(args, plan, "independent", [ARM])
    for stage in ("development", "independent"):
        summary = []
        for spec in plan[stage].values():
            key = spec["task"]
            rows = read_run(args.work / "scores" / stage / key / ARM)[1][key]
            prior = read_run(verified(plan["old_heldout_raw"][f"{stage}/{key}"]))[1][key]
            check_rows(rows, prior)
            _, change, lo, hi = relative(rows, prior)
            summary.append({"task": key, "items": len(rows), "relative_percent": change, "lower": lo, "upper": hi})
        csv_save(args.report / stage / "paired_same_rank.csv", summary)


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    result = freeze(args)
    plan, source = result
    lock = args.report / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Changed selection, the number of exchanges or official fresh sources")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    control = args.work / CONTROL
    if not control.exists():
        control.symlink_to(Path(plan["fixed_rank512"]).resolve(), target_is_directory=True)
    marker = args.report / "construction.json"
    record = read(marker) if marker.exists() else build(args, plan, source)
    if record["plan_sha256"] != sha256(lock) or any(hash_weight(args.work / ARM / name) != val
                                                  for name,val in record["files"][ARM].items()):
        raise ValueError("Changed frozen exchange weight bytes")
    passed = evaluate(args, plan, source[-1])
    english(args, plan)
    if passed:
        formal(args, {**plan, "old_language": plan["old_heldout_raw"]}, record, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", default="cuda:7", choices=("cuda:7",))
    run(parser.parse_args())
