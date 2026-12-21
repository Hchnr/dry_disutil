"""Fit one shared rank512 vocabulary using fixed target and hidden metrics."""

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

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import save_file
from score_qwen15b_anchored_ffn import REPORT as ANCHOR, old_c4_hosts_and_texts, host
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal, language
from score_qwen15b_multilingual_subspace import ENGLISH, dataset
from score_qwen15b_rank512_causal_vocab import REPORT as CAUSAL
from score_qwen15b_rank512_subspace import ARM as CONTROL, REPORT as PRIOR
from score_qwen15b_rank512_web_exchange import REPORT as EXCHANGE
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy, linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = PRIOR.parent / "qwen15b_rank512_target_pca"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_rank512_target_pca")
EXACT = PRIOR.parent / "qwen15b_full_vocab_dedup"
ARM, TEACHER = "target_pca", "teacher"
SIZE, RANK, ROWS, COUNT = 151936, 512, 27264, 1505051648
DOCUMENTS, WINDOW = 128, 2048


def fresh_source(prior, web, causal, tokenizer):
    blocked, hashes, refs = old_c4_hosts_and_texts()
    anchor = read(ANCHOR / "plan.json")["c4_new"]
    folds = prior["factorial_inputs"]["data"]["blind_c4"]["docs"]
    for row in (*anchor["train"], *anchor["blind_validation"], *folds,
                *web["new_web"]["train_records"], *web["new_web"]["blind_records"], *causal["documents"]):
        blocked.add(row["host"])
        hashes.add(row.get("text_sha256") or row["source_text_sha256"])
    existing = len(blocked)
    path = Path(causal["source_c4"])
    if sha256(path) != causal["source_sha256"]:
        raise ValueError("Changed the complete pinned C4 validation shard07 file")
    with gzip.open(path, "rt", encoding="utf-8") as file:
        indexed = [(i, json.loads(line)) for i, line in enumerate(file)]
    indexed.sort(key=lambda row: digest(f"qwen-target-pca-c4-07-unopened-v1/{row[0]}".encode()).digest())
    records, windows = [], []
    for i, data in indexed:
        domain, h = host(data), digest(data["text"].strip().encode()).hexdigest()
        if not domain or domain in blocked or h in hashes:
            continue
        encoded = tokenizer.encode(data["text"], add_special_tokens=False).ids[:WINDOW]
        if len(encoded) < 1024:
            continue
        name = f"c4-val-target-pca-07-{i:06d}"
        blocked.add(domain)
        hashes.add(h)
        records.append({"id": name, "host": domain, "text_sha256": h,
                        "token_sha256": token_hash(encoded), "targets": len(encoded)-1})
        windows.append((name, encoded))
        if len(windows) == DOCUMENTS:
            break
    if len(windows) != DOCUMENTS:
        raise ValueError("Could not lock the required fresh host-disjoint C4 documents")
    return {"path": str(path), "sha256": causal["source_sha256"], "source_url": causal["source_url"],
            "prior_hosts_excluded": existing, "whole_shard_previous_report": str(CAUSAL / "plan.json"),
            "previous_c4_sources": refs, "records": records}, windows


def old_training(web, tokenizer):
    c4 = web["new_web"]
    path = next(Path(p) for p in c4["files"] if p.endswith("train05-prefix.gz"))
    if sha256(path) != c4["files"][str(path)]:
        raise ValueError("Changed the original official C4 train prefix")
    selected = c4["trace_documents"]
    traces = {}
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for i, line in enumerate(file):
            name = f"c4-train-05-{i:06d}"
            if name in selected:
                traces[name] = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False).ids[:512]
            if len(traces) == len(selected):
                break
    web_windows = [traces[name] for name in selected]
    if token_hash(web_windows) != c4["trace_token_sha256"] or any(len(row) != 512 for row in web_windows):
        raise ValueError("Changed any locked Web training trace")
    old, _, _, _ = dataset(tokenizer, read(ENGLISH / "plan.json"))
    groups = {"web": web_windows, **{name: rows[:2] for name, rows in old.items()}}
    if len(groups) != 7 or list(groups) != ["web", "en", "ar", "hi", "ja", "ru", "zh"]:
        raise ValueError("The original six training languages are fixed")
    return groups


def freeze(args):
    previous, stock = (read(PRIOR / name) for name in ("plan.json", "construction.json"))
    web = read(EXCHANGE / "plan.json")
    causal = read(CAUSAL / "plan.json")
    exact = read(EXACT / "construction.json")
    path = Path(previous["work"]) / CONTROL
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    groups = old_training(web, tok)
    fresh, inputs = fresh_source(previous, web, causal, tok)
    mapping = read(path / "mapping.json")
    if mapping["subspace_rank"] != RANK or mapping["subspace_rows"] != ROWS or stock["parameters"] != COUNT:
        raise ValueError("Changed the original 2.504521% row-rank structure")
    files = [PRIOR / p for p in ("plan.json", "construction.json", "recent_confirmation/per_document.csv",
                                 "general_quality/quality_gate.csv")]
    files += [EXACT / "construction.json", EXCHANGE / "plan.json", CAUSAL / "plan.json", Path(__file__),
              Path("scripts/score_qwen15b_multilingual_subspace.py"), Path("src/drydistill/eval_score.py")]
    old_utility = {}
    for stage in ("development", "independent", "formal"):
        for item in (Path(previous["work"]) / "scores" / stage).iterdir():
            source = item / CONTROL
            names = ("collected.json", f"{item.name}.jsonl")
            if all((source / name).is_file() for name in names):
                old_utility[f"{stage}/{item.name}"] = {"path": str(source),
                    "hashes": {name: sha256(source / name) for name in names}}
    weights = {"web": .5, **dict.fromkeys(tuple(groups)[1:], 1/12)}
    return {**previous, "device": args.device, "work": str(args.work),
            "parameters": {ARM: COUNT, CONTROL: COUNT},
            "fixed_rank512": str(path), "fixed_files": stock["files"][CONTROL],
            "exact_prototypes": exact["model_path"], "exact_prototypes_files": {
                "model.safetensors": exact["model_sha256"], "mapping.json": exact["mapping_sha256"]},
            "weights_for_domain": weights, "original_rank512_raw_scores": old_utility,
            "training_only": {name: {"token_sha256": token_hash(rows), "context_positions": sum(map(len, rows)),
                                     "valid_next_token_positions": sum(len(row)-1 for row in rows)}
                              for name, rows in groups.items()},
            "fresh_c4_shard07": fresh, "older_languages_for_confirmation": "same already-exposed 263 OPUS texts",
            "objective": {"target_row_count": ROWS, "rank": RANK, "logical_output_ids": SIZE,
                "data_hidden": "last normalized hidden state of unchanged original rank512 stock (including fixed 37-FFN)",
                "conditional_reference": "full exact teacher LM head on this same stock hidden state",
                "token_weights": "within-domain mean over all non-terminal training positions; domains Web 1/2 and "
                "EN/AR/HI/JA/RU/ZH each 1/12",
                "formula": "p_i=weighted mean sum full exact-head p over logical aliases of physical i; "
                "t_i=weighted mean teacher-forced incidence of next token at any alias of i; "
                "w_i=1+sqrt(151936*(p_i+t_i)); G=weighted uncentered training hidden second moment; "
                "H=.5G+.5*trace(G)/1536*I; E exact BF16 prototype rows in original low-rank set; "
                "minimize ||sqrt(diag(w))*(E-CB)*chol(H)||_F^2 over rank512; "
                "V top512 eigvecs of resulting weighted E^T E, C=E chol(H) V, B=V^T chol(H)^-1; "
                "balance columns and basis rows by sqrt(rms(B)/rms(C)), then save BF16 once",
                "optimization_steps": 0, "new_text_positions": 0, "replayed_context_positions": 7168,
                "same_map_no_membership_exchange": True},
            "qualification": {"fresh_c4_teacher_ci_upper_max_percent": 2, "fresh_c4_paired_rank512_ci_upper_strict_lt": 0,
                              "each_language_teacher_ci_upper_max_percent": 2,
                              "original_full_gate_run_only_if_all_above": True},
            "references": {str(file): sha256(file) for file in files}}, groups, inputs


def old_modules(args, plan):
    actual = Path(plan["fixed_rank512"])
    link = args.work / CONTROL
    if not link.exists():
        link.symlink_to(actual.resolve(), target_is_directory=True)
    if link.resolve() != actual.resolve() or any(hash_weight(actual / name) != h
                                                for name,h in plan["fixed_files"].items()):
        raise ValueError("Changed physical rank512 parent")
    return model_for(args, CONTROL)


@torch.inference_mode()
def build(args, plan, groups):
    source, stock, exact = (Path(plan[key]) for key in ("source", "fixed_rank512", "exact_prototypes"))
    for path, hashes in ((source, plan["source_sha256"]), (exact, plan["exact_prototypes_files"])):
        if any(hash_weight(path / name) != h for name,h in hashes.items()):
            raise ValueError("Changed the pre-frozen exact teacher prototype or vocabulary bytes")
    stock_model = old_modules(args, plan)
    device = args.device
    exact_info, stock_info = [read(root / "mapping.json") for root in (exact, stock)]
    physical_of = torch.tensor(exact_info["tail_to_prototype"], device=device)
    selected = torch.tensor(stock_info["subspace_original_physical_ids"], device=device)
    with safe_open(exact / "model.safetensors", framework="pt") as file:
        vectors = file.get_tensor(EMBED).index_select(0, selected.cpu()).to(device)
    with safe_open(source / "model.safetensors", framework="pt") as f:
        full_weight = f.get_tensor(EMBED).to(device)
    first = torch.full((exact_info["physical_size"],), SIZE, dtype=torch.long, device=device)
    first.scatter_reduce_(0, physical_of, torch.arange(SIZE, device=device), reduce="amin")
    if not vectors.view(torch.int16).equal(full_weight[first[selected]].view(torch.int16)):
        raise ValueError("Original low row reference does not match the full teacher exact bits")
    gram = torch.zeros((1536, 1536), device=device, dtype=torch.float32)
    full_soft, full_target = [torch.zeros(len(first), device=device, dtype=torch.float32) for _ in range(2)]
    snapshots = []
    by_domain = {}
    for domain, docs in groups.items():
        n = sum(len(row)-1 for row in docs)
        alpha = plan["weights_for_domain"][domain] / n
        domain_targets = torch.zeros_like(full_target)
        for row in docs:
            ids = torch.tensor(row, device=device)
            z = stock_model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, :-1].contiguous()
            h = z.float()
            gram += alpha * (h.T @ h)
            logits = linear(z, full_weight).float()
            mass = logits.softmax(-1).sum(0)
            full_soft.scatter_add_(0, physical_of, alpha * mass)
            target = physical_of[ids[1:]]
            counts = torch.bincount(target, minlength=len(first)).float()
            full_target += alpha * counts
            domain_targets += counts
            snapshots.append((domain, z, ids[1:]))
        by_domain[domain] = {"fit_targets": n, "low_rank_targets": int(domain_targets[selected].sum())}
        print("Target-aware PCA single frozen forward", domain, n, by_domain[domain]["low_rank_targets"], flush=True)
    w = 1 + (SIZE * (full_soft[selected] + full_target[selected])).sqrt()
    metric = .5 * gram + .5 * gram.diagonal().mean() * torch.eye(1536, device=device)
    lower = torch.linalg.cholesky(metric)
    x = vectors.float() @ lower
    z = w.sqrt()[:,None] * x
    spectrum, eig = torch.linalg.eigh(z.T @ z)
    v = eig[:, -RANK:].contiguous()
    c = x @ v
    b = torch.linalg.solve_triangular(lower.T, v, upper=True).T.contiguous()
    ratio = (b.square().mean(1).sqrt()/c.square().mean(0).sqrt()).sqrt()
    c, b = (c*ratio).to(torch.bfloat16), (b/ratio[:,None]).to(torch.bfloat16)
    old = stock_model.lm_head
    def reconstruction_loss(coeff, basis):
        error = (vectors.float()-coeff.float() @ basis.float()) @ lower
        return float((w[:,None] * error.square()).sum()/z.square().sum())
    diagnostics = {"rank512_previous_weighted_error_energy_fraction": reconstruction_loss(old.coefficients, old.basis),
                   "rank512_candidate_weighted_error_energy_fraction": reconstruction_loss(c, b),
                   "fp32_proposed_best_energy_fraction": float(spectrum[:-RANK].sum()/spectrum.sum()),
                   "weight_max": float(w.max()), "weight_median": float(w.median()),
                   "observed_low_targets_by_training_domain": by_domain}
    # Condition both projections on precisely the already computed stock hidden;
    # no extra model body pass, candidate choice, or evaluation example is used.
    conditional = defaultdict(lambda: [0.0, 0.0, 0])
    for domain, hidden, target in snapshots:
        full = linear(hidden, old.weight)
        candidate_low = linear(linear(hidden, b), c)
        candidate_logits = torch.cat((full, candidate_low), -1).index_select(-1, old.logical_rows)
        original_loss = cross_entropy(old(hidden).float(), target, reduction="sum")
        derived_loss = cross_entropy(candidate_logits.float(), target, reduction="sum")
        sums = conditional[domain]
        sums[0] += float(original_loss)
        sums[1] += float(derived_loss)
        sums[2] += len(target)
    save(args.report / "fit_audit.json", {**diagnostics,
        "cached_hidden_true_logical_bf16_scoring": {d: {"original_nll": a/n, "new_nll": b/n, "target_positions": n,
                                                       "relative_ppl_percent": 100*math.expm1((b-a)/n)}
                                                    for d,(a,b,n) in conditional.items()}})
    storage = args.work / ARM
    storage.mkdir(exist_ok=True)
    for name in (*ASSETS, "config.json"):
        shutil.copyfile(stock / name, storage / name)
    file = storage / "model.safetensors"
    if not file.exists():
        file.symlink_to((stock / "model.safetensors").resolve())
    if file.resolve() != (stock / "model.safetensors").resolve():
        raise ValueError("Changed the exact stock physical embedding/FFN checkpoint")
    temporary = storage / "vocabulary.partial"
    save_file({"basis": b.cpu(), "coefficients": c.cpu()}, temporary, metadata={"format": "pt"})
    temporary.replace(storage / "vocabulary.safetensors")
    mapping = {**stock_info, "plan_sha256": sha256(args.report / "plan.json"),
               "factor_fit": "frozen_target_hidden_metric_pca"}
    save(storage / "mapping.json", mapping)
    with safe_open(file, framework="pt") as main, safe_open(storage / "vocabulary.safetensors", framework="pt") as aux:
        count = sum(math.prod(f.get_slice(name).get_shape()) for f in (main, aux) for name in f.keys())
        if (count != COUNT or not aux.get_tensor("basis").view(torch.int16).equal(b.cpu().view(torch.int16))
                or not aux.get_tensor("coefficients").view(torch.int16).equal(c.cpu().view(torch.int16))):
            raise ValueError("Real stored BF16 factors or parameter count changed")
    del stock_model, snapshots, full_weight
    gc.collect()
    torch.cuda.empty_cache()
    new = model_for(args, ARM)
    sample = torch.tensor(groups["web"][0][:15], device=device)[None]
    logits = new(input_ids=sample, use_cache=True, logits_to_keep=1).logits
    input_vocab = new.get_input_embeddings()
    if (new.dtype != torch.bfloat16 or sum(p.numel() for p in new.parameters()) != COUNT
            or logits.shape != (1, 1, SIZE) or not logits.isfinite().all()
            or any(getattr(input_vocab, field) is not getattr(new.lm_head, field)
                   for field in ("weight", "basis", "coefficients"))):
        raise ValueError("The actual shared native vocabulary, physical parameters, or logical forward did not match")
    record = {"plan_sha256": sha256(args.report / "plan.json"), "parameters": count, "rank": RANK, "low_rows": ROWS,
              "unchanged_stock_model_tensor_file": hash_weight(file), "fit_audit_sha256": sha256(args.report / "fit_audit.json"),
              "files": {ARM: {name: hash_weight(storage / name) for name in (*FILES, "vocabulary.safetensors")}}}
    save(args.report / "construction.json", record)
    del new
    gc.collect()
    torch.cuda.empty_cache()
    print("Target-aware physical Qwen", count, record["files"][ARM]["vocabulary.safetensors"], diagnostics, flush=True)
    return record


def evaluate(args, plan, fresh):
    output = args.report / "fresh_and_languages"
    output.mkdir(exist_ok=True)
    earlier = defaultdict(list)
    with (PRIOR / "recent_confirmation/per_document.csv").open() as file:
        for row in csv.DictReader(file):
            if row["cohort"] != "blind_c4":
                earlier[row["cohort"]].append(row)
    packed = fixed_inputs(plan["factorial_inputs"])
    packed.pop("blind_c4")
    packed["fresh_c4"] = list(batches([p for name, ids in fresh for p in wiki_windows(name, ids, WINDOW)],
                                     SETTINGS["tokens_per_batch"]))
    raw = {}
    for role in (TEACHER, CONTROL, ARM):
        path = args.work / f"{role}_confirm.json"
        if path.exists():
            raw[role] = read(path)
            continue
        net = load_checkpoint(Path(plan["source"]), args.device) if role == TEACHER else model_for(args, role)
        roles = packed if role == ARM else {"fresh_c4": packed["fresh_c4"]}
        raw[role] = {}
        for cohort, batches_ in roles.items():
            raw[role][cohort] = score_task(net, batches_, SETTINGS["logits_chunk"], True)
            print("Target PCA actual BF16 confirmation", role, cohort, len(raw[role][cohort]), flush=True)
        save(path, raw[role])
        del net
        gc.collect()
        torch.cuda.empty_cache()
    records, summary = [], []
    for cohort, scores in raw[ARM].items():
        refs = ({v: raw[v][cohort] for v in (TEACHER, CONTROL)} if cohort == "fresh_c4" else
            {role: [{"id": row["id"], "tokens": int(row["tokens"]), "nll": float(
                row["teacher_nll" if role == TEACHER else "candidate_nll"])} for row in earlier[cohort]]
             for role in (TEACHER, CONTROL)})
        for role, control in refs.items():
            check_rows(scores, control)
            ppl, change, lower, upper = relative(scores, control)
            summary.append({"cohort": cohort, "reference": role, "documents": len(control), "ppl": ppl,
                            "relative_percent": change, "lower": lower, "upper": upper})
        records.extend({"cohort": cohort, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                        **{f"{role}_nll": ref[i]["nll"] for role, ref in refs.items()}} for i, row in enumerate(scores))
    csv_save(output / "summary.csv", summary)
    csv_save(output / "per_document.csv", records)
    c4_teacher = [row for row in summary if row["cohort"] == "fresh_c4" and row["reference"] == TEACHER][0]
    c4_rank512 = [row for row in summary if row["cohort"] == "fresh_c4" and row["reference"] == CONTROL][0]
    decisions = {"fresh_c4_teacher": c4_teacher["upper"] <= 2, "fresh_c4_rank512_improvement": c4_rank512["upper"] < 0,
                 "all_six_confirmation": all(row["upper"] <= 2 for row in summary if row["cohort"] != "fresh_c4"
                                             and row["reference"] == TEACHER)}
    save(output / "decisions.json", {**decisions, "formal_original_open": all(decisions.values()),
                                     "summary_sha256": sha256(output / "summary.csv")})
    print("Target PCA strict gates", decisions, flush=True)
    return all(decisions.values())


def run(args):
    args.work.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    plan, groups, new_c4 = freeze(args)
    frozen = args.report / "plan.json"
    if frozen.exists() and read(frozen) != plan:
        raise ValueError("Changed the fixed analytic candidate, code, data, or evaluation gates")
    if not frozen.exists():
        save(frozen, plan)
    if args.action == "freeze":
        return
    marker = args.report / "construction.json"
    record = read(marker) if marker.exists() else build(args, plan, groups)
    if record["plan_sha256"] != sha256(frozen) or any(hash_weight(args.work / ARM / name) != v
                                                   for name,v in record["files"][ARM].items()):
        raise ValueError("Changed or unregistered physical candidate")
    passed = evaluate(args, plan, new_c4)
    if passed:
        language(args, plan, "development", [ARM])
        language(args, plan, "independent", [ARM])
        formal(args, {**plan, "old_language": plan["original_rank512_raw_scores"]}, record, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    run(parser.parse_args())
