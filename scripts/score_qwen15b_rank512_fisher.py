"""Measure one same-rank output-Fisher coefficient update on unseen C4 hosts."""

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
from score_qwen15b_anchored_ffn import REPORT as ANCHOR, host, old_c4_hosts_and_texts
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal
from score_qwen15b_rank512_target_pca import (
    CAUSAL, COUNT, EXACT, EXCHANGE, PRIOR, RANK, ROWS, SIZE, TEACHER, WINDOW, old_training,
)
from score_qwen15b_rank512_target_pca import ARM as CONTROL, REPORT as PREVIOUS
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy, linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = PRIOR.parent / "qwen15b_rank512_fisher"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_rank512_fisher")
ARM = "fisher_coefficients"
DOCUMENTS = 128
CONTEXTS = 64
REAL_TARGET_WEIGHT = 1 / 32
RIDGE_TRACE = 1 / 4
ORDER_SALT = "qwen-rank512-fisher-shard07-untouched-v1"


def c4_complement(base, web, causal, tokenizer):
    blocked, hashes, references = old_c4_hosts_and_texts()
    anchor = read(ANCHOR / "plan.json")["c4_new"]
    groups = (anchor["train"], anchor["blind_validation"], base["factorial_inputs"]["data"]["blind_c4"]["docs"],
              web["new_web"]["train_records"], web["new_web"]["blind_records"], causal["documents"],
              base["fresh_c4_shard07"]["records"])
    for rows in groups:
        for row in rows:
            blocked.add(row["host"])
            hashes.add(row.get("text_sha256") or row["source_text_sha256"])
    blocked_count = len(blocked)
    path = Path(causal["source_c4"])
    if sha256(path) != causal["source_sha256"]:
        raise ValueError("The official C4 shard07 bytes changed")
    with gzip.open(path, "rt", encoding="utf-8") as file:
        lines = sorted(enumerate(file), key=lambda pair: digest(f"{ORDER_SALT}/{pair[0]}".encode()).digest())
    records, spans = [], []
    for number, line in lines:
        item = json.loads(line)
        domain = host(item)
        signature = digest(item["text"].strip().encode()).hexdigest()
        if not domain or domain in blocked or signature in hashes:
            continue
        tokens = tokenizer.encode(item["text"], add_special_tokens=False).ids[:WINDOW]
        if len(tokens) < 1024:
            continue
        name = f"c4-val-fisher-07-{number:06d}"
        records.append({"id": name, "host": domain, "text_sha256": signature,
                        "token_sha256": token_hash(tokens), "targets": len(tokens) - 1})
        spans.append((name, tokens))
        blocked.add(domain)
        hashes.add(signature)
        if len(spans) == DOCUMENTS:
            break
    if len(spans) != DOCUMENTS:
        raise ValueError("Insufficient untouched official C4 shard07 documents")
    return {"path": str(path), "source_url": causal["source_url"], "sha256": causal["source_sha256"],
            "host_exclusions": blocked_count, "known_history_sources": references,
            "sort_key_salt": ORDER_SALT, "records": records}, spans


def freeze(args):
    base = read(PREVIOUS / "plan.json")
    previous_artifact = read(PREVIOUS / "construction.json")
    old = Path(base["work"]) / CONTROL
    web = read(EXCHANGE / "plan.json")
    causal = read(CAUSAL / "plan.json")
    tokenizer = Tokenizer.from_file(str(old / "tokenizer.json"))
    groups = old_training(web, tokenizer)
    for domain, windows in groups.items():
        if token_hash(windows) != base["training_only"][domain]["token_sha256"]:
            raise ValueError("Changed the frozen training context")
    fresh, spans = c4_complement(base, web, causal, tokenizer)
    refs = [PREVIOUS / name for name in ("plan.json", "construction.json", "fresh_and_languages/per_document.csv")]
    refs += [path / "plan.json" for path in (ANCHOR, PRIOR, EXCHANGE, CAUSAL)]
    refs += [EXACT / "construction.json", Path(__file__), *map(Path, (
        "scripts/score_qwen15b_rank512_target_pca.py", "scripts/score_qwen15b_ffn_layer2_factorial.py",
        "scripts/score_qwen15b_multilingual_ffn.py", "scripts/score_qwen15b_vocab_subspace.py",
        "scripts/report_query_frontier.py", "src/drydistill/eval_score.py", "src/drydistill/qwen_vocab_subspace.py",
    ))]
    keep = ("source", "source_sha256", "teacher_parameters", "exact_prototypes", "exact_prototypes_files",
            "weights_for_domain", "training_only", "factorial_inputs", "comparison_cache",
            "original_rank512_raw_scores", "older_languages_for_confirmation")
    return {**{key: base[key] for key in keep}, "work": str(args.work), "device": args.device,
            "parameters": {ARM: COUNT, CONTROL: COUNT}, "control": str(old),
            "control_files": previous_artifact["files"][CONTROL], "fresh_c4": fresh, "scoring": SETTINGS,
            "objective": {"preserved_entire_physical_basis": True, "preserved_ffn_and_map": True,
                "teacher_probability": "BF16 full exact teacher output on the inherited target_pca stock hidden; "
                    "same-row alias mass is summed before p*(1-p)",
                "context_selection": f"top {CONTEXTS} contexts per row by domain-normalized Fisher mass plus "
                    f"{REAL_TARGET_WEIGHT} if that row is the true next token; native CUDA topk",
                "residual": "native BF16 full teacher logit minus native BF16 target_pca low-row logit",
                "solve": "whiten BF16 projected base activations by .5 per-domain second moment plus .5 equal-trace "
                    "isotropic; normalize each row's selected weights to sum one; weighted regression of logits "
                    "residual, via the dual kernel, ridge = 1/4 of the row's selected weighted whitened leverage trace; "
                    "map delta to the original coefficient coordinates then add to BF16 control coefficients and "
                    "round once to BF16",
                "closed_form_update_count": 1, "new_training_text_positions": 0, "replayed_context_positions": 7168},
            "advancement": {"fresh_c4_teacher_ci_upper_pct_max": 2, "fresh_c4_paired_control_ci_upper_pct_lt": 0,
                            "each_six_confirmation_teacher_ci_upper_pct_max": 2, "open_utility_if_all": True},
            "references": {str(p): sha256(p) for p in refs}}, groups, spans


def check_files(path, signatures):
    if any(hash_weight(path / name) != fingerprint for name, fingerprint in signatures.items()):
        raise ValueError(f"Changed frozen checkpoint files at {path}")


def install_link(path, source):
    if not path.exists():
        path.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    if path.resolve() != source.resolve():
        raise ValueError(f"A different checkpoint occupies {path}")


@torch.inference_mode()
def fit(args, plan, groups):
    control, source, exact_path = (Path(plan[key]) for key in ("control", "source", "exact_prototypes"))
    check_files(source, plan["source_sha256"])
    check_files(exact_path, plan["exact_prototypes_files"])
    device = args.device
    net = model_for(args, CONTROL)
    head = net.lm_head
    info = read(control / "mapping.json")
    if info["subspace_rank"] != RANK or info["subspace_rows"] != ROWS:
        raise ValueError("The control row count and width must remain unchanged")
    logical = torch.tensor(read(exact_path / "mapping.json")["tail_to_prototype"], device=device)
    prototypes = torch.tensor(info["subspace_original_physical_ids"], device=device)
    first = torch.full((int(logical.max()) + 1,), SIZE, device=device, dtype=torch.long)
    first.scatter_reduce_(0, logical, torch.arange(SIZE, device=device), reduce="amin")
    low_rep = first[prototypes]
    alias_count = torch.bincount(logical, minlength=len(first))[prototypes].float()
    low_row = torch.full_like(first, -1)
    low_row[prototypes] = torch.arange(ROWS, device=device)
    with safe_open(source / "model.safetensors", framework="pt") as sf:
        exact = sf.get_tensor(EMBED).to(device)
    with safe_open(exact_path / "model.safetensors", framework="pt") as sf:
        exact_rows = sf.get_slice(EMBED)[:].index_select(0, prototypes.cpu()).to(device)
    if not exact_rows.view(torch.int16).equal(exact[low_rep].view(torch.int16)):
        raise ValueError("The low-row teacher reference disagrees with exact prototype bits")
    del exact_rows
    latent, hidden_targets, by_domain = [], [], {}
    weights, errors = [torch.zeros((ROWS, CONTEXTS), device=device) for _ in range(2)]
    indices = torch.zeros_like(weights, dtype=torch.long)
    moment = torch.zeros((RANK, RANK), device=device)
    offset = 0
    for domain, docs in groups.items():
        n = sum(len(doc) - 1 for doc in docs)
        alpha = plan["weights_for_domain"][domain] / n
        true_hits = 0
        for doc in docs:
            ids = torch.tensor(doc, device=device)
            hidden = net.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, :-1].contiguous()
            base = linear(hidden, head.basis)
            features = base.float()
            moment.addmm_(features.T, features, alpha=alpha)
            full = linear(hidden, exact).float()
            low = full.index_select(1, low_rep)
            p = (low - full.logsumexp(1, keepdim=True)).exp() * alias_count
            p.clamp_(0, 1)
            q = p * (1 - p)
            actual = low_row[logical[ids[1:]]]
            hit = actual >= 0
            true_hits += int(hit.sum())
            q[hit, actual[hit]] += REAL_TARGET_WEIGHT
            residual = (low - linear(base, head.coefficients).float()).T.contiguous()
            pool = torch.cat((weights, q.T * alpha), dim=1)
            weights, order = pool.topk(CONTEXTS, dim=1, sorted=True)
            errors = torch.cat((errors, residual), dim=1).gather(1, order)
            new_indices = torch.arange(offset, offset + len(base), device=device).expand(ROWS, -1)
            indices = torch.cat((indices, new_indices), dim=1).gather(1, order)
            latent.append(features)
            hidden_targets.append((domain, hidden, ids[1:]))
            offset += len(base)
        by_domain[domain] = {"next_token_positions": n, "low_rank_true_targets": true_hits}
        print("Fisher frozen training", domain, n, true_hits, flush=True)
    lower = torch.linalg.cholesky(.5 * moment + .5 * moment.diagonal().mean() * torch.eye(RANK, device=device))
    whitened = torch.linalg.solve_triangular(lower, torch.cat(latent).T, upper=False).T.contiguous()
    updates = torch.empty((ROWS, RANK), device=device)
    diagnostics = torch.zeros(4, device=device, dtype=torch.float64)
    eye = torch.eye(CONTEXTS, device=device)
    for start in range(0, ROWS, 384):
        sl = slice(start, start + 384)
        probability = weights[sl] / weights[sl].sum(1, keepdim=True).clamp_min(1e-30)
        sqrt_weight = probability.sqrt()
        design = whitened[indices[sl]] * sqrt_weight[:, :, None]
        y = (errors[sl] * sqrt_weight).unsqueeze(2)
        gram = design @ design.transpose(1, 2)
        ridge = (RIDGE_TRACE * gram.diagonal(dim1=1, dim2=2).sum(1)).clamp_min(1e-6)
        dual = torch.cholesky_solve(y, torch.linalg.cholesky(gram + ridge[:, None, None] * eye))
        beta = design.transpose(1, 2) @ dual
        updates[sl] = torch.linalg.solve_triangular(lower.T, beta.squeeze(2).T, upper=True).T
        diagnostics[0] += y.square().sum(dtype=torch.float64)
        diagnostics[1] += (y - design @ beta).square().sum(dtype=torch.float64)
        diagnostics[2] += (ridge * beta.squeeze(2).square().sum(1)).sum(dtype=torch.float64)
        diagnostics[3] += probability.sum(dtype=torch.float64)
    coefficients = (head.coefficients.float() + updates).to(torch.bfloat16)
    basis = head.basis.detach().cpu()
    gathered = defaultdict(lambda: [0., 0., 0])
    for domain, hidden, target in hidden_targets:
        logits = torch.cat((linear(hidden, head.weight), linear(linear(hidden, head.basis), coefficients)), -1)
        other = logits.index_select(-1, head.logical_rows)
        values = gathered[domain]
        values[0] += float(cross_entropy(head(hidden).float(), target, reduction="sum"))
        values[1] += float(cross_entropy(other.float(), target, reduction="sum"))
        values[2] += len(target)
    audit = {"training": by_domain, "row_mean_weighted_logit_error_squared": float(diagnostics[0] / diagnostics[3]),
             "row_mean_remaining_error_squared": float(diagnostics[1] / diagnostics[3]),
             "row_mean_ridge_cost": float(diagnostics[2] / diagnostics[3]),
             "coefficients_changed": int((coefficients.view(torch.int16) != head.coefficients.view(torch.int16)).sum()),
             "same_hidden_bf16_train": {d: {"positions": n, "control_nll": a/n, "candidate_nll": b/n,
                                           "ppl_change_pct": 100*math.expm1((b-a)/n)}
                                        for d, (a, b, n) in gathered.items()}}
    save(args.report / "fit_audit.json", audit)
    storage = args.work / ARM
    storage.mkdir(exist_ok=True)
    for asset in (*ASSETS, "config.json"):
        shutil.copyfile(control / asset, storage / asset)
    main = storage / "model.safetensors"
    install_link(main, control / "model.safetensors")
    auxiliary = storage / "vocabulary.safetensors"
    part = auxiliary.with_suffix(".partial")
    save_file({"basis": basis, "coefficients": coefficients.cpu()}, part, metadata={"format": "pt"})
    part.replace(auxiliary)
    plan_hash = sha256(args.report / "plan.json")
    save(storage / "mapping.json", {**info, "factor_fit": ARM, "plan_sha256": plan_hash})
    with safe_open(main, framework="pt") as left, safe_open(auxiliary, framework="pt") as right:
        count = sum(math.prod(file.get_slice(key).get_shape()) for file in (left, right) for key in file.keys())
    with safe_open(control / "vocabulary.safetensors", framework="pt") as old:
        if not basis.view(torch.int16).equal(old.get_tensor("basis").view(torch.int16)):
            raise ValueError("The kept BF16 rank512 basis changed")
    del net, head, exact, hidden_targets
    gc.collect()
    torch.cuda.empty_cache()
    loaded = model_for(args, ARM)
    sample = torch.tensor(groups["web"][0][:19], device=device)[None]
    logits = loaded(input_ids=sample, use_cache=True, logits_to_keep=1).logits
    vocab = loaded.get_input_embeddings()
    if (count != COUNT or sum(p.numel() for p in loaded.parameters()) != COUNT or loaded.dtype != torch.bfloat16
            or logits.shape != (1, 1, SIZE) or not logits.isfinite().all()
            or any(getattr(vocab, name) is not getattr(loaded.lm_head, name) for name in ("weight", "basis", "coefficients"))
            or not basis.view(torch.int16).equal(vocab.basis.detach().cpu().view(torch.int16))
            or not coefficients.view(torch.int16).equal(vocab.coefficients.detach().view(torch.int16))):
        raise ValueError("Failure of the physical native BF16 and tied-output verification")
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    record = {"plan_sha256": plan_hash, "parameters": count, "rank": RANK, "low_rows": ROWS,
              "basis_bitwise_unchanged": True, "stock_file_bitwise_unchanged": hash_weight(main),
              "fit_audit_sha256": sha256(args.report / "fit_audit.json"),
              "files": {ARM: {name: hash_weight(storage / name) for name in (*FILES, "vocabulary.safetensors")}}}
    save(args.report / "construction.json", record)
    print("Fisher one physical fixed entity", count, record["files"][ARM]["vocabulary.safetensors"], audit, flush=True)
    return record


def confirmation(args, plan, new):
    archive = args.report / "fresh_and_languages"
    archive.mkdir(exist_ok=True)
    old = defaultdict(list)
    with (PREVIOUS / "fresh_and_languages/per_document.csv").open() as file:
        for row in csv.DictReader(file):
            if row["cohort"] != "fresh_c4":
                old[row["cohort"]].append(row)
    packed = fixed_inputs(plan["factorial_inputs"])
    packed.pop("blind_c4")
    packed["fresh_c4"] = list(batches([p for name, ids in new for p in wiki_windows(name, ids, WINDOW)],
                                     SETTINGS["tokens_per_batch"]))
    plan_hash = sha256(args.report / "plan.json")
    out = {}
    for role in (TEACHER, CONTROL, ARM):
        cache = args.work / f"{role}_confirm.json"
        if cache.is_file():
            raw = read(cache)
            if raw["plan_sha256"] != plan_hash:
                raise ValueError(f"Raw cached scores are from a different plan: {role}")
            out[role] = raw["scores"]
            continue
        net = load_checkpoint(Path(plan["source"]), args.device) if role == TEACHER else model_for(args, role)
        selected = packed if role == ARM else {"fresh_c4": packed["fresh_c4"]}
        out[role] = {}
        for cohort, examples in selected.items():
            out[role][cohort] = score_task(net, examples, SETTINGS["logits_chunk"], True)
            print("Fisher frozen score", role, cohort, len(out[role][cohort]), flush=True)
        save(cache, {"plan_sha256": plan_hash, "scores": out[role]})
        del net
        gc.collect()
        torch.cuda.empty_cache()
    rows, raw = [], []
    for cohort, scores in out[ARM].items():
        if cohort == "fresh_c4":
            refs = {role: out[role][cohort] for role in (TEACHER, CONTROL)}
        else:
            refs = {role: [{**row, "tokens": int(row["tokens"]),
                            "nll": float(row["teacher_nll" if role == TEACHER else "candidate_nll"])}
                           for row in old[cohort]] for role in (TEACHER, CONTROL)}
        for role, values in refs.items():
            check_rows(scores, values)
            ppl, change, lo, hi = relative(scores, values)
            rows.append({"cohort": cohort, "reference": role, "documents": len(scores), "ppl": ppl,
                         "relative_percent": change, "lower": lo, "upper": hi})
        raw.extend({"cohort": cohort, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                    **{f"{role}_nll": values[i]["nll"] for role, values in refs.items()}}
                   for i, row in enumerate(scores))
    csv_save(archive / "summary.csv", rows)
    csv_save(archive / "per_document.csv", raw)
    upper = {(row["cohort"], row["reference"]): row["upper"] for row in rows}
    decisions = {"fresh_c4_teacher": upper[("fresh_c4", TEACHER)] <= 2,
                 "fresh_c4_paired_with_target_pca": upper[("fresh_c4", CONTROL)] < 0,
                 "each_six_teacher": all(upper[(lang, TEACHER)] <= 2 for lang in old)}
    save(archive / "decisions.json", {**decisions, "formal_original_open": all(decisions.values()),
                                      "summary_sha256": sha256(archive / "summary.csv")})
    print("Fisher strict gates", decisions, flush=True)
    return all(decisions.values())


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan, groups, fresh = freeze(args)
    lock = args.report / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The registered source, selection, model references, or gate changed")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    check_files(Path(plan["control"]), plan["control_files"])
    install_link(args.work / CONTROL, Path(plan["control"]))
    mark = args.report / "construction.json"
    receipt = read(mark) if mark.exists() else fit(args, plan, groups)
    if receipt["plan_sha256"] != sha256(lock):
        raise ValueError("The physical candidate does not match the pre-registration")
    check_files(args.work / ARM, receipt["files"][ARM])
    if confirmation(args, plan, fresh):
        formal(args, {**plan, "old_language": plan["original_rank512_raw_scores"]}, receipt, [ARM])


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    run(parser.parse_args())
