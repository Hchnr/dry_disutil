"""Test one parameter-neutral Qwen shared-rank / exact-output exchange."""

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
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from report_query_quality_gate import run as quality_report
from safetensors import safe_open
from safetensors.torch import save_file
from score_qwen15b_anchored_ffn import REPORT as ANCHOR, host, old_c4_hosts_and_texts
from score_qwen15b_ffn_kl_fold import verified
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows
from score_qwen15b_multilingual_ffn import PREVIOUS as UTILITY
from score_qwen15b_rank512_fisher import ARM as CONTROL, REPORT as FISHER, check_files, install_link
from score_qwen15b_rank512_target_pca import (
    CAUSAL, COUNT, EXACT, EXCHANGE, PRIOR, ROWS, SIZE, TEACHER, WINDOW, old_training,
)
from score_qwen15b_rank512_target_pca import REPORT as PCA
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy, linear

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.qwen_vocab_asymmetric import restore_asymmetric_vocabulary

ROOT = PRIOR.parent
REPORT = ROOT / "qwen15b_asymmetric_vocabulary"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_asymmetric_vocabulary")
OLMO = ROOT / "olmo3_vocab_tail_sides"
ARM, RANK, WIDTH, EXACT_ROWS, DOCS = "output_exact_rank448", 448, 1536, 1200, 128
SALT = "qwen-rank448-asymmetric-shard07-v1"
ARTIFACT_FILES = (*FILES, "vocabulary.safetensors", "asymmetric_output.safetensors")


def fresh_c4(fisher, pca, web, causal, tokenizer):
    blocked, text_hashes, history = old_c4_hosts_and_texts()
    anchor = read(ANCHOR / "plan.json")["c4_new"]
    groups = (anchor["train"], anchor["blind_validation"], fisher["factorial_inputs"]["data"]["blind_c4"]["docs"],
              web["new_web"]["train_records"], web["new_web"]["blind_records"], causal["documents"],
              pca["fresh_c4_shard07"]["records"], fisher["fresh_c4"]["records"],
              read(OLMO / "plan.json")["fresh"]["records"])
    for rows in groups:
        for row in rows:
            blocked.add(row["host"])
            text_hashes.add(row.get("text_sha256") or row["source_text_sha256"])
    count = len(blocked)
    source = Path(causal["source_c4"])
    if sha256(source) != causal["source_sha256"]:
        raise ValueError("The official unopened C4 shard changed")
    with gzip.open(source, "rt", encoding="utf-8") as file:
        lines = sorted(enumerate(file), key=lambda pair: digest(f"{SALT}/{pair[0]}".encode()).digest())
    records, windows = [], []
    for index, line in lines:
        item = json.loads(line)
        domain = host(item)
        signature = digest(item["text"].strip().encode()).hexdigest()
        if not domain or domain in blocked or signature in text_hashes:
            continue
        ids = tokenizer.encode(item["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) < 1024:
            continue
        name = f"c4-val-asymmetric-07-{index:06d}"
        records.append({"id": name, "host": domain, "text_sha256": signature,
                        "token_sha256": token_hash(ids), "targets": len(ids)-1})
        windows.append((name, ids))
        blocked.add(domain)
        text_hashes.add(signature)
        if len(windows) == DOCS:
            break
    if len(windows) != DOCS:
        raise ValueError("Could not freeze 128 unseen hosts")
    return {"path": str(source), "sha256": causal["source_sha256"], "salt": SALT, "excluded_hosts": count,
            "history": history, "records": records}, windows


def freeze(args):
    fisher = read(FISHER / "plan.json")
    pca = read(PCA / "plan.json")
    control_receipt = read(FISHER / "construction.json")
    source = Path(fisher["work"]) / CONTROL
    web, causal = (read(path / "plan.json") for path in (EXCHANGE, CAUSAL))
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    groups = old_training(web, tok)
    if any(token_hash(spans) != fisher["training_only"][domain]["token_sha256"] for domain, spans in groups.items()):
        raise ValueError("Changed the existing training-only positions")
    blind, windows = fresh_c4(fisher, pca, web, causal, tok)
    files = [FISHER / name for name in ("plan.json", "construction.json", "fresh_and_languages/per_document.csv")]
    files += [path / "plan.json" for path in (ANCHOR, PRIOR, CAUSAL, EXCHANGE, PCA, OLMO)]
    files += [Path(__file__), EXACT / "construction.json", UTILITY / "general_quality/protocol.json",
              Path("scripts/score_qwen15b_rank512_target_pca.py"), Path("scripts/score_qwen15b_rank512_fisher.py"),
              Path("scripts/report_query_frontier.py"), Path("scripts/report_query_quality_gate.py"),
              Path("src/drydistill/eval_score.py"), Path("src/drydistill/qwen_vocab_subspace.py"),
              Path("src/drydistill/qwen_vocab_asymmetric.py")]
    keys = ("source", "source_sha256", "teacher_parameters", "exact_prototypes", "exact_prototypes_files",
            "weights_for_domain", "training_only", "factorial_inputs", "comparison_cache")
    return {**{key: fisher[key] for key in keys}, "device": args.device, "work": str(args.work),
            "parameters": {ARM: COUNT, CONTROL: COUNT}, "control_path": str(source),
            "control_files": control_receipt["files"][CONTROL], "fresh_c4": blind, "scoring": SETTINGS,
            "architecture": {"low_rank_rows": ROWS, "previous_rank": 512, "rank": RANK, "exact_head_rows": EXACT_ROWS,
                "parameters_reallocated": (512-RANK)*(ROWS+WIDTH), "changed_ffn_weights": 0,
                "input_and_head_share_retained_exact_rows_and_factors": True,
                "output_logits_include_same_full_logical_vocabulary": True, "input_mapping_unchanged": True,
                "rank_policy": "one 64-direction aligned block removed from bottom of target_pca's inherited ascending basis",
                "scores": "current Fisher hidden; exact BF16 full teacher softmax P and rank448 logical softmax Q; "
                    "for each candidate prototype merge all aliases, delta = exact minus approximate pre-softmax logit; "
                    "score = weighted mean ((0.75*p + 0.25*true_target)*delta "
                    "- ln(1+q*(exp(delta)-1))); rank descending, tie by original low index",
                "training_replay_positions": 7168, "new_calibration_positions": 0, "backpropagation": False},
            "gates": {"new_c4_teacher_upper_pct_max": 2, "new_c4_fisher_upper_pct_lt": 0,
                      "each_six_teacher_upper_pct_max": 2, "open_original_utility_if_all": True},
            "references": {str(path): sha256(path) for path in files}}, groups, windows


def physical(args, role):
    if role == ARM:
        path = args.work / ARM
        return restore_asymmetric_vocabulary(load_checkpoint(path, args.device), path)
    return model_for(args, role)


@torch.inference_mode()
def build(args, plan, training):
    source, exact, baseline = [Path(plan[name]) for name in ("source", "exact_prototypes", "control_path")]
    check_files(source, plan["source_sha256"])
    check_files(exact, plan["exact_prototypes_files"])
    device = args.device
    model = physical(args, CONTROL)
    head = model.lm_head
    info = read(baseline / "mapping.json")
    if head.basis.shape != (512, WIDTH) or head.coefficients.shape != (ROWS, 512):
        raise ValueError("Wrong inherited Fisher topology")
    if (512-RANK)*(ROWS+WIDTH) != EXACT_ROWS*WIDTH:
        raise ValueError("The numerical rank exchange must conserve the physical budget exactly")
    rows = torch.tensor(info["subspace_original_physical_ids"], device=device)
    proto = torch.tensor(read(exact / "mapping.json")["tail_to_prototype"], device=device)
    first = torch.full((int(proto.max()) + 1,), SIZE, device=device, dtype=torch.long)
    first.scatter_reduce_(0, proto, torch.arange(SIZE, device=device), reduce="amin")
    first = first[rows]
    with safe_open(source / "model.safetensors", framework="pt") as file:
        teacher = file.get_tensor(EMBED).to(device)
    with safe_open(exact / "model.safetensors", framework="pt") as file:
        if not teacher[first].view(torch.int16).equal(file.get_slice(EMBED)[:].index_select(0, rows.cpu()).to(device).view(torch.int16)):
            raise ValueError("Unmatched exact BF16 prototype")
    dense_count = head.weight.size(0)
    alias = torch.bincount(head.logical_rows, minlength=dense_count+ROWS).float()
    if not alias.gt(0).all():
        raise ValueError("Each deployed physical word row needs a logical alias")
    logs = alias.log()
    b = head.basis[-RANK:].contiguous()
    c = head.coefficients[:, -RANK:].contiguous()
    risk = torch.zeros(ROWS, device=device, dtype=torch.float64)
    mass = torch.zeros_like(risk)
    hits = torch.zeros_like(risk, dtype=torch.long)
    snapshots = []
    for domain, docs in training.items():
        n = sum(len(doc)-1 for doc in docs)
        alpha = plan["weights_for_domain"][domain] / n
        for doc in docs:
            ids = torch.tensor(doc, device=device)
            h = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, :-1].contiguous()
            teacher_all = linear(h, teacher).float()
            orig = teacher_all.index_select(1, first)
            dense = linear(h, head.weight).float()
            approx = linear(linear(h, b), c).float()
            logp = orig - teacher_all.logsumexp(1, keepdim=True) + logs[dense_count:]
            log_q_normalizer = torch.logaddexp((dense+logs[:dense_count]).logsumexp(1, keepdim=True),
                                               (approx+logs[dense_count:]).logsumexp(1, keepdim=True))
            p = logp.exp().clamp_max(1)
            q = (approx + logs[dense_count:] - log_q_normalizer).exp().clamp_max(1)
            delta = orig - approx
            shifted = (q * delta.expm1()).clamp_min(-1+1e-7).log1p()
            logical = head.logical_rows[ids[1:]] - dense_count
            low = logical.ge(0)
            expected = .75 * p * delta - shifted
            expected[low, logical[low]] += .25 * delta[low, logical[low]]
            risk += alpha * expected.sum(0, dtype=torch.float64)
            mass += alpha * p.sum(0, dtype=torch.float64)
            hits += torch.bincount(logical[low], minlength=ROWS)
            snapshots.append((domain, h, ids[1:]))
        print("Asymmetric train-only trace", domain, n, flush=True)
    if not risk.isfinite().all():
        raise ValueError("Nonfinite output-restoration risk")
    chosen = risk.argsort(descending=True, stable=True)[:EXACT_ROWS].sort().values
    kept = teacher[first[chosen]].contiguous()
    old_map = head.logical_rows
    remap = torch.arange(dense_count+ROWS, device=device)
    remap[dense_count+chosen] = torch.arange(EXACT_ROWS, device=device) + len(remap)
    out_ids = remap[old_map]
    metrics = defaultdict(lambda: [0., 0., 0., 0])
    for domain, hidden, target in snapshots:
        dense = linear(hidden, head.weight)
        thin_low = linear(linear(hidden, b), c)
        low = torch.cat((dense, thin_low), dim=1)
        both = torch.cat((low, linear(hidden, kept)), dim=1)
        values = metrics[domain]
        values[0] += float(cross_entropy(head(hidden).float(), target, reduction="sum"))
        values[1] += float(cross_entropy(low.index_select(1, old_map).float(), target, reduction="sum"))
        values[2] += float(cross_entropy(both.index_select(1, out_ids).float(), target, reduction="sum"))
        values[3] += len(target)
    audit = {"selected_output_exact_rows": len(chosen), "unique_aliases_recovered": int(alias[dense_count+chosen].sum()),
             "selected_hit_targets": int(hits[chosen].sum()), "all_low_hit_targets": int(hits.sum()),
             "selected_low_teacher_probability_fraction": float(mass[chosen].sum()/mass.sum()),
             "selected_score_min": float(risk[chosen].min()), "selected_score_max": float(risk[chosen].max()),
             "positive_single_row_candidates": int(risk.gt(0).sum()),
             "same_hidden_bf16_trial": {d: {"positions": n, "target_pca_fisher_nll": a/n, "uncorrected_rank448_nll": y/n,
                                            "asymmetric_nll": z/n, "change_ppl_pct": 100*math.expm1((z-a)/n)}
                                        for d, (a, y, z, n) in metrics.items()}}
    save(args.report / "fit_audit.json", audit)
    evidence = [{"low_rank_row": int(i), "prototype": int(rows[i]), "representative_id": int(first[i]),
                 "aliased_ids": int(alias[dense_count+i]), "train_hits": int(hits[i]), "soft_mass": float(mass[i]),
                 "expected_single_row_improvement": float(risk[i])} for i in chosen.cpu().tolist()]
    csv_save(args.report / "selected_output_rows.csv", evidence)
    folder = args.work / ARM
    folder.mkdir(exist_ok=True)
    for original in (*ASSETS, "config.json"):
        shutil.copyfile(baseline / original, folder / original)
    install_link(folder / "model.safetensors", baseline / "model.safetensors")
    for name, values in (("vocabulary.safetensors", {"basis": b.cpu(), "coefficients": c.cpu()}),
                         ("asymmetric_output.safetensors", {"exact_output": kept.cpu()})):
        target = folder / name
        save_file(values, target.with_suffix(".partial"), metadata={"format": "pt"})
        target.with_suffix(".partial").replace(target)
    plan_hash = sha256(args.report / "plan.json")
    save(folder / "mapping.json", {**info, "subspace_rank": RANK, "factor_fit": ARM,
                                  "output_exact_low_rank_indices": chosen.cpu().tolist(), "plan_sha256": plan_hash})
    count = 0
    for artifact in ("model.safetensors", "vocabulary.safetensors", "asymmetric_output.safetensors"):
        with safe_open(folder / artifact, framework="pt") as file:
            count += sum(math.prod(file.get_slice(name).get_shape()) for name in file.keys())
    trial = torch.cat((torch.tensor(training["web"][0][:17], device=device), first[chosen[:2]]))[None]
    del model, head, snapshots, teacher, teacher_all, approx, dense, thin_low, low, both
    gc.collect()
    torch.cuda.empty_cache()
    loaded = physical(args, ARM)
    y = loaded(input_ids=trial, use_cache=True, logits_to_keep=1).logits
    input_vocab, output = loaded.get_input_embeddings(), loaded.lm_head
    if (count != COUNT or sum(p.numel() for p in loaded.parameters()) != COUNT or loaded.dtype != torch.bfloat16
            or y.shape != (1, 1, SIZE) or not y.isfinite().all()
            or any(getattr(input_vocab, name) is not getattr(output, name) for name in ("weight", "basis", "coefficients"))
            or not input_vocab.logical_rows.equal(old_map) or not output.logical_rows.equal(out_ids)
            or not output.exact_output.detach().view(torch.int16).equal(kept.view(torch.int16))
            or not output.basis.detach().view(torch.int16).equal(b.view(torch.int16))
            or not output.coefficients.detach().view(torch.int16).equal(c.view(torch.int16))):
        raise ValueError("The physically loaded asymmetric checkpoint differs from the registered representation")
    del loaded, output, input_vocab
    gc.collect()
    torch.cuda.empty_cache()
    receipt = {"parameters": count, "rank": RANK, "low_rows": ROWS, "exact_output_rows": EXACT_ROWS,
               "plan_sha256": plan_hash, "fit_audit_sha256": sha256(args.report / "fit_audit.json"),
               "selected_rows_sha256": sha256(args.report / "selected_output_rows.csv"),
               "files": {ARM: {file: hash_weight(folder / file) for file in ARTIFACT_FILES}}}
    save(args.report / "construction.json", receipt)
    print("Asymmetric physical candidate verified", count, receipt["files"][ARM]["asymmetric_output.safetensors"], audit, flush=True)
    return receipt


def confirm(args, plan, spans):
    report = args.report / "fresh_and_languages"
    report.mkdir(exist_ok=True)
    previous = defaultdict(list)
    with (FISHER / "fresh_and_languages/per_document.csv").open() as file:
        for row in csv.DictReader(file):
            if row["cohort"] != "fresh_c4":
                previous[row["cohort"]].append(row)
    items = fixed_inputs(plan["factorial_inputs"])
    items.pop("blind_c4")
    items["fresh_c4"] = list(batches([s for name, ids in spans for s in wiki_windows(name, ids, WINDOW)], SETTINGS["tokens_per_batch"]))
    out = {}
    signature = sha256(args.report / "plan.json")
    for role in (TEACHER, CONTROL, ARM):
        cache = args.work / f"{role}_confirm.json"
        if cache.exists():
            obj = read(cache)
            if obj["plan_sha256"] != signature:
                raise ValueError("Scores from unrelated construction or dataset")
            out[role] = obj["scores"]
            continue
        net = load_checkpoint(Path(plan["source"]), args.device) if role == TEACHER else physical(args, role)
        out[role] = {}
        for name, batch in items.items():
            if role != ARM and name != "fresh_c4":
                continue
            out[role][name] = score_task(net, batch, SETTINGS["logits_chunk"], True)
            print("Asymmetric frozen scores", role, name, len(out[role][name]), flush=True)
        save(cache, {"plan_sha256": signature, "scores": out[role]})
        del net
        gc.collect()
        torch.cuda.empty_cache()
    details, summary = [], []
    for name, scores in out[ARM].items():
        refs = ({r: out[r][name] for r in (TEACHER, CONTROL)} if name == "fresh_c4" else
                {r: [{"id": row["id"], "tokens": int(row["tokens"]),
                      "nll": float(row["teacher_nll" if r == TEACHER else "candidate_nll"])} for row in previous[name]]
                 for r in (TEACHER, CONTROL)})
        for role, baseline in refs.items():
            check_rows(scores, baseline)
            ppl, delta, lo, hi = relative(scores, baseline)
            summary.append({"cohort": name, "reference": role, "docs": len(scores), "ppl": ppl,
                            "relative_percent": delta, "lower": lo, "upper": hi})
        details.extend({"cohort": name, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                        **{f"{role}_nll": value[i]["nll"] for role, value in refs.items()}}
                       for i, row in enumerate(scores))
    csv_save(report / "summary.csv", summary)
    csv_save(report / "per_document.csv", details)
    upper = {(r["cohort"], r["reference"]): r["upper"] for r in summary}
    decisions = {"fresh_c4_teacher": upper[("fresh_c4", TEACHER)] <= 2,
                 "fresh_c4_paired_fisher": upper[("fresh_c4", CONTROL)] < 0,
                 "six_confirmation": all(upper[(language, TEACHER)] <= 2 for language in previous)}
    save(report / "decisions.json", {**decisions, "formal_original_open": all(decisions.values()),
                                    "summary_sha256": sha256(report / "summary.csv")})
    print("Asymmetric strict gates", decisions, flush=True)
    return all(decisions.values())


def original_utility(args, plan, built):
    prior = read(UTILITY / "general_quality/protocol.json")
    output = args.report / "general_quality"
    output.mkdir(exist_ok=True)
    protocol = {**prior, "model_paths": {TEACHER: plan["source"], ARM: str(args.work / ARM)},
                "frozen_files": {TEACHER: prior["frozen_files"][TEACHER],
                                 ARM: {name: {"sha256": val} for name, val in built["files"][ARM].items()}},
                "plan_sha256": sha256(args.report / "plan.json"),
                "construction_sha256": sha256(args.report / "construction.json")}
    path = output / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Original utility protocol changed")
    if not path.exists():
        save(path, protocol)
    net = physical(args, ARM)
    tokenizer_path = args.work / ARM / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    results = args.work / "formal"
    for task, spec in protocol["datasets"].items():
        teacher = verified(plan["comparison_cache"]["formal"][task][TEACHER])
        meta, raw = read_run(teacher)
        data, settings = Path(spec["data"]), meta["protocol"]
        if sha256(data / f"{task}.jsonl") != meta["data"][task]["sha256"] or sha256(tokenizer_path) != meta["tokenizer_sha256"]:
            raise ValueError("Original question/corpus bytes or tokenizer changed")
        prompts = task_inputs(data, task, tokenizer, settings, settings, None)
        records = score_task(net, prompts, settings["logits_chunk"], settings["fused_cross_entropy"])
        if [(r["id"], r["tokens"], r.get("label")) for r in records] != [
                (r["id"], r["tokens"], r.get("label")) for r in raw[task]]:
            raise ValueError("Formal teacher references are not aligned")
        teacher_dst = results / task / TEACHER
        if not teacher_dst.exists():
            shutil.copytree(teacher, teacher_dst)
        folder = results / task / ARM
        folder.mkdir(parents=True, exist_ok=True)
        raw_output = folder / f"{task}.jsonl"
        save(raw_output, records, lines=True)
        save(folder / "collected.json", {**{k: meta[k] for k in ("protocol", "data", "tokenizer_sha256", "limit")},
                                         "alias": ARM, "checkpoint": str(args.work / ARM), "parameters": COUNT,
                                         "source_hashes": {name: built["files"][ARM][name]
                                                           for name in ("config.json", "mapping.json", "tokenizer.json")},
                                         "tasks": {task: {"items": len(records), "sha256": sha256(raw_output)}}})
        print("Asymmetric original quality", task, len(records), flush=True)
    quality_report(SimpleNamespace(protocol=path, output=output, results=results))


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan, train, fresh = freeze(args)
    lock = args.report / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Changed registered asymmetric data, weights, or rules")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    check_files(Path(plan["control_path"]), plan["control_files"])
    install_link(args.work / CONTROL, Path(plan["control_path"]))
    receipt = args.report / "construction.json"
    built = read(receipt) if receipt.exists() else build(args, plan, train)
    if built["plan_sha256"] != sha256(lock):
        raise ValueError("Export does not match the protocol")
    check_files(args.work / ARM, built["files"][ARM])
    if confirm(args, plan, fresh):
        original_utility(args, plan, built)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--report", type=Path, default=REPORT)
    run(parser.parse_args())
