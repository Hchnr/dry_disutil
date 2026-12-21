"""Test one fixed rank-128 coefficient correction with training-only conditional probes."""

import argparse
import gc
import math
import shutil
from collections import Counter
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import save_file
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_split_tail_directions import (
    ALLOCATION, ASSETS, COUNT, EMBED, FILES, FIRST, OLD, PAIRS, REPORT as PREVIOUS,
    ROWS, SIZE, STRONG, WIDTH, archived_lines, model_for, normalize, read, sha256, token_hash,
)
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_run import save


REPORT = PREVIOUS.parent / "qwen15b_basis_anchored_context"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_basis_anchored_context")
ARM = "rank128_basis_anchored_context"
LANGUAGES = ("en", "ar", "ru", "zh")
CAP = {"optimize": 128, "probe": 96}
CONDITIONAL_DOCS = 32
MAX_INPUT = 128


def prepare():
    old = read(FIRST / "plan.json")
    previous = read(PREVIOUS / "plan.json")
    source = Path(old["work"]) / OLD
    allocation = read(ALLOCATION / "plan.json")
    manifest = Path(allocation["fresh_language"]["official_manifest"])
    pairs = archived_lines(manifest, "fit_only", True)
    files = [Path(entry["file"]) for entry in read(manifest)["files"] if entry["use"] == "fit_only"]
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    mapping = read(source / "mapping.json")
    alias = mapping["tail_to_prototype"]
    boundary = mapping["physical_size"]
    scopes, natural = {}, {}
    for lang in LANGUAGES:
        records, seen = [], set()
        pair_names = (PAIRS[lang],) if lang != "en" else tuple(PAIRS[x] for x in LANGUAGES[1:])
        for pair in pair_names:
            for ix, sides in pairs[pair].items():
                sentence = normalize(sides[lang])
                if len(sentence) < 8 or sentence in seen:
                    continue
                seen.add(sentence)
                ids = tok.encode(sides[lang].strip(), add_special_tokens=False).ids[:MAX_INPUT]
                if len(ids) < 2:
                    continue
                text_hash = digest(sentence.encode()).hexdigest()
                part = "optimize" if digest(("qwen128-anchored-probe/document/" + sentence).encode()).digest()[0] < 192 else "probe"
                key = f"{lang}-{pair}-{ix}"
                meta = {"id": key, "pair": pair, "row_index": ix, "normalized_sha256": text_hash,
                        "token_sha256": token_hash(ids), "targets": len(ids) - 1}
                records.append((part, meta, ids))
        for part in CAP:
            subset = [(meta, ids) for role, meta, ids in records if role == part]
            subset.sort(key=lambda x: digest(("qwen128-anchored-probe/pick/" + x[0]["normalized_sha256"]).encode()).digest())
            key = f"{part}_{lang}"
            scopes[key] = subset[:CAP[part]]
            natural[key] = {}
            for subset_name, rows in (("full_source_partition", subset), ("frozen_capped_partition", scopes[key])):
                targets = Counter(alias[token] for _, ids in rows for token in ids[1:] if alias[token] >= boundary)
                natural[key][subset_name] = {"documents": len(rows), "targets": sum(len(ids) - 1 for _, ids in rows),
                                              "rare_targets": sum(targets.values()), "distinct_rare_prototypes": len(targets)}
    hashes = {part: {r[0]["normalized_sha256"] for key, rows in scopes.items() if key.startswith(part) for r in rows}
              for part in CAP}
    if hashes["optimize"] & hashes["probe"]:
        raise ValueError("Duplicate text crosses the optimizer and probe")
    return scopes, {"source": str(source), "source_files": read(FIRST / "construction.json")["files"][OLD],
                    "teacher": old["source"], "teacher_files": old["source_sha256"], "same_budget_scope": COUNT,
                    "strong_comparison": previous["checks"][STRONG], "original_known_hard": previous["old_hard_C4"],
                    "original_split_plan_sha256": sha256(PREVIOUS / "plan.json"),
                    "source_references": {str(p): sha256(p) for p in (Path(__file__), manifest, *files,
                        FIRST / "plan.json", FIRST / "construction.json", ALLOCATION / "plan.json",
                        Path("src/drydistill/qwen_vocab_subspace.py"))},
                    "natural_training_source_exposure": natural, "normalized_text_partition_overlap": 0,
                    "documents": {k: [r[0] for r in v] for k, v in scopes.items()},
                    "conditional_probes": "Separate normalized-document source split. For each document compute exact teacher "
                        "head on the native anchor context, select the position/token with greatest full-softmax probability "
                        "among approximate logical IDs, and in each language select 32 docs by descending probability and "
                        "stable ID ties. This teacher-selected token is an explicit conditional probe label. Natural scoring "
                        "uses original next-token targets in every document. No held-out evaluation records or labels are used.",
                    "correction": "Freeze all 128 BF16 basis directions and the entire old body and row mapping. On optimize "
                        "text, compute native anchor hidden-state gram G with equal domain weights, and gram H of selected "
                        "conditional hidden states weighted by the square root of their exact teacher probability, also "
                        "equal weight per domain. Normalize H and G to mean diagonal 1. In float32 use the single closed form "
                        "C'=C+(E-CB) H B^T [B(H+3G+I)B^T]^-1, round once to BF16. Shared input/output factors remain tied. "
                        "No coefficient updates use probe documents, no backpropagation or new text.",
                    "advance_if": {"conditional_all_vs_same_exact_rows_upper": 0, "natural_all_vs_same_exact_rows_upper": .25,
                                   "scope": "Development-observed improvement and near-preservation only, reported separately; "
                                            "one matched established C4 follow-up may be added without re-selection."}}


def normalized_gram(items, weights=None):
    hidden = torch.cat(items).float()
    if weights is None:
        return hidden.T @ hidden / len(hidden)
    weight = torch.tensor(weights, device=hidden.device).sqrt()
    weighted = weight[:, None] * hidden
    return weighted.T @ weighted / weight.square().sum()


@torch.inference_mode()
def describe(net, source, dense, low, docs, device):
    records = []
    for meta, sequence in docs:
        ids = torch.tensor(sequence, device=device)
        state = net.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, :-1].contiguous()
        teacher_logits = linear(state, dense).float()
        normalizer = teacher_logits.logsumexp(-1)
        tail_logits = teacher_logits.index_select(1, low)
        best, logical = tail_logits.max(-1)
        conditional_logp = best - normalizer
        index = int(conditional_logp.argmax())
        target = int(low[logical[index]])
        old_logits = net.lm_head(state).float()
        anchor_partition = old_logits.logsumexp(-1)
        natural_targets = ids[1:, None]
        records.append({**meta, "source": source, "position": index, "conditional_token": target,
                        "anchor_nll": float((anchor_partition - old_logits.gather(1, natural_targets)[:, 0]).sum()),
                        "anchor_conditional_nll": float(anchor_partition[index] - old_logits[index, target]),
                        "exact_readout_conditional_nll": float(-conditional_logp[index]), "state": state})
    return records


def choose(records):
    return sorted(records, key=lambda x: (x["exact_readout_conditional_nll"], x["id"]))[:CONDITIONAL_DOCS]


@torch.inference_mode()
def construct(args, plan, scopes):
    source = Path(plan["source"])
    check_files(source, plan["source_files"])
    teacher = Path(plan["teacher"])
    check_files(teacher, plan["teacher_files"])
    install_link(args.work / OLD, source)
    model = model_for(args, OLD)
    head = model.lm_head
    logical = head.logical_rows
    exact_count = head.weight.size(0)
    low = (logical >= exact_count).nonzero()[:, 0]
    representatives = torch.full((ROWS,), SIZE, device=args.device, dtype=torch.long)
    representatives.scatter_reduce_(0, logical[low] - exact_count, low, reduce="amin")
    with safe_open(teacher / "model.safetensors", framework="pt") as data:
        dense = data.get_tensor(EMBED).to(args.device)
    e = dense.index_select(0, representatives).float()
    if head.basis.shape != (128, WIDTH) or head.coefficients.shape != (ROWS, 128) or dense.shape != (SIZE, WIDTH):
        raise ValueError("Wrong old native teacher or tied reference")
    natural_gram, condition_gram, optimize = [], [], []
    for lang in LANGUAGES:
        records = describe(model, lang, dense, low, scopes[f"optimize_{lang}"], args.device)
        natural_gram.append(normalized_gram([r["state"] for r in records]))
        selected = choose(records)
        condition_gram.append(normalized_gram([r["state"][r["position"]:r["position"] + 1] for r in selected],
                                               [math.exp(-r["exact_readout_conditional_nll"]) for r in selected]))
        optimize.extend({k: v for k, v in r.items() if k != "state"} for r in selected)
        print("Optimization coverage", lang, len(records), len(selected), len({r["conditional_token"] for r in selected}), flush=True)
    g = torch.stack(natural_gram).mean(0)
    h = torch.stack(condition_gram).mean(0)
    g, h = g / g.diagonal().mean(), h / h.diagonal().mean()
    basis = head.basis.detach()
    old_c = head.coefficients.float()
    b = basis.float()
    residual = e - old_c @ b
    protection = h + 3 * g + torch.eye(WIDTH, device=args.device)
    normal = b @ protection @ b.T
    normal = (normal + normal.T) * .5
    correction = torch.linalg.solve(normal, (residual @ (h @ b.T)).T).T
    coefficients = (old_c + correction).to(torch.bfloat16)
    fitted = e - coefficients.float() @ b
    audit = {"optimize_conditional": optimize, "optimize_positions": sum(len(x[1]) for k, docs in scopes.items()
                                                                        if k.startswith("optimize_") for x in docs),
             "coefficient_elements_changed": int((coefficients != head.coefficients).sum()),
             "coefficient_relative_l2": float((coefficients.float() - old_c).norm() / old_c.norm()),
             "natural_metric_weight_error_ratio": float((fitted * (fitted @ g)).sum() / (residual * (residual @ g)).sum()),
             "conditional_metric_weight_error_ratio": float((fitted * (fitted @ h)).sum() / (residual * (residual @ h)).sum())}
    output = args.work / ARM
    output.mkdir(exist_ok=True)
    for name in (*ASSETS, "config.json"):
        shutil.copyfile(source / name, output / name)
    install_link(output / "model.safetensors", source / "model.safetensors")
    footprint = sha256(args.report / "plan.json")
    mapping = read(source / "mapping.json")
    save(output / "mapping.json", {**mapping, "basis_anchored_context_plan_sha256": footprint})
    save_file({"basis": basis.cpu(), "coefficients": coefficients.cpu()}, output / "vocabulary.safetensors", metadata={"format": "pt"})
    del model, head
    gc.collect()
    net = model_for(args, ARM)
    head = net.lm_head
    embedding = net.get_input_embeddings()
    logits = net(input_ids=torch.tensor(scopes["optimize_en"][0][1], device=args.device)[None],
                 use_cache=True, logits_to_keep=1).logits
    if (sum(p.numel() for p in net.parameters()) != COUNT or logits.shape != (1, 1, SIZE)
            or net.dtype != torch.bfloat16 or not logits.isfinite().all()
            or any(getattr(head, name) is not getattr(embedding, name) for name in ("weight", "basis", "coefficients"))
            or not head.basis.view(torch.int16).equal(basis.view(torch.int16))
            or not head.coefficients.view(torch.int16).equal(coefficients.view(torch.int16))):
        raise ValueError("Native BF16 load changed the locked tied memory or physical budget")
    record = {"parameters": COUNT, "physical_and_active_rank": 128,
              "original_bf16_basis_bitwise": True, "full_original_logits": int(logits.size(-1)),
              "path": str(output), "files": {f: sha256(output / f) for f in (*FILES, "vocabulary.safetensors")},
              "plan_sha256": footprint}
    save(args.report / "construction.json", record)
    save(args.report / "fit_audit.json", audit)
    return dense, low, audit


@torch.inference_mode()
def probe_scores(args, plan, scopes, dense, low, audit):
    source_model = model_for(args, OLD)
    candidates, natural = {}, {}
    for lang in LANGUAGES:
        rows = describe(source_model, lang, dense, low, scopes[f"probe_{lang}"], args.device)
        candidates[lang] = {r["id"] for r in choose(rows)}
        natural[lang] = [{k: v for k, v in r.items() if k != "state"} for r in rows]
    del source_model
    gc.collect()
    target_ids = {r["conditional_token"] for r in audit["optimize_conditional"]}
    data = []
    for role, root in ((ARM, None), ("dense_teacher", Path(plan["teacher"]))):
        net = model_for(args, role) if root is None else load_checkpoint(root, args.device)
        for lang, docs in natural.items():
            for row, (_, sequence) in zip(docs, scopes[f"probe_{lang}"], strict=True):
                ids = torch.tensor(sequence, device=args.device)
                values = net(input_ids=ids[None], use_cache=False).logits[0, :-1].float()
                logsum = values.logsumexp(-1)
                index = row["position"]
                row[f"{role}_nll"] = float((logsum - values.gather(1, ids[1:, None])[:, 0]).sum())
                row[f"{role}_conditional_nll"] = float(logsum[index] - values[index, row["conditional_token"]])
                row["conditional_selected"] = row["id"] in candidates[lang]
                row["conditional_logical_seen_in_optimize"] = row["conditional_token"] in target_ids
            print("Independent probe", role, lang, len(docs), len(candidates[lang]), flush=True)
        del net
        gc.collect()
    for rows in natural.values():
        data.extend(rows)
    csv_save(args.report / "per_document.csv", data)
    table = []
    for lang, rows in (("all", data), *natural.items()):
        for mode in ("natural", "conditional", "conditional_novel_id"):
            pool = ([r for r in rows if r["conditional_selected"] and (mode == "conditional" or
                     not r["conditional_logical_seen_in_optimize"])] if mode != "natural" else rows)
            if not pool:
                continue
            def paired(name):
                return [{"id": r["id"], "tokens": r["targets"] if mode == "natural" else 1,
                         "nll": r[name + ("_nll" if mode == "natural" else "_conditional_nll")]} for r in pool]
            for ref in ("anchor", "dense_teacher"):
                _, mean, lo, hi = relative(paired(ARM), paired(ref))
                table.append({"language": lang, "mode": mode, "reference": ref, "documents": len(pool),
                              "relative_ppl_pct": mean, "lower_pct": lo, "upper_pct": hi})
    csv_save(args.report / "summary.csv", table)
    by = {(r["language"], r["mode"], r["reference"]): r["upper_pct"] for r in table}
    decisions = {"conditionally_improves": by["all", "conditional", "anchor"] < 0,
                 "naturally_preserves_anchor": by["all", "natural", "anchor"] <= .25}
    save(args.report / "decision.json", {**decisions, "advance": all(decisions.values()),
                                         "summary_sha256": sha256(args.report / "summary.csv")})
    print("Probe decision", decisions, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = SimpleNamespace(**vars(parser.parse_args()), report=REPORT, work=WORK, device="cuda:7")
    args.report.mkdir(exist_ok=True)
    args.work.mkdir(exist_ok=True)
    scopes, plan = prepare()
    lock = args.report / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Preregistered coefficient fit changed")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    torch.set_float32_matmul_precision("highest")
    dense, low, audit = construct(args, plan, scopes)
    probe_scores(args, plan, scopes, dense, low, audit)


if __name__ == "__main__":
    main()
