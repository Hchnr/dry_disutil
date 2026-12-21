"""Refit a strictly fixed Qwen vocabulary with conditional posterior row trust regions."""

import argparse
import csv
import gc
import math
import shutil
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.nn.functional import linear

import score_qwen15b_basis_anchored_context as base
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import model_for, read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = base.REPORT.parent / "qwen15b_posterior_row_trust"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_posterior_row_trust")
ARM = "rank128_posterior_row_trust"
PROBE_LANGS = ("en", "ar", "ru", "hi", "ja", "zh")
OPTIMIZE_LANGS = base.LANGUAGES
PROBE_MANIFEST = Path("data/opus100_body_exchange_train/manifest.json")
CONDITIONAL_DOCS = 32
CLIP_NATS = 4
ROW_TRUST = .08
CHUNK = 128


def inputs():
    old_scopes, old = base.prepare()
    old_lock = base.REPORT / "plan.json"
    if read(old_lock) != old:
        raise ValueError("Existing optimization text differs from the prior anchor")
    initial = read(base.REPORT / "construction.json")
    teacher = Path(old["teacher"])
    anchor_path = Path(initial["path"])
    probe_info = read(PROBE_MANIFEST)
    files = [Path(__file__), Path(base.__file__), PROBE_MANIFEST, old_lock, base.REPORT / "construction.json",
             base.REPORT / "strict_confirmation/protocol.json", base.REPORT / "strict_confirmation/decision.json"]
    tokenizer = Tokenizer.from_file(str(anchor_path / "tokenizer.json"))
    scopes = {k: v for k, v in old_scopes.items() if k.startswith("optimize_")}
    exclude = {r["normalized_sha256"] for group in old["documents"].values() for r in group}
    scope_pool = set()
    for language in PROBE_LANGS:
        spec = probe_info["sources"][probe_info["language_pairs"][language]]
        file = Path(spec["path"])
        if sha256(file) != spec["sha256"]:
            raise ValueError("Changed the supplementary training-only probe source")
        files.append(file)
        rows = []
        for r in read(file)["rows"]:
            text = r["row"]["translation"][language]
            text_hash = digest(base.normalize(text).encode()).hexdigest()
            if text_hash in exclude or text_hash in scope_pool:
                continue
            scope_pool.add(text_hash)
            ids = tokenizer.encode(text.strip(), add_special_tokens=False).ids[:base.MAX_INPUT]
            if len(ids) >= 2:
                rows.append(({"id": f"posterior-probe-{language}-{r['row_idx']}", "normalized_sha256": text_hash,
                              "token_sha256": token_hash(ids), "targets": len(ids) - 1}, ids))
        if len(rows) < CONDITIONAL_DOCS:
            raise ValueError(f"Conditional probe source shortage in {language}")
        scopes[f"probe_{language}"] = rows
    if exclude & scope_pool:
        raise ValueError("Conditional probe text is present in the older optimization or probe")
    return scopes, {"anchor": initial, "source": str(anchor_path), "teacher": str(teacher),
                    "teacher_files": old["teacher_files"], "parameters": base.COUNT,
                    "documents": {k: [r[0] for r in values] for k, values in scopes.items()},
                    "documents_from_prior_optimize": 512, "training_positions": 11443, "overlap": 0,
                    "source_references": {str(f): sha256(f) for f in files},
                    "same_basis_and_maps": "Same 128 bit-exact BF16 directions, 400 previously exact names, all exact and "
                                           "approximate aliases, same original tokenizer, model body and shared coefficients.",
                    "conditional_selection": "Each optimize and probe language partitions by independent normalized-text "
                        "source, then chooses one position with greatest top approximate logical-token teacher probability "
                        "per document on native anchor hidden states; 32 highest-probability documents per language. "
                        "Upper-confidence probe subset is its first 16 per language. Exposure is teacher-conditional on this "
                        "training-only text, separate from its naturally observed next-token targets.",
                    "objective": "Use each row's exact teacher versus current full-log-softmax (including aliases) residual "
                        "on the fixed optimization contexts. Clip delta log p to +/-4 nats. For each row assign half weight "
                        "uniform across the 32 contexts and half proportional to sqrt of this same row's exact teacher "
                        "probability, normalized independently within each language. Average the four domains. Solve one "
                        "row-specific ridge in the actual BF16 projected hidden vectors. Regularize with 3 times natural "
                        "optimization projected hidden Gram plus its trace-scaled exact input basis Gram. Scale each update "
                        "once to cap its FP32 input embedding delta at 8% of anchored reconstructed input norm. Then store "
                        "the new tied coefficient tensor in BF16. There are no steps using held-out target IDs or new text.",
                    "advance_if": {"conditional_vs_anchor_upper": 0, "upper_confidence_half_vs_anchor_upper": 0,
                                   "natural_vs_anchor_upper": .25}}


@torch.inference_mode()
def construct(args, plan, scopes):
    anchor_path = Path(plan["source"])
    check_files(anchor_path, plan["anchor"]["files"])
    check_files(Path(plan["teacher"]), plan["teacher_files"])
    install_link(args.work / base.OLD, anchor_path)
    anchor = model_for(args, base.OLD)
    head = anchor.lm_head
    basis = head.basis.detach()
    old_coeff = head.coefficients.detach().float()
    logical = head.logical_rows
    exact_count = head.weight.size(0)
    low = (logical >= exact_count).nonzero()[:, 0]
    representatives = torch.full((base.ROWS,), base.SIZE, device=args.device, dtype=torch.long)
    representatives.scatter_reduce_(0, logical[low] - exact_count, low, reduce="amin")
    with safe_open(Path(plan["teacher"]) / "model.safetensors", framework="pt") as f:
        dense = f.get_tensor(base.EMBED).to(args.device)
    selected, regularizers, projected, probability, residual = [], [], [], [], []
    for lang in OPTIMIZE_LANGS:
        rows = base.describe(anchor, lang, dense, low, scopes[f"optimize_{lang}"], args.device)
        choose = base.choose(rows)
        z = linear(torch.cat([r["state"] for r in rows]), basis).float()
        regularizers.append(z.T @ z / len(z))
        hidden = torch.stack([r["state"][r["position"]] for r in choose])
        projected.append(linear(hidden, basis).float())
        logits = linear(hidden, dense).float()
        teacher_logp = logits.index_select(1, representatives) - logits.logsumexp(-1, keepdim=True)
        logits = head(hidden).float()
        current_logp = logits.index_select(1, representatives) - logits.logsumexp(-1, keepdim=True)
        probability.append(teacher_logp)
        residual.append((teacher_logp - current_logp).clamp(-CLIP_NATS, CLIP_NATS))
        selected.extend({k: v for k, v in r.items() if k != "state"} for r in choose)
        print("Posterior row optimization", lang, len(rows), len(choose), flush=True)
    x = torch.cat(projected)
    vectors = torch.cat(residual).T.contiguous()
    # Normalization is within each language and row; no row is selected for an allocation.
    weights = torch.cat([(.5 / CONDITIONAL_DOCS + .5 * (.5 * p).softmax(0)) / len(OPTIMIZE_LANGS)
                         for p in probability]).T.contiguous()
    natural = torch.stack(regularizers).mean(0)
    b = basis.float()
    geometry = b @ b.T
    ridge = 3 * natural + geometry * (natural.diagonal().mean() / geometry.diagonal().mean())
    updates = []
    for w, target in zip(weights.split(CHUNK), vectors.split(CHUNK), strict=True):
        weighted = w[..., None] * x[None, :, :]
        gram = x.T @ weighted
        gram = (gram + gram.transpose(-1, -2)) * .5 + ridge
        rhs = weighted.transpose(-1, -2) @ target[..., None]
        updates.append(torch.linalg.solve(gram, rhs).squeeze(-1))
    correction = torch.cat(updates)
    old_norm = (old_coeff @ b).norm(dim=-1).clamp_min(1e-12)
    delta_norm = (correction @ b).norm(dim=-1).clamp_min(1e-12)
    trust = (ROW_TRUST * old_norm / delta_norm).clamp_max(1)
    coefficient = (old_coeff + trust[:, None] * correction).to(torch.bfloat16)
    native_change = coefficient.float() - old_coeff
    native_input = (native_change @ b).norm(dim=-1) / old_norm
    audit = {"optimize_conditional": selected, "max_input_delta_before_bfloat16": float((trust * delta_norm / old_norm).max()),
             "max_input_delta_after_bfloat16": float(native_input.max()), "mean_input_delta_after_bfloat16": float(native_input.mean()),
             "trust_capped_physical_rows": int(trust.lt(1).sum()), "coefficients_relative_l2": float(native_change.norm() / old_coeff.norm()),
             "fit_target_logp_delta_nats_min_max": [float(vectors.min()), float(vectors.max())],
             "exact_0_rows": int(native_input.eq(0).sum()), "rows": head.coefficients.size(0)}
    output = args.work / ARM
    output.mkdir(exist_ok=True)
    for name in (*base.ASSETS, "config.json"):
        shutil.copyfile(anchor_path / name, output / name)
    install_link(output / "model.safetensors", anchor_path / "model.safetensors")
    save(output / "mapping.json", {**read(anchor_path / "mapping.json"), "conditional_posterior_row_trust": sha256(REPORT / "plan.json")})
    save_file({"basis": basis.cpu(), "coefficients": coefficient.cpu()}, output / "vocabulary.safetensors", metadata={"format": "pt"})
    del anchor, head
    gc.collect()
    native = model_for(args, ARM)
    embedding, head = native.get_input_embeddings(), native.lm_head
    check_logits = native(input_ids=torch.tensor(scopes["optimize_en"][0][1], device=args.device)[None], use_cache=True,
                          logits_to_keep=1).logits
    if (native.dtype != torch.bfloat16 or sum(p.numel() for p in native.parameters()) != plan["parameters"]
            or check_logits.shape != (1, 1, base.SIZE) or not check_logits.isfinite().all()
            or any(getattr(head, field) is not getattr(embedding, field) for field in ("weight", "basis", "coefficients"))
            or not head.basis.view(torch.int16).equal(basis.view(torch.int16))
            or not head.coefficients.view(torch.int16).equal(coefficient.view(torch.int16))):
        raise ValueError("Native weight or tied storage changed")
    record = {"parameters": plan["parameters"], "physical_and_active_rank": 128, "exact_basis_bitwise": True,
              "full_original_logits": base.SIZE, "path": str(output), "plan_sha256": sha256(REPORT / "plan.json"),
              "files": {f: sha256(output / f) for f in (*base.FILES, "vocabulary.safetensors")}}
    save(REPORT / "construction.json", record)
    save(REPORT / "fit_audit.json", audit)
    return dense, low, audit


def confidence_gate():
    with (REPORT / "per_document.csv").open() as file:
        rows = list(csv.DictReader(file))
    chosen = [row for lang in PROBE_LANGS for row in sorted(
        (r for r in rows if r["source"] == lang and r["conditional_selected"] == "True"),
        key=lambda r: (float(r["exact_readout_conditional_nll"]), r["id"]))[:16]]
    results = []
    for kind, group in (("upper_confidence_all", chosen), *[(f"upper_confidence_{lang}", [r for r in chosen if r["source"] == lang])
                                                           for lang in PROBE_LANGS]):
        def paired(key):
            return [{"id": r["id"], "tokens": 1, "nll": float(r[f"{key}_conditional_nll"])} for r in group]
        _, mean, lo, hi = relative(paired(ARM), paired("anchor"))
        results.append({"group": kind, "documents": len(group), "relative_ppl_pct": mean, "lower_pct": lo, "upper_pct": hi})
    csv_save(REPORT / "upper_confidence_summary.csv", results)
    original = read(REPORT / "decision.json")
    stronger = results[0]["upper_pct"] < 0
    receipt = {"advance": original["advance"] and stronger, "initial_probe": original,
               "upper_confidence_pass": stronger, "summary_sha256": sha256(REPORT / "upper_confidence_summary.csv")}
    save(REPORT / "conditional_gate.json", receipt)
    print("Posterior row confidence gates", receipt, flush=True)


def run(args):
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    scopes, plan = inputs()
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Frozen posterior row recipe changed")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    if not (REPORT / "strict_confirmation/protocol.json").exists():
        raise ValueError("Register the untouched natural suite before any posterior row scoring")
    dense, low, audit = construct(args, plan, scopes)
    with patch.object(base, "ARM", ARM), patch.object(base, "LANGUAGES", PROBE_LANGS):
        base.probe_scores(args, plan, scopes, dense, low, audit)
    confidence_gate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), report=REPORT, work=WORK, device="cuda:7"))
