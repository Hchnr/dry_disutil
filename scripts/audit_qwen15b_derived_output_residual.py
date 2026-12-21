"""Probe an output-only basis residual generated from already-stored exact rows."""

import argparse
import math
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from score_qwen15b_ffn_symmetric_exchange import fetch_source
import score_qwen15b_ffn_symmetric_exchange as opus
from score_qwen15b_joint_tail_posterior import ARM as STOCK, REPORT as PRIOR, WORK as OLD_WORK
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = PRIOR.parent / "qwen15b_derived_output_residual"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_derived_output_residual")
LANGS = tuple(opus.PAIRS)
OFFSETS = {"fit": 34816, "probe": 35840}
PROBE_RETENTION = 24
ROW_SUPPORT = 1024


def prepare():
    stock = read(PRIOR / "construction.json")
    old = read(PRIOR / "plan.json")
    tok = Tokenizer.from_file(str(Path(stock["path"]) / "tokenizer.json"))
    with patch.multiple(opus, OFFSETS=OFFSETS, WORK=WORK):
        text, public = fetch_source()
    with patch.multiple(opus, OFFSETS={k: v + 128 for k, v in OFFSETS.items()}, WORK=WORK):
        more, extra = fetch_source()
    public.update({f"supplement-{k}": v for k, v in extra.items()})
    denied = {r["text_sha256"] for rows in old["documents"].values() for r in rows}
    enrolled = set(denied)
    scopes = {}
    for role in OFFSETS:
        for lang, pair in opus.PAIRS.items():
            pool = [*enumerate(text[role, pair], OFFSETS[role]), *enumerate(more[role, pair], OFFSETS[role] + 128)]
            rows = []
            for i, values in pool:
                normalized = opus.base.normalize(values[lang])
                hashed = digest(normalized.encode()).hexdigest()
                if len(normalized) < 8 or hashed in enrolled:
                    continue
                ids = tok.encode(values[lang].strip(), add_special_tokens=False).ids[:128]
                if len(ids) < 2:
                    continue
                enrolled.add(hashed)
                rows.append(({"id": f"derived-{role}-{lang}-{i}", "full_token_sha256": token_hash(ids),
                              "normalized_sha256": hashed, "positions": len(ids)}, ids))
                if len(rows) == 48:
                    break
            if len(rows) < 32:
                raise ValueError(f"Insufficient truly disjoint training-only {lang}/{role}")
            scopes[role, lang] = rows
    plan = {"stock": stock, "teacher": old["teacher"], "teacher_files": old["teacher_files"],
            "source": public, "scope": "Novel public train sections used only for coverage/scout; no older evaluation IDs.",
            "fixed_model_source": str(Path(stock["path"])), "fit_and_probe_normalized_overlap": 0,
            "source_sha256": {str(f): sha256(f) for f in (Path(__file__), Path(opus.__file__), PRIOR / "construction.json", PRIOR / "plan.json")},
            "documents": {f"{a}_{b}": [r for r, _ in m] for (a,b), m in scopes.items()},
            "estimator": "Use no teacher checkpoint or texts in output basis generation. Compute coordinates U of exact stored "
                 "word rows in existing input span B and residual W_exact-P_B(W_exact). Use old tail coordinate covariance to "
                 "downweight coordinate outliers among exact reference rows. Fit one trace-ridged map from U to the exact-row "
                 "orthogonal residual. Cap each generated output-row residual to 25% of its original basis-vector norm. Keep "
                 "the complete original 128 B as orthogonal components and identical C for both roles. Use B plus generated "
                 "orthogonal residual only for output projection. Original model tensors remain the whole persistent state.",
            "coverage": "Independent teacher-native probes. Choose top1024 physical tail rows by a fixed max teacher posterior "
                        "probability pooled across optimization docs. Probe mass uses row aliases and all real positions. Top "
                        "teacher conditional events are selected on each probe document only; natural target IDs just audits.",
            "admit": {"pooled_conditional_upper_pct_lt": 0, "russian_conditional_upper_pct_lt": 0,
                      "arabic_natural_upper_pct_le": .25}}
    return plan, scopes


def weighted_gram(x, weight):
    return x.T @ (x * weight[:, None])


@torch.inference_mode()
def derive(head):
    basis = head.basis.float()
    exact = head.weight.float()
    coefficients = head.coefficients.float()
    old_gram = basis @ basis.T
    u = torch.linalg.solve(old_gram, (exact @ basis.T).T).T
    residual = exact - u @ basis
    covariance = coefficients.T @ coefficients / len(coefficients)
    eye = torch.eye(covariance.size(0), device=covariance.device)
    scale = covariance.diagonal().mean()
    inverse = torch.linalg.inv(covariance + .25 * scale * eye)
    leverage = (u * (u @ inverse)).sum(-1).clamp_min(0) / u.size(1)
    weight = (1 + leverage).reciprocal()
    gram = weighted_gram(u, weight)
    normal = gram + .25 * gram.diagonal().mean() * eye
    delta = torch.linalg.solve(normal, u.T @ (weight[:, None] * residual))
    # Remove accumulated FP32 roundoff along the original basis before the per-row cap.
    delta = delta - torch.linalg.solve(old_gram, (delta @ basis.T).T).T @ basis
    norm = delta.norm(dim=-1).clamp_min(1e-20)
    fraction = (.25 * basis.norm(dim=-1) / norm).clamp_max(1)
    update = delta * fraction[:, None]
    output_basis = (basis + update).to(torch.bfloat16)
    audit = {"basis_rank": int(torch.linalg.matrix_rank(basis)), "derived_output_basis_rank": int(torch.linalg.matrix_rank(output_basis.float())),
             "basis_and_c_original_trainable_parameters": head.basis.numel() + head.coefficients.numel(),
             "derived_runtime_buffer_bytes": output_basis.numel() * output_basis.element_size(), "new_persistent_parameters": 0,
             "output_relative_delta_l2_float32": float(update.norm() / basis.norm()),
             "old_and_delta_normalized_cross_max_float32": float((torch.nn.functional.normalize(update) @ torch.nn.functional.normalize(basis).T).abs().max()),
             "max_delta_to_same_basis_vector_norm": float((update.norm(dim=-1) / basis.norm(dim=-1)).max())}
    return output_basis, audit


@torch.inference_mode()
def run(args, plan, scopes):
    stock_file = Path(plan["stock"]["path"])
    root = Path(plan["teacher"])
    check_files(stock_file, plan["stock"]["files"])
    check_files(root, plan["teacher_files"])
    install_link(WORK / STOCK, stock_file)
    stock, teacher = model_for(args, STOCK), load_checkpoint(root, "cuda:7")
    head = stock.lm_head
    output_basis, detail = derive(head)
    save(REPORT / "weight_audit.json", detail)
    old_output = head.basis.clone()
    full = head.weight.size(0)
    logical_map = head.logical_rows
    tail_ids = (logical_map >= full).nonzero()[:, 0]
    physical = logical_map[tail_ids] - full
    rows = head.coefficients.size(0)
    known_max = torch.zeros(rows, device=logical_map.device)
    test_mass_by_language, test_best, data = {}, {}, []
    for stage in ("fit", "probe"):
        for lang in LANGS:
            mass = torch.zeros(rows, device=logical_map.device)
            best = []
            for identify, seq in scopes[stage, lang]:
                ids = torch.tensor(seq, device=logical_map.device)[None, :]
                teacher_logits = teacher(input_ids=ids, use_cache=False).logits[0, :-1].float()
                partition = teacher_logits.logsumexp(-1)
                probability = (teacher_logits.index_select(1, tail_ids) - partition[:, None]).exp()
                if stage == "fit":
                    known_max.scatter_reduce_(0, physical, probability.amax(0), reduce="amax", include_self=True)
                    continue
                conditional_peaks, at_tail = probability.max(-1)
                location = int(conditional_peaks.argmax())
                tested = tail_ids[at_tail[location]]
                mass.scatter_add_(0, physical, probability.sum(0))
                best.extend(physical[at_tail].tolist())
                hidden = stock.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1].contiguous()
                exact_logits = linear(hidden, head.weight)
                derived_latent = linear(hidden, output_basis)
                tail_logits = linear(derived_latent, head.coefficients)
                predicted = torch.cat((exact_logits, tail_logits), dim=-1).index_select(-1, logical_map).float()
                reference = head(hidden).float()
                predictions = {"candidate": predicted, "anchor": reference, "teacher": teacher_logits}
                row = {**identify, "language": lang, "tokens": len(seq) - 1, "target": int(tested),
                       "target_phys": int(physical[at_tail[location]]), "condition_prob": float(conditional_peaks[location]),
                       "natural_target_approximation_hits": int((logical_map[ids[0, 1:]] >= full).sum())}
                for key, logits in predictions.items():
                    denominator = logits.logsumexp(-1)
                    row[f"{key}_nll"] = float((denominator - logits.gather(1, ids[0, 1:, None])[:, 0]).sum())
                    row[f"{key}_conditional_nll"] = float(denominator[location]-logits[location, tested])
                data.append(row)
            if stage == "probe":
                test_mass_by_language[lang], test_best[lang] = mass, best
            print("Derived output support scan", stage, lang, len(scopes[stage, lang]), flush=True)
    if not head.basis.view(torch.int16).equal(old_output.view(torch.int16)):
        raise ValueError("The stock input basis changed during an output-only intervention")
    chosen = known_max.argsort(descending=True, stable=True)[:ROW_SUPPORT]
    flags = torch.zeros(rows, device=logical_map.device, dtype=torch.bool)
    flags[chosen] = True
    coverage = {}
    selected = set()
    for lang in LANGS:
        local = sorted((r for r in data if r["language"] == lang), key=lambda r: (-r["condition_prob"], r["id"]))[:PROBE_RETENTION]
        selected.update(r["id"] for r in local)
        soft_mass = float(test_mass_by_language[lang][flags].sum() / test_mass_by_language[lang].sum())
        logical_best = torch.tensor(test_best[lang], device=flags.device)
        coverage[lang] = {"all_token_teacher_tail_mass_fraction": soft_mass,
                          "all_positions_teacher_best_tail_event_coverage": float(flags[logical_best].float().mean()),
                          "high_confidence_event_coverage": sum(bool(flags[r["target_phys"]]) for r in local) / len(local),
                          "natural_approximate_targets": sum(r["natural_target_approximation_hits"] for r in data if r["language"] == lang)}
    save(REPORT / "frequency_support_audit.json", {"fit_only_selector": "greatest authentic teacher posterior probability, all positions of all fitting docs",
         "support_rows": ROW_SUPPORT, "physical_tail_rows": rows, "probe": coverage})
    for row in data:
        row["high_confidence_selected"] = row["id"] in selected
    csv_save(REPORT / "per_document.csv", data)
    result = []
    for lang, docs in (("all", data), *[(label, [r for r in data if r["language"] == label]) for label in LANGS]):
        for scope, values in (("natural", docs), ("conditional", [r for r in docs if r["id"] in selected])):
            def nll(role):
                return [{"id": r["id"], "tokens": r["tokens"] if scope == "natural" else 1,
                         "nll": r[f"{role}_{'nll' if scope == 'natural' else 'conditional_nll'}"]} for r in values]
            _, point, lo, hi = relative(nll("candidate"), nll("anchor"))
            result.append({"language": lang, "area": scope, "documents": len(values), "relative_pct": point,
                           "lower_pct": lo, "upper_pct": hi})
    csv_save(REPORT / "summary.csv", result)
    gates = {(r["language"], r["area"]): r["upper_pct"] for r in result}
    close = {"conditional_pooled_improves": gates["all", "conditional"] < 0,
             "conditional_russian_improves": gates["ru", "conditional"] < 0,
             "arabic_natural_preserved": gates["ar", "natural"] <= .25}
    save(REPORT / "decision.json", {**close, "advance": all(close.values()), "summary_sha256": sha256(REPORT / "summary.csv"),
                                    "plan_sha256": sha256(REPORT / "plan.json")})
    print("Derived output scout gate", close, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    app = SimpleNamespace(**vars(parser.parse_args()), work=WORK, device="cuda:7")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan, scopes = prepare()
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Locked candidate and probe sources changed")
    if not lock.exists():
        save(lock, plan)
    if app.action == "run":
        torch.set_float32_matmul_precision("highest")
        run(app, plan, scopes)
