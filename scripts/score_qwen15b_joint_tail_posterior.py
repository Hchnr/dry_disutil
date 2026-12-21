"""One fixed-head softmax posterior correction preserving the Arabic-passing FFN."""

import argparse
import gc
import math
import shutil
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.nn.functional import linear

import score_qwen15b_ffn_symmetric_exchange as ffn
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import model_for, read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = ffn.REPORT.parent / "qwen15b_joint_tail_posterior"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_joint_tail_posterior")
ARM = "rank128_joint_tail_posterior"
BASE = ffn.ARM
LANGS = tuple(ffn.PAIRS)
OFFSETS = {"fit": 31744, "probe": 32768}
TRUST, STEP, STEPS = .08, .02, 5
CONDITION = 32


def freeze():
    old = read(ffn.REPORT / "construction.json")
    natural_path = ffn.REPORT / "natural_confirmation/protocol.json"
    decision = read(ffn.REPORT / "natural_confirmation/decision.json")
    if set(decision["failures"]) != {"new_ru"} or decision["construction_sha256"] != sha256(ffn.REPORT / "construction.json"):
        raise ValueError("The locked Arabic-passing, Russian-limited model is required")
    natural = read(natural_path)
    tokenizer = Tokenizer.from_file(str(Path(old["path"]) / "tokenizer.json"))
    with patch.multiple(ffn, WORK=WORK, OFFSETS=OFFSETS):
        samples, sources = ffn.fetch_source()
    with patch.multiple(ffn, WORK=WORK, OFFSETS={role: first + 128 for role, first in OFFSETS.items()}):
        spare, more = ffn.fetch_source()
    sources.update({f"supplement-{key}": value for key, value in more.items()})
    used = set()
    previous = read(ffn.REPORT / "plan.json")
    for entry in previous["references"].values():
        for row in read(Path(entry["path"]))["rows"]:
            used.update(digest(ffn.base.normalize(t).encode()).hexdigest() for t in row["row"]["translation"].values())
    earlier = read(ffn.PRIOR / "plan.json")
    used.update(r["normalized_sha256"] for rows in earlier["documents"].values() for r in rows)
    blocked = set(used)
    selected, notes = {}, {}
    for role in OFFSETS:
        for language, pair in ffn.PAIRS.items():
            batches = []
            published = [*enumerate(samples[role, pair], OFFSETS[role]), *enumerate(spare[role, pair], OFFSETS[role] + 128)]
            for i, record in published:
                sentence = record[language].strip()
                normal = ffn.base.normalize(sentence)
                signature = digest(normal.encode()).hexdigest()
                if len(normal) < 8 or signature in used:
                    continue
                tokens = tokenizer.encode(sentence, add_special_tokens=False).ids[:128]
                if len(tokens) < 2:
                    continue
                used.add(signature)
                key = f"{role}-{language}-{i}"
                batches.append(({"id": key, "text_sha256": signature, "tokens_sha256": token_hash(tokens),
                                 "positions": len(tokens), "source_row": i}, tokens))
                if len(batches) == 64:
                    break
            if len(batches) < CONDITION:
                raise ValueError(f"Independent {role}, {language} has insufficient documents")
            selected[role, language] = batches
            notes[f"{role}_{language}"] = [r[0] for r in batches]
    paths = [Path(__file__), ffn.REPORT / "construction.json", ffn.REPORT / "plan.json", natural_path,
             ffn.REPORT / "natural_confirmation/decision.json", ffn.PRIOR / "plan.json", Path(ffn.__file__)]
    plan = {"anchor": old, "teacher": natural["teacher"], "teacher_files": natural["teacher_files"],
            "source_rows": sources, "references_sha256": {str(p): sha256(p) for p in paths},
            "documents": notes, "previous_training_or_probe_normalized_strings_excluded": len(blocked),
            "optimize_probe_string_overlap": 0, "parameters": old["parameters"],
            "objective": "Use full native BF16 teacher on the real same training-only text. For each document choose its highest "
                         "teacher probability approximate logical token and position; take 32 highest-probability documents "
                         "per language. Fit native anchor features in the fixed 128 basis. Decompose teacher-to-model cross-entropy "
                         "into conditional approximate-row distribution and full-softmax approximate mass. Derivative is "
                         "q-p+.5*clip((m_q-m_p)/(m_p+1e-4),+-16)*q. Add equal-weight anchor self-distillation derivative on one "
                         "hashed real position per optimization document. Six languages have equal mass in each objective. "
                         "Use 5 deterministic full-data preconditioned analytic gradient steps, natural feature Gram plus .25 times "
                         "trace-matched basis Gram. Scale direction to 2% geometric RMS step across rows, project cumulative "
                         "embedding movement to at most 8% per row, then one final BF16 store. Only change existing tied coefficients. "
                         "All logical softmax multiplicities, exact logits, shared BF16 basis and original vocab/FFN remain.",
            "probe_gates": {"all_conditional_upper_pct_lt": 0,"highest_confidence_half_upper_pct_lt": 0,
                            "arabic_natural_upper_pct_le": .25}}
    return plan, selected


def group_positions(exact, tail, size):
    multiplicity = torch.bincount(exact, minlength=size).float()
    return multiplicity.log(), (exact >= tail).nonzero()[:, 0]


@torch.inference_mode()
def traces(net, teacher, docs, role, device):
    out = []
    head = net.lm_head
    exact = head.weight.size(0)
    total_rows = exact + head.coefficients.size(0)
    alias = head.logical_rows
    log_mult, tail_ids = group_positions(alias, exact, total_rows)
    prototypes = alias[tail_ids] - exact
    for language in LANGS:
        records = []
        for meta, seq in docs[role, language]:
            ids = torch.tensor(seq, device=device)[None]
            teacher_logits = teacher(input_ids=ids, use_cache=False).logits[0, :-1].float()
            teacher_part = teacher_logits.logsumexp(-1)
            teacher_tail_logits = teacher_logits.index_select(1, tail_ids)
            top, chosen = teacher_tail_logits.max(-1)
            conditional_nll = teacher_part - top
            location = int(conditional_nll.argmin())
            token = int(tail_ids[chosen[location]])
            anchored_hidden = net.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1].contiguous()
            anchor_logits = head(anchored_hidden).float()
            anchored_nll = anchor_logits.logsumexp(-1) - anchor_logits.gather(1, ids[0, 1:, None])[:, 0]
            nll = teacher_part - teacher_logits.gather(1, ids[0, 1:, None])[:, 0]
            record = {**meta, "source": language, "targets": len(seq) - 1, "teacher_nll": float(nll.sum()),
                      "anchor_nll": float(anchored_nll.sum()), "position": location, "target": token,
                      "teacher_conditional_nll": float(conditional_nll[location]),
                      "anchor_conditional_nll": float(anchor_logits[location].logsumexp(-1) - anchor_logits[location, token])}
            if role == "fit":
                selected = int(meta["text_sha256"][:8], 16) % (len(seq) - 1)
                fit_hidden = anchored_hidden[[location, selected]]
                fit_exact = linear(fit_hidden, head.weight).float() + log_mult[:exact]
                record["fit_features"] = linear(fit_hidden, head.basis).float()
                record["fit_exact_logsumexp"] = fit_exact.logsumexp(-1)
                distribution = torch.zeros(total_rows - exact, device=device)
                distribution.scatter_add_(0, prototypes, teacher_tail_logits[location].softmax(-1))
                record["target_distribution"] = distribution
                record["target_tail_mass"] = (teacher_tail_logits[location].logsumexp(-1) - teacher_part[location]).exp()
            records.append(record)
        out.extend(records)
        print("Teacher and FFN anchor trace", role, language, len(records), flush=True)
    return out, log_mult[exact:]


def top_events(rows):
    return [row for lang in LANGS for row in sorted((r for r in rows if r["source"] == lang),
            key=lambda r: (r["teacher_conditional_nll"], r["id"]))[:CONDITION]]


def probabilities(z, c, exact_partition, alias_log_mult):
    adjusted = z @ c.T + alias_log_mult
    tail_partition = adjusted.logsumexp(-1)
    q = adjusted.softmax(-1)
    mass = (tail_partition - torch.logaddexp(tail_partition, exact_partition)).exp()
    return q, mass


def delta(q, m, p, t):
    signed_mass = ((m - t) / (t + 1e-4)).clamp(-16, 16)
    return q - p + .5 * signed_mass[:, None] * q


@torch.inference_mode()
def construct(args, plan, fit, log_mult, stock):
    conditions = top_events(fit)
    zc = torch.stack([r["fit_features"][0] for r in conditions])
    zf = torch.stack([r["fit_features"][1] for r in fit])
    fit_exact = torch.stack([r["fit_exact_logsumexp"][1] for r in fit])
    c_exact = torch.stack([r["fit_exact_logsumexp"][0] for r in conditions])
    p = torch.stack([r["target_distribution"] for r in conditions])
    masses = torch.stack([r["target_tail_mass"] for r in conditions])
    lang_mass = {k: sum(r["source"] == k for r in fit) for k in LANGS}
    point = torch.tensor([1 / (len(LANGS) * lang_mass[r["source"]]) for r in fit], device=args.device)
    basis = stock.lm_head.basis.detach()
    b = basis.float()
    c = stock.lm_head.coefficients.float()
    old_c = c.clone()
    q_natural, m_natural = probabilities(zf, c, fit_exact, log_mult)
    gram = (zf.T * point) @ zf
    geometry = b @ b.T
    gram = (gram + gram.T) * .5 + .25 * geometry * gram.diagonal().mean() / geometry.diagonal().mean()
    regularizer = torch.linalg.cholesky(gram)
    old_square = ((old_c @ geometry) * old_c).sum(-1).clamp_min(1e-20)
    trajectory = []
    for i in range(STEPS + 1):
        q, mass = probabilities(zc, c, c_exact, log_mult)
        qf, mf = probabilities(zf, c, fit_exact, log_mult)
        trajectory.append({"step": i, "conditional_cross_entropy": float(-(p * q.clamp_min(1e-30).log()).sum(-1).mean()),
                           "teacher_mass_geomean": float(masses.clamp_min(1e-30).log().mean().exp()),
                           "candidate_mass_geomean": float(mass.clamp_min(1e-30).log().mean().exp())})
        if i == STEPS:
            break
        g = delta(q, mass, p, masses).T @ zc / len(zc)
        g += (delta(qf, mf, q_natural, m_natural) * point[:, None]).T @ zf
        step = -torch.cholesky_solve(g.T, regularizer).T
        step_rms = ((step * (step @ geometry)).sum(-1).clamp_min(0) / old_square).mean().sqrt().clamp_min(1e-20)
        movement = c + (STEP / step_rms) * step - old_c
        row_rms = ((movement * (movement @ geometry)).sum(-1).clamp_min(1e-20) / old_square).sqrt()
        c = old_c + movement * (TRUST / row_rms).clamp_max(1)[:, None]
    stored = c.to(torch.bfloat16)
    path = WORK / ARM
    path.mkdir(exist_ok=True)
    origin = Path(plan["anchor"]["path"])
    for name in (*ffn.base.ASSETS, "config.json"):
        shutil.copyfile(origin / name, path / name)
    install_link(path / "model.safetensors", origin / "model.safetensors")
    save(path / "mapping.json", {**read(origin / "mapping.json"), "joint_tail_posterior_plan_sha256": sha256(REPORT / "plan.json")})
    save_file({"basis": basis.cpu(), "coefficients": stored.cpu()}, path / "vocabulary.safetensors", metadata={"format": "pt"})
    update = stored.float() - old_c
    ratio = ((update * (update @ geometry)).sum(-1).clamp_min(0) / old_square).sqrt()
    save(REPORT / "fit_audit.json", {"iterations": trajectory, "stored_input_delta_relative_rms": float(ratio.square().mean().sqrt()),
                                    "stored_input_delta_relative_max": float(ratio.max()),
                                    "optimize_conditional_target_ids": [r["target"] for r in conditions]})
    return basis, stored, path


@torch.inference_mode()
def score(args, notes, stock, teacher, docs, basis, stored, path):
    new = model_for(args, ARM)
    prompt = torch.tensor(docs["probe", "ar"][0][1], device=args.device)[None]
    logits = new(input_ids=prompt, use_cache=True, logits_to_keep=1).logits
    head, embedding = new.lm_head, new.get_input_embeddings()
    if (logits.shape != (1, 1, ffn.base.SIZE) or new.dtype != torch.bfloat16 or not logits.isfinite().all()
            or sum(p.numel() for p in new.parameters()) != notes["parameters"]
            or any(getattr(head, n) is not getattr(embedding, n) for n in ("basis", "weight", "coefficients"))
            or not head.basis.view(torch.int16).equal(basis.view(torch.int16))
            or not head.coefficients.view(torch.int16).equal(stored.view(torch.int16))):
        raise ValueError("Conditional posterior checkpoint changed native exact sizes or shared factors")
    save(REPORT / "construction.json", {"parameters": notes["parameters"], "path": str(path), "same_bf16_basis": True,
         "plan_sha256": sha256(REPORT / "plan.json"), "files": {f: sha256(path / f) for f in (*ffn.base.FILES, "vocabulary.safetensors")}})
    rows, _ = traces(stock, teacher, docs, "probe", args.device)
    chosen = top_events(rows)
    all_selected = {r["id"] for r in chosen}
    high = {r["id"] for lang in LANGS for r in [x for x in chosen if x["source"] == lang][:CONDITION // 2]}
    seen = set(read(REPORT / "fit_audit.json")["optimize_conditional_target_ids"])
    ix = {r["id"]: r for r in rows}
    for language in LANGS:
        for meta, seq in docs["probe", language]:
            r = ix[meta["id"]]
            tokens = torch.tensor(seq, device=args.device)[None]
            values = new(input_ids=tokens, use_cache=False).logits[0, :-1].float()
            total = values.logsumexp(-1)
            r["candidate_nll"] = float((total - values.gather(1, tokens[0, 1:, None])[:, 0]).sum())
            r["candidate_conditional_nll"] = float(total[r["position"]] - values[r["position"], r["target"]])
            r["condition_selected"] = r["id"] in all_selected
            r["high_confidence"] = r["id"] in high
            r["optimization_selected_same_id"] = r["target"] in seen
        print("Joint posterior native probe", language, len(docs["probe", language]), flush=True)
    csv_save(REPORT / "per_document.csv", rows)
    summary = []
    for scope, group in (("all", rows), *[(lang, [r for r in rows if r["source"] == lang]) for lang in LANGS]):
        for label, selected in (("natural", group), ("conditional", [r for r in group if r["condition_selected"]]),
                                 ("high_conditional", [r for r in group if r["high_confidence"]]),
                                 ("novel_conditional", [r for r in group if r["condition_selected"] and not r["optimization_selected_same_id"]])):
            for reference in ("anchor", "teacher"):
                def nll(key):
                    return [{"id": r["id"], "tokens": r["targets"] if label == "natural" else 1,
                             "nll": r[f"{key}_{'nll' if label == 'natural' else 'conditional_nll'}"]} for r in selected]
                _, mean, lo, hi = relative(nll("candidate"), nll(reference))
                summary.append({"language": scope, "type": label, "reference": reference, "documents": len(selected),
                                "relative_pct": mean, "lower_pct": lo, "upper_pct": hi})
    csv_save(REPORT / "summary.csv", summary)
    maxima = {(r["language"], r["type"]): r["upper_pct"] for r in summary if r["reference"] == "anchor"}
    checks = {"all_conditional": maxima["all", "conditional"] < 0, "high_conditional": maxima["all", "high_conditional"] < 0,
              "preserves_arabic_natural": maxima["ar", "natural"] <= .25}
    save(REPORT / "decision.json", {**checks, "advance": all(checks.values()), "summary_sha256": sha256(REPORT / "summary.csv")})
    print("Joint posterior conditional admission", checks, flush=True)


def run(args):
    WORK.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    plan, docs = freeze()
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Preregistered joint probability fit changed")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    old_path = Path(plan["anchor"]["path"])
    check_files(old_path, plan["anchor"]["files"])
    check_files(Path(plan["teacher"]), plan["teacher_files"])
    install_link(WORK / BASE, old_path)
    stock = model_for(args, BASE)
    teacher = load_checkpoint(Path(plan["teacher"]), args.device)
    fit, log_mult = traces(stock, teacher, docs, "fit", args.device)
    basis, stored, path = construct(args, plan, fit, log_mult, stock)
    del fit
    gc.collect()
    score(args, plan, stock, teacher, docs, basis, stored, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), report=REPORT, work=WORK, device="cuda:7"))
