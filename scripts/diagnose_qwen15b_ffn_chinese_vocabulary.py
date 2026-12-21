"""Measure Qwen FFN-by-exact-vocabulary interactions on fixed Chinese texts."""

import argparse
import csv
import gc
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from compression_nll import load_checkpoint
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn

import confirm_qwen15b_packed_tail_prior_natural as packed_history
import score_qwen15b_ffn_cross_depth as narrow
import score_qwen15b_ffn_target_fold as wider
from report_query_frontier import save as save_csv
from score_qwen15b_eight_term_tail_natural import RAW_POOL, old_publication_rows
from score_qwen15b_multilingual_ffn import SETTINGS
from score_qwen15b_rank512_causal_vocab import FullVocabularyOutput
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_split_tail_directions import archived_lines, normalize
from score_qwen15b_vocab_subspace import EMBED, read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import score_batch

ROOT = narrow.REPORT.parent
REPORT = narrow.REPORT / "chinese_vocabulary_factorial"
DEVICE = "cuda:1"
PAIR = "en-zh"
SALT = "qwen15b-ffn-chinese-exact-input-output-factorial-v1"
ARM = {"native": (False, False), "exact_in": (True, False), "exact_out": (False, True), "exact_both": (True, True)}
MODELS = {"wider": wider, "narrower": narrow}
SCORER = narrow.prior.screen.scorer
HISTORY = {name: module.REPORT / "strict_prior_natural" for name, module in MODELS.items()}


def historic(tokenizer):
    source = packed_history.PREVIOUS / "natural_confirmation/protocol.json"
    protocol = read(source)["new_languages"]
    manifest = Path(protocol["official_manifest"])
    raw = archived_lines(manifest, "fresh_official", True)[PAIR]
    expected = read(HISTORY["narrower"] / "protocol.json")["exact_frozen_800_document_scope"]["fresh_zh"]
    rows = []
    for fixed, old in zip(expected, protocol["documents"]["zh"], strict=True):
        text = "\n".join(raw[i]["zh"].strip() for i in old["row_ids"])
        tokens = tokenizer.encode(text, add_special_tokens=False).ids[:512]
        if fixed != {"id": old["id"], "token_sha256": token_hash(tokens), "targets": len(tokens) - 1}:
            raise ValueError("The 72 original Chinese inputs changed")
        rows.append((old["id"], tokens))
    return rows, source, manifest


def earlier_opus(tokenizer):
    pool = narrow.prior.screen.earlier
    previous = sorted(p for p in ROOT.glob("qwen15b_*/**/protocol.json")
                      if p.parent != REPORT and "new_opus" in read(p))
    with patch.multiple(pool, PREVIOUS=previous, SIX=pool.SIX):
        texts, indices, refs = old_publication_rows(tokenizer)
    known_texts, known_idx, raw_refs = SCORER.historical_opus(tokenizer)
    known_texts.update(texts)
    for pair, ids in indices.items():
        known_idx[pair].update(ids)
    archives = sorted(p for p in ROOT.glob("qwen15b_*/**/protocol.json") if "new_languages" in read(p))
    for path in archives:
        archive = read(path)["new_languages"]
        documents = archive.get("documents", {}).get("zh", [])
        if not documents or "official_manifest" not in archive or not isinstance(documents, list):
            continue
        manifest = Path(archive["official_manifest"])
        if not manifest.is_file():
            raise ValueError("A known Chinese validation provenance file is unavailable")
        public = archived_lines(manifest, "fresh_official", True)[PAIR]
        for row in documents:
            ids = row["row_ids"]
            for i in ids:
                known_texts.update(normalize(t) for t in public[i].values())
            known_idx[PAIR].update(ids)
        refs[str(path)] = sha256(path)
        refs[str(manifest)] = sha256(manifest)
    return known_texts, known_idx, {**refs, **raw_refs}


def freeze():
    artifacts = {name: read(module.REPORT / "construction.json") for name, module in MODELS.items()}
    student = Path(artifacts["wider"]["path"])
    maps = [read(Path(meta["path"]) / "mapping.json") for meta in artifacts.values()]
    mapping = maps[0]
    if (maps[0]["tail_to_prototype"] != maps[1]["tail_to_prototype"] or mapping["subspace_rank"] != 128
            or any(artifacts["wider"]["files"][key] != artifacts["narrower"]["files"][key]
                   for key in ("tokenizer.json", "vocabulary.safetensors"))
            or artifacts["wider"]["parameters"] - artifacts["narrower"]["parameters"] != 608256):
        raise ValueError("The two physical checkpoints left their matched vocabulary or fixed incremental budget")
    teacher = read(HISTORY["narrower"] / "protocol.json")["complete_teacher"]
    if teacher["files"]["tokenizer.json"] != artifacts["wider"]["files"]["tokenizer.json"]:
        raise ValueError("Teacher and both students must have identical tokenizer IDs")
    tokenizer = Tokenizer.from_file(str(student / "tokenizer.json"))
    historical, old_source, manifest = historic(tokenizer)
    excluded = earlier_opus(tokenizer)
    with patch.multiple(SCORER, WORK=RAW_POOL, SALT=SALT, LANGS={"zh": PAIR}, EXPOSED=72,
                        UNEXPOSED=36, MAX_GROUPS=384, historical_opus=lambda _: excluded):
        fresh, notes = SCORER.choose_opus(tokenizer, mapping)
    hits = sum(x["approximate_target_hits"] for x in notes["cohorts"]["zh_exposed"]["documents"])
    if len(fresh["zh_exposed"]) != 72 or len(fresh["zh_unexposed"]) != 36 or hits < 72:
        raise ValueError("The fresh observed exposure no longer meets the registered coverage")
    refs = (Path(__file__), Path(wider.__file__), Path(narrow.__file__), Path(SCORER.__file__),
            Path("src/drydistill/eval_score.py"), old_source, manifest,
            *(module.REPORT / "construction.json" for module in MODELS.values()),
            *(folder / name for folder in HISTORY.values() for name in ("protocol.json", "decision.json", "per_document.csv")))
    plan = {"sources": {str(p): sha256(p) for p in refs}, "checkpoints": artifacts, "teacher": teacher,
            "input_output_exact_arms": ARM, "device": DEVICE, "settings": SETTINGS, "fresh": notes,
            "historical_zh": [{"id": key, "targets": len(ids) - 1, "token_sha256": token_hash(ids)}
                              for key, ids in historical],
            "scope": "Inference only. No fit, new matrix, tokenizer changes, row reselection, or quality gate changes. "
                     "Archives are diagnostic, and the new exposed cohort is selected by fixed logical membership "
                     "only. Use the original tied dense teacher table for exact input and/or output. "
                     "Hold all actual FFN, normalization, and attention weights fixed within each backbone.",
            "analysis": "Compare paired backbone NLL delta under four vocabulary settings. Report baseline delta "
                        "contrasts, changes in delta induced by each restoration, and three-factor contrast. "
                        "Use paired document bootstrap (10000 fixed draws) on complete softmax true target NLL. "
                        "Historical exposed/no-exposed groups remain descriptive, and fresh targeted cases are separate."
            }
    cases = {"historical": historical, **fresh}
    return plan, cases, mapping


def historical_scores(path):
    with (path / "per_document.csv").open() as f:
        return {row["id"]: row for row in csv.DictReader(f) if row["cohort"] == "fresh_zh"}


@torch.inference_mode()
def score_all(model, prepared):
    answer = {}
    for group, batches in prepared.items():
        rows = {}
        for batch in batches:
            loss = score_batch(model, batch, SETTINGS["logits_chunk"], True).cpu().numpy().astype(np.float64)
            ofs = 0
            for sequence in batch.rows:
                n = sequence.sizes[0]
                if sequence.item in rows or n != len(sequence.targets):
                    raise ValueError("Chinese diagnostics require one contiguous historical sequence per document")
                rows[sequence.item] = loss[ofs:ofs + n]
                ofs += n
            if ofs != len(loss):
                raise ValueError("Incomplete original full-vocabulary scoring")
        answer[group] = rows
    return answer


def compare_arms(matrix, counts):
    b = {k: (matrix[f"narrower_{k}"] - matrix[f"wider_{k}"]) for k in ARM}
    base = b["native"]
    return {
        **{f"backbone_{k}": n for k, n in b.items()},
        "interaction_exact_in": b["exact_in"] - base,
        "interaction_exact_out": b["exact_out"] - base,
        "interaction_exact_both": b["exact_both"] - base,
        "interaction_three_way": b["exact_both"] - b["exact_in"] - b["exact_out"] + base,
        **{f"{m}_restore_{k}": matrix[f"{m}_{k}"] - matrix[f"{m}_native"]
           for m in MODELS for k in ARM if k != "native"},
        **{f"{m}_vs_teacher_{k}": matrix[f"{m}_{k}"] - matrix["teacher"] for m in MODELS for k in ARM},
    }


def contrast_summary(data):
    summary = []
    for (cohort, subset, positions), rows in sorted(data.items()):
        if len(rows) <= 1:
            continue
        counts = np.array([r["tokens"] for r in rows])
        draws = np.random.default_rng(20261219).integers(len(rows), size=(10000, len(rows)))
        sampled_count = counts[draws].sum(1)
        terms = compare_arms({key: np.array([r[key] for r in rows]) for key in rows[0] if key not in ("id", "tokens")}, counts)
        for name, per_doc in terms.items():
            p = per_doc.sum() / counts.sum()
            lo, hi = np.quantile(per_doc[draws].sum(1) / sampled_count, (.025, .975))
            summary.append({"cohort": cohort, "exposure": subset, "scored_positions": positions, "contrast": name,
                            "documents": len(rows), "targets": int(counts.sum()), "mean_nll_difference": p,
                            "lower_nll": lo, "upper_nll": hi, "exp_nll_difference_pct": 100 * np.expm1(p),
                            "lower_pct": 100 * np.expm1(lo), "upper_pct": 100 * np.expm1(hi)})
    return summary


@torch.inference_mode()
def run(plan, cases, mapping):
    for receipt in (*plan["checkpoints"].values(), plan["teacher"]):
        check_files(Path(receipt["path"]), receipt["files"])
    prepared = packed_history.inputs(cases)
    teacher_path = Path(plan["teacher"]["path"])
    if not read(teacher_path / "config.json")["tie_word_embeddings"]:
        raise ValueError("The dense teacher's exact axes are not tied")
    with safe_open(teacher_path / "model.safetensors", framework="pt", device="cpu") as dense:
        if any(key.startswith("lm_head.") for key in dense.keys()):
            raise ValueError("This read-only intervention requires the sole tied dense teacher tensor")
        exact_table = dense.get_tensor(EMBED).to(DEVICE)
    if exact_table.dtype != torch.bfloat16 or exact_table.shape != (151936, 1536):
        raise ValueError("Incorrect exact teacher vocabulary")
    embed = nn.Embedding.from_pretrained(exact_table, freeze=True)
    head = FullVocabularyOutput(embed.weight)
    outcomes = {}
    expected_body = {}
    for name, loader in MODELS.items():
        model = loader.native(DEVICE)
        old_in, old_out = model.get_input_embeddings(), model.get_output_embeddings()
        storage = {(k, v.data_ptr(), tuple(v.shape)) for k, v in model.model.named_parameters()
                   if not k.startswith("embed_tokens.")}
        expected_body[name] = len(storage)
        for kind, (i, o) in ARM.items():
            model.set_input_embeddings(embed if i else old_in)
            model.set_output_embeddings(head if o else old_out)
            if storage != {(k, v.data_ptr(), tuple(v.shape)) for k, v in model.model.named_parameters()
                           if not k.startswith("embed_tokens.")}:
                raise ValueError("Restoring an axis changed a main-trunk tensor")
            outcomes[f"{name}_{kind}"] = score_all(model, prepared)
            print("BF16 factorial arm", name, kind, {k: len(v) for k, v in outcomes[f"{name}_{kind}"].items()}, flush=True)
        del model, old_in, old_out
        gc.collect()
    teacher = load_checkpoint(teacher_path, DEVICE)
    if teacher.get_input_embeddings().weight is not teacher.get_output_embeddings().weight:
        raise ValueError("Dense comparison no longer uses the exact tied teacher table")
    outcomes["teacher"] = score_all(teacher, prepared)
    del teacher
    print("BF16 complete teacher", {k: len(v) for k, v in outcomes["teacher"].items()}, flush=True)
    approximate = np.asarray(mapping["tail_to_prototype"]) >= mapping["physical_size"]
    notes, tokens_report, per_doc, no_input_checks = defaultdict(list), [], [], defaultdict(int)
    parity = {}
    for role in (*MODELS, "teacher"):
        hist = historical_scores(HISTORY["narrower" if role == "teacher" else role])
        historical = outcomes["teacher" if role == "teacher" else f"{role}_native"]["historical"]
        col = "teacher_nll" if role == "teacher" else "candidate_nll"
        differences = [abs(float(hist[key][col]) - float(values.sum())) for key, values in historical.items()]
        parity[role] = {"documents": len(differences), "nll_sum_max_abs_delta": max(differences),
                        "documents_bit_identical_nll": sum(x == 0 for x in differences)}
        if max(differences) > .05:
            raise ValueError("The historical exact-format score did not reproduce within the BF16 device check")
    for group, docs in cases.items():
        for key, ids in docs:
            ar = np.asarray(ids)
            target_hit = approximate[ar[1:]]
            prefix_hit = np.maximum.accumulate(approximate[ar[:-1]])
            exposure = "tail_seen" if target_hit.any() or prefix_hit.any() else "no_tail"
            a = {mode: data[group][key] for mode, data in outcomes.items()}
            if any(len(val) != len(target_hit) for val in a.values()):
                raise ValueError("Native arms do not pair on the physical original target axes")
            clean = ~prefix_hit
            for name in MODELS:
                for original, restored in (("native", "exact_in"), ("exact_out", "exact_both")):
                    unequal = int(np.count_nonzero(a[f"{name}_{original}"][clean] != a[f"{name}_{restored}"][clean]))
                    no_input_checks[f"{name}_{original}_compared_positions"] += int(clean.sum())
                    no_input_checks[f"{name}_{original}_unequal_positions"] += unequal
                    if unequal:
                        raise ValueError("Exact input restoration changed NLL before any compressed input")
            per_doc.append({"cohort": group, "exposure": exposure, "id": key, "tokens": len(target_hit),
                            "approx_targets": int(target_hit.sum()), "positions_conditioned_on_approx_input": int(prefix_hit.sum()),
                            **{mode: float(v.sum()) for mode, v in a.items()}})
            if len(target_hit):
                masks = {"all": np.ones(len(target_hit), dtype=bool), "approx_target": target_hit,
                         "exact_target_after_approx_input": ~target_hit & prefix_hit,
                         "exact_target_without_approx_input": ~target_hit & ~prefix_hit}
                for scope, mask in masks.items():
                    if mask.any():
                        row = {"id": key, "tokens": int(mask.sum()), **{mode: v[mask].sum() for mode, v in a.items()}}
                        notes[group, "all", scope].append(row)
                        notes[group, exposure, scope].append(row)
            for j, label in enumerate(ar[1:]):
                tokens_report.append({"cohort": group, "id": key, "position": j, "target_id": int(label),
                                      "approx_target": bool(target_hit[j]), "approx_input_in_prefix": bool(prefix_hit[j]),
                                      **{mode: float(v[j]) for mode, v in a.items()}})
    save_csv(REPORT / "per_document.csv", per_doc)
    save_csv(REPORT / "per_target.csv", tokens_report)
    save_csv(REPORT / "contrasts.csv", contrast_summary(notes))
    save(REPORT / "audit.json", {"source_protocol_sha256": sha256(REPORT / "protocol.json"),
                                "historical_score_parity_vs_prior": parity, "no_approx_input_effect_check": no_input_checks,
                                "unchanged_main_trunk_tensors_by_model": expected_body, "scored_documents": len(per_doc),
                                "contrasts_sha256": sha256(REPORT / "contrasts.csv"),
                                "raw_targets_sha256": sha256(REPORT / "per_target.csv"),
                                "original_strict_gate_remains_failed": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    protocol, docs, mapping = freeze()
    lock = REPORT / "protocol.json"
    # JSON arrays differ from Python tuples only by serialization.
    if lock.exists():
        import json
        if read(lock) != json.loads(json.dumps(protocol)):
            raise ValueError("The locked 2x2x2 Chinese vocabulary experiment changed")
    else:
        save(lock, protocol)
    if action == "run":
        run(protocol, docs, mapping)
