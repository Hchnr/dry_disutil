"""Score true rare targets from two previously opened natural-text checks."""

import csv
import gc
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from eval_qwen15b_row_trust_role_attribution import inputs as historical_languages
from report_query_frontier import relative, save as csv_save
from score_qwen15b_joint_tail_posterior import ARM, BASE, REPORT, WORK, model_for
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_split_tail_directions import archived_lines, token_hash
from score_qwen15b_vocab_subspace import read
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save


OUT = REPORT / "natural_confirmation"


@torch.inference_mode()
def audit():
    protocol, candidate = read(OUT / "protocol.json"), read(REPORT / "construction.json")
    target = Path(candidate["path"])
    check_files(target, candidate["files"])
    tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
    mapping = read(target / "mapping.json")
    alias, boundary = mapping["tail_to_prototype"], mapping["physical_size"]
    known_optimization_ids = set(read(REPORT / "fit_audit.json")["optimize_conditional_target_ids"])
    source = archived_lines(Path(protocol["new_languages"]["official_manifest"]), "fresh_official", True)
    chinese = []
    for row in protocol["new_languages"]["documents"]["zh"]:
        seq = tokenizer.encode("\n".join(source["en-zh"][i]["zh"].strip() for i in row["row_ids"]),
                               add_special_tokens=False).ids[:512]
        if token_hash(seq) != row["token_sha256"]:
            raise ValueError("The scored new Chinese inputs cannot be recovered")
        chinese.append((row["id"], seq))
    docs = {"new_ru": historical_languages(tokenizer)["new_ru"], "fresh_zh": chinese}
    tested, rows, exposure = {}, {}, {}
    for name, group in docs.items():
        for key, ids in group:
            exposure[name, key] = any(alias[token] >= boundary for token in ids)
            for i, token in enumerate(ids[1:]):
                if alias[token] >= boundary:
                    tested[name, key] = ids
                    rows[name, key, i] = {"cohort": name, "id": key, "position": i, "true_target_id": token,
                                         "teacher_condition_selected_in_optimization": token in known_optimization_ids}
    for role in ("teacher", BASE, ARM):
        if role == "teacher":
            path = Path(protocol["teacher"])
            check_files(path, protocol["teacher_files"])
            model = load_checkpoint(path, "cuda:7")
        else:
            model = model_for(SimpleNamespace(work=WORK, device="cuda:7"), role)
        for (name, key), ids in tested.items():
            values = model(input_ids=torch.tensor(ids, device="cuda:7")[None], use_cache=False).logits[0, :-1].float()
            for i, token in enumerate(ids[1:]):
                if (name, key, i) in rows:
                    rows[name, key, i][f"{role}_nll"] = float(values[i].logsumexp(-1) - values[i, token])
        del model
        gc.collect()
    raw = list(rows.values())
    csv_save(OUT / "actual_rare_targets.csv", raw)
    real_summary = []
    for name in docs:
        subset = [r for r in raw if r["cohort"] == name]
        mean = {k: sum(r[f"{k}_nll"] for r in subset) / len(subset) for k in ("teacher", BASE, ARM)}
        real_summary.append({"cohort": name, "document_count": len({r["id"] for r in subset}), "rare_targets": len(subset),
                             "true_target_ids_seen_in_fit_conditions": sum(r["teacher_condition_selected_in_optimization"] for r in subset),
                             **{f"{k}_geom_probability": math.exp(-amount) for k, amount in mean.items()}})
    csv_save(OUT / "actual_rare_target_summary.csv", real_summary)
    with (OUT / "per_document.csv").open() as f:
        measured = [r for r in csv.DictReader(f) if r["cohort"] in docs]
    diag = []
    for name in docs:
        for subset in ("all", "exposed", "unexposed"):
            group = [r for r in measured if r["cohort"] == name and
                     (subset == "all" or exposure[name, r["id"]] == (subset == "exposed"))]
            if not group:
                continue
            def nll(k):
                return [{"id": r["id"], "tokens": int(r["tokens"]), "nll": float(r[k])} for r in group]
            for a,b in (("candidate_nll", "teacher_nll"), (f"{BASE}_nll", "teacher_nll"), ("candidate_nll", f"{BASE}_nll")):
                _, value, lo, hi = relative(nll(a), nll(b))
                diag.append({"cohort": name, "exposure_group": subset, "candidate": a, "reference": b, "documents": len(group),
                             "relative_pct": value, "lower_pct": lo, "upper_pct": hi})
    csv_save(OUT / "historical_ru_and_fresh_zh_exposure.csv", diag)
    save(OUT / "diagnosis_receipt.json", {"scope": "diagnosis only after fixed natural scores",
         "natural_summary_sha256": sha256(OUT / "summary.csv"), "target_detail_sha256": sha256(OUT / "actual_rare_targets.csv"),
         "exposure_summary_sha256": sha256(OUT / "historical_ru_and_fresh_zh_exposure.csv")})
    print(real_summary, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    audit()
