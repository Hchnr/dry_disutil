"""Replay the unchanged six-term artifact against the archived four-term 800-document check."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import confirm_qwen15b_packed_tail_prior_natural as older
from export_qwen15b_six_term_tail_residual import ARM, FOUR, REPORT, WORK
from report_query_frontier import relative, save as csv_save
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_split_tail_directions import FIRST, TEACHER
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import score_task
from drydistill.qwen_six_term_tail_residual import restore_six_term_tail


OUT = REPORT / "strict_prior_natural"
BASE = older.ARM


def prepare():
    recent = read(REPORT / "fresh_natural_tail/decision.json")
    if not recent["admitted_for_follow_up"] or recent["summary_sha256"] != sha256(REPORT / "fresh_natural_tail/summary.csv"):
        raise ValueError("No independently promising six-term result for this strict continuation")
    source = FOUR / "strict_prior_natural"
    previous, fresh, historical = older.freeze()
    if read(source / "protocol.json") != previous:
        raise ValueError("The identical older 800 natural replay protocol no longer reproduces")
    existing = read(source / "decision.json")
    if existing["protocol_sha256"] != sha256(source / "protocol.json") or existing["summary_sha256"] != sha256(source / "summary.csv"):
        raise ValueError("Archived four-term and teacher scores do not match their lock")
    candidate = read(REPORT / "construction.json")
    original_four = read(FOUR / "construction.json")
    if original_four != previous["candidate"] or candidate["parameters"] != original_four["parameters"]:
        raise ValueError("Wrong six or four immutable physical entity")
    evidence = (Path(__file__), Path(older.__file__), REPORT / "construction.json", REPORT / "export_protocol.json",
                REPORT / "fresh_natural_tail/decision.json", REPORT / "fresh_natural_tail/summary.csv",
                source / "protocol.json", source / "decision.json", source / "per_document.csv",
                FOUR / "construction.json", Path("src/drydistill/qwen_six_term_tail_residual.py"),
                Path("src/drydistill/eval_score.py"))
    return {"candidate": candidate, "four_term": original_four, "complete_teacher": previous["complete_teacher"],
            "exact_frozen_800_document_scope": previous["documents"], "current_runtime_buffer_bytes": candidate["native_output_cache_bytes"],
            "source_sha256": {str(p):sha256(p) for p in evidence}, "original_gate": "Every full-doc teacher PPL pair upper ≤+2%; "
            "all 10 frozen natural panels needed before original utility. No further candidate or document selection.",
            "matched_exposure": "After fixed scoring, same approximate-input/target membership, no cohort retuning."}, fresh, historical


def native(args, role):
    net = model_for(args, role)
    if role == ARM:
        net = restore_six_term_tail(net, read(REPORT / "construction.json")["cpu_dictionary_sha256"])
    return net


@torch.inference_mode()
def run(args):
    OUT.mkdir(exist_ok=True)
    plan, fresh, history = prepare()
    freeze = OUT / "protocol.json"
    if freeze.exists() and read(freeze) != plan:
        raise ValueError("The six-term exact 800 protocol changed")
    if not freeze.exists():
        save(freeze, plan)
    if args.action == "freeze":
        return
    check_files(Path(plan["candidate"]["path"]), plan["candidate"]["files"])
    check_files(Path(plan["four_term"]["path"]), plan["four_term"]["files"])
    check_files(Path(plan["complete_teacher"]["path"]), plan["complete_teacher"]["files"])
    if args.action == "utility":
        gate = read(OUT / "decision.json")
        if not gate["strict_all_ten_pass"] or gate["protocol_sha256"] != sha256(freeze):
            raise ValueError("The six-term strict benchmark did not qualify")
        import score_qwen15b_vocab_subspace as execution
        prior = read(FIRST / "plan.json")
        settings = {**prior, "old_language": prior["original_rank512_raw_scores"],
                    "parameters": {ARM: plan["candidate"]["parameters"]}}
        with patch.object(execution, "model_for", native):
            formal(args, settings, {"files": {ARM: plan["candidate"]["files"]}}, [ARM])
        return
    model = native(args, ARM)
    if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != plan["candidate"]["parameters"]:
        raise ValueError("Native loaded model differs from exact fixed persisted-budget entity")
    current = {}
    for name, docs in older.inputs({**fresh, **history}).items():
        current[name] = score_task(model, docs, SETTINGS["logits_chunk"], True)
        print("Six-term strict original panel", name, len(current[name]), flush=True)
    with (FOUR / "strict_prior_natural/per_document.csv").open() as fp:
        source = {(r["cohort"], r["id"]): r for r in csv.DictReader(fp)}
    summary, raw, exposure = [], [], []
    for name, rows in current.items():
        anchors = {}
        for role, column in ((BASE, "candidate_nll"), (TEACHER, "teacher_nll")):
            control = [{"id": r["id"], "tokens": int(source[name,r["id"]]["tokens"]),
                        "nll": float(source[name,r["id"]][column])} for r in rows]
            check_rows(rows, control)
            anchors[role] = control
            _, change, lo, hi = relative(rows, control)
            summary.append({"cohort": name, "reference": role, "documents": len(rows), "relative_pct": change,
                            "lower_pct": lo, "upper_pct": hi})
        records = []
        for i, row in enumerate(rows):
            earlier = source[name, row["id"]]
            records.append({"cohort": name, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                            "approximate_input_hits": int(earlier["approximate_input_hits"]),
                            "approximate_target_hits": int(earlier["approximate_target_hits"]),
                            **{f"{role}_nll": v[i]["nll"] for role,v in anchors.items()}})
        raw.extend(records)
        for partition, subset in (("tail_seen", [r for r in records if r["approximate_input_hits"] or r["approximate_target_hits"]]),
                                  ("no_tail", [r for r in records if not(r["approximate_input_hits"] or r["approximate_target_hits"])])):
            if not subset:
                continue
            def values(key):
                return [{"id": r["id"], "tokens": r["tokens"], "nll": r[f"{key}_nll"]} for r in subset]
            for role in (TEACHER,BASE):
                _, change, lo, hi = relative(values("candidate"), values(role))
                exposure.append({"cohort": name, "partition": partition, "reference": role, "documents": len(subset),
                                 "true_approximate_targets": sum(r["approximate_target_hits"] for r in subset),
                                 "relative_pct": change, "lower_pct": lo, "upper_pct": hi})
    if len(raw)!=800 or len(current)!=10:
        raise ValueError("Strict natural score omitted a frozen case/domain")
    csv_save(OUT / "summary.csv", summary)
    csv_save(OUT / "per_document.csv", raw)
    csv_save(OUT / "matched_exposure_summary.csv", exposure)
    misses = {r["cohort"]:r["upper_pct"] for r in summary if r["reference"]==TEACHER and r["upper_pct"]>2}
    decision = {"strict_all_ten_pass":not misses,"failures":misses,"protocol_sha256":sha256(freeze),
                "summary_sha256":sha256(OUT / "summary.csv"),"exposure_sha256":sha256(OUT / "matched_exposure_summary.csv")}
    save(OUT / "decision.json", decision)
    print("Six-term natural confirmation", decision, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run","utility"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), work=WORK, report=REPORT, device="cuda:7"))
