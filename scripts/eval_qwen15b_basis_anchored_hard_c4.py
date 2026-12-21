"""Replay one archived high-exposure C4 cohort after the independent probe gate."""

import csv
from pathlib import Path
from types import SimpleNamespace

from eval_qwen15b_retied_tail_followup import ARM as TOKENIZER_ROLE, baseline_inputs
from report_query_frontier import relative, save as csv_save
from score_qwen15b_basis_anchored_context import ARM, OLD, REPORT, STRONG, WORK, model_for, read, sha256
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_split_tail_directions import ALLOC, REPORT as PREVIOUS

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task


def main():
    data = REPORT / "plan.json"
    plan = read(data)
    model = read(REPORT / "construction.json")
    decision = read(REPORT / "decision.json")
    if (not decision["advance"] or not decision["conditionally_improves"] or not decision["naturally_preserves_anchor"]
            or sha256(REPORT / "summary.csv") != decision["summary_sha256"] or model["plan_sha256"] != sha256(data)):
        raise ValueError("This exact entity did not pass the independent conditional and natural prerequisites")
    raw = PREVIOUS / "confirmation/per_document.csv"
    files = (Path(__file__), data, REPORT / "construction.json", REPORT / "decision.json", raw,
             PREVIOUS / "plan.json", PREVIOUS / "confirmation/decisions.json",
             Path("src/drydistill/eval_score.py"), Path("scripts/eval_qwen15b_retied_tail_followup.py"))
    out = REPORT / "old_hard_c4"
    out.mkdir(exist_ok=True)
    protocol = {"previously_opened_scope": "Fixed descriptive C4 check with true next tokens in the parent plan; no recipe change",
                "candidate": model, "scoring": SETTINGS, "cohort": plan["original_known_hard"],
                "references": {str(f): sha256(f) for f in files},
                "teacher_upper_percent_reference": 2, "paired_improvement_upper_percent": 0}
    path = out / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Frozen descriptive continuation changed")
    if not path.exists():
        save(path, protocol)
    original = read(PREVIOUS / "plan.json")
    if sha256(PREVIOUS / "plan.json") != plan["original_split_plan_sha256"] or protocol["cohort"] != original["old_hard_C4"]:
        raise ValueError("Hard C4 corpus differs from the prior matched comparison")
    check_files(Path(model["path"]), model["files"])
    inputs = baseline_inputs({"old_hard_C4": protocol["cohort"], "checkpoints": {TOKENIZER_ROLE: {"path": plan["source"]}}})
    net = model_for(SimpleNamespace(device="cuda:7", work=WORK), ARM)
    scores = score_task(net, list(batches(list(inputs), SETTINGS["tokens_per_batch"])), SETTINGS["logits_chunk"], True)
    with raw.open() as f:
        old = [r for r in csv.DictReader(f) if r["cohort"] == "old_known_hard_c4"]
    refs = {key: [{"id": r["id"], "tokens": int(r["tokens"]), "nll": float(r[column])} for r in old]
            for key, column in (("teacher", "teacher_nll"), (OLD, f"{OLD}_nll"), (ALLOC, f"{ALLOC}_nll"),
                                (STRONG, f"{STRONG}_nll"), ("shared96_input8_output24", "candidate_nll"))}
    summary = []
    for role, rows in refs.items():
        check_rows(scores, rows)
        ppl, delta, lo, hi = relative(scores, rows)
        summary.append({"reference": role, "documents": len(rows), "ppl": ppl,
                        "relative_ppl_pct": delta, "lower_pct": lo, "upper_pct": hi})
    csv_save(out / "summary.csv", summary)
    csv_save(out / "per_document.csv", [{"id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                                       **{f"{key}_nll": vals[i]["nll"] for key, vals in refs.items()}}
                                      for i, row in enumerate(scores)])
    save(out / "completion.json", {"protocol_sha256": sha256(path), "summary_sha256": sha256(out / "summary.csv"),
                                   "literal_old_c4_teacher_upper_at_most_two": summary[0]["upper_pct"] <= 2,
                                   "beats_old_equal_parameter_anchor": summary[1]["upper_pct"] < 0})
    print(summary, flush=True)


if __name__ == "__main__":
    main()
