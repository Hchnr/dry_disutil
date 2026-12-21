"""Verify all original document pairs for fixed-shape FFN donor compensation."""

from math import exp, fsum, isclose
from pathlib import Path

from drydistill.eval_data import read_jsonl
import olmo32b_ffn_adjoint_donor_body as trial


def rows(path):
    source = list(read_jsonl(path))
    result = {str(row["id"]): row for row in source}
    if len(source) != len(result):
        raise ValueError(f"Duplicate document in {path}")
    return result


def summarize(records, name):
    signal = [row[name] for row in records]
    nll = fsum(signal)
    tokens = sum(row["tokens"] for row in records)
    return {"documents": len(records), "target_tokens": tokens, "total_nll_delta": nll,
            "ppl_ratio": exp(nll/tokens), "improved_documents": sum(x < 0 for x in signal),
            "degraded_documents": sum(x > 0 for x in signal), "tied_documents": sum(x == 0 for x in signal)}


def run():
    root = trial.REPORT
    protocol = trial.base.read(root / "protocol.json")
    archive = trial.base.read(trial.shared.REPORT / "protocol.json")
    selection = trial.base.read(root / "selection.json")
    original = trial.base.read(root / "paired_body_development.json")
    admissions = {role: trial.base.read(root / role / "admission.json") for role in trial.ROLES}
    for role, score in admissions.items():
        if trial.shared.sha256(root / role / "admission.json") != selection["receipt_hashes"][role]:
            raise ValueError("An original native admission receipt changed")
        if not score["native_parity"]:
            raise ValueError("Only physically interoperable heads may enter the document audit")
    verified = {}
    for task in (*trial.shared.TASKS, "fresh_c4"):
        fresh = task == "fresh_c4"
        rel = Path("fresh_c4.jsonl") if fresh else Path("development") / f"{task}.jsonl"
        teacher = (trial.first.accepted.GLOBAL / "teacher/fresh_c4.jsonl" if fresh
                   else trial.shared.DEV / "teacher" / f"{task}.jsonl")
        maps = {"teacher": teacher, "parent": trial.PARENT_REPORT / rel,
                "fold": root / trial.ROLES[0] / rel, "cut": root / trial.ROLES[1] / rel}
        hashes = {key: trial.shared.sha256(path) for key, path in maps.items()}
        expected_teacher = (protocol["source_sha256"][str(teacher)] if fresh else archive["development_source_sha256"][task])
        if hashes["teacher"] != expected_teacher or hashes["parent"] != protocol["source_sha256"][str(maps["parent"])]:
            raise ValueError("A parent or original teacher score inventory changed")
        if not fresh and any(hashes[key] != admissions[role]["development"][task]["scores_sha256"]
                             for key, role in zip(("fold", "cut"), trial.ROLES, strict=True)):
            raise ValueError("A raw native candidate score does not match admission")
        cohorts = {name: rows(path) for name, path in maps.items()}
        if any(r.keys() != cohorts["teacher"].keys() for r in cohorts.values()):
            raise ValueError("The paired original development cohorts have different document IDs")
        records = []
        for item in sorted(cohorts["teacher"]):
            tokens = {int(score[item]["tokens"]) for score in cohorts.values()}
            if len(tokens) != 1:
                raise ValueError("An original development document changed its target count")
            score = {f"{arm}_nll": float(doc[item]["nll"]) for arm, doc in cohorts.items()}
            records.append({"id": item, "tokens": tokens.pop(), **score,
                            "fold_vs_parent": score["fold_nll"] - score["parent_nll"],
                            "cut_vs_parent": score["cut_nll"] - score["parent_nll"],
                            "fold_vs_same_mask_cut": score["fold_nll"] - score["cut_nll"]})
        aggregated = {name: summarize(records, name) for name in ("fold_vs_parent", "cut_vs_parent", "fold_vs_same_mask_cut")}
        for a, b in (("fold_vs_parent", trial.ROLES[0]), ("cut_vs_parent", trial.ROLES[1]),
                     ("fold_vs_same_mask_cut", "folded_vs_same_mask_cut")):
            if not isclose(aggregated[a]["ppl_ratio"], original[task][b]["ppl_ratio"], rel_tol=1e-12):
                raise ValueError("Native per-document pair does not reproduce the official result")
        verified[task] = {"score_sha256": hashes, "paired": aggregated, "documents": records}
        print(task, {name: [v["total_nll_delta"], v["improved_documents"], v["degraded_documents"]]
                     for name, v in aggregated.items()}, flush=True)
    trial.shared.save(root / "paired_body_per_document_audit.json",
                      {"original_paired_receipt_sha256": trial.shared.sha256(root / "paired_body_development.json"),
                       "development": verified})


if __name__ == "__main__":
    run()
