"""Freeze and score the 5.4/5.6 Q/K allocations on a new C4 host holdout."""

import argparse
import csv
import json
from pathlib import Path

from report_query_frontier import relative, save
from report_query_history_confirmation import checked_student, checkpoint_files
from report_query_output_kl_swaps import checked_result

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run

TASK = "wiki_c4_confirmation"
MODELS = {
    "teacher": Path("data/models/olmo-base"),
    "shift56": Path("/tmp/dry_disutil_20261218/query_history_cross_ffn/historycorrffn2048"),
    "shift54": Path("/tmp/dry_disutil_20261218/query_history_cross_ffn_shift54/historycorrffn2048"),
}
DEVELOPMENT = Path("results/query_history_cross_ffn_shift54")


def freeze(args):
    manifest = args.data / "manifest.json"
    spec = json.loads(manifest.read_text())[TASK]
    input_file = args.data / (TASK + ".jsonl")
    provenance = args.data / "provenance.json"
    if spec["items"] != 512 or spec["sha256"] != sha256(input_file) or spec["provenance_sha256"] != sha256(provenance):
        raise ValueError("The predeclared fresh C4 holdout changed or is incomplete")
    files = [manifest, input_file, provenance, Path("src/drydistill/olmo_rope.py"), Path("scripts/compression_nll.py"),
             Path("src/drydistill/eval_score.py"), Path(__file__), Path("scripts/prepare_c4_host_holdout.py")]
    for candidate in MODELS.values():
        files.extend(checkpoint_files(candidate))
    gate = {}
    for name in ("wiki_pg19_validation", "wiki_c4_validation"):
        folder = DEVELOPMENT / name
        track = folder / "summary.csv"
        with track.open(encoding="utf-8", newline="") as handle:
            row = next(row for row in csv.DictReader(handle) if row["name"] == "historycorrffn2048")
        if float(row["ppl_ratio_ci_hi"]) > 1.02 or int(row["parameters"]) != 6_860_128_256:
            raise ValueError(f"Candidate did not qualify on {name}")
        meta, _ = read_run(folder / "historycorrffn2048")
        checked_student(meta, MODELS["shift54"])
        files.append(track)
        gate[name] = row
    hashes = {str(path): sha256(path) for path in files}
    for label in ("shift56", "shift54"):
        path = MODELS[label]
        record = json.loads((path / "mapping.json").read_text())
        if record["model_sha256"] != hashes[str(path / "model.safetensors")]:
            raise ValueError(f"Model weights changed before freeze: {label}")
    plan = {"purpose": "Fresh host-disjoint C4 only. Leave the standard PG-19 and C4 gates intact.",
            "models": {label: str(path) for label, path in MODELS.items()}, "data": str(args.data),
            "development_admission": gate, "candidate_ppl_upper_pct": 2.0,
            "settings": {"context_length": 2048, "tokens_per_batch": 16384, "logits_chunk": 4096,
                         "precision": "bfloat16", "fused_cross_entropy": True}, "sha256": hashes}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "freeze.json").open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
        handle.write("\n")


def report(args):
    lock = json.loads((args.output / "freeze.json").read_text())
    for path, digest in lock["sha256"].items():
        if sha256(path) != digest:
            raise ValueError(f"Frozen source changed: {path}")
    teacher, truth = read_run(args.results / "teacher")
    if (teacher["data"][TASK]["sha256"] != lock["sha256"][str(args.data / (TASK + ".jsonl"))]
            or len(truth[TASK]) != 512
            or any(teacher["protocol"][key] != value for key, value in lock["settings"].items())
            or teacher["protocol"]["olmo_layer_rope"] != lock["sha256"]["src/drydistill/olmo_rope.py"]
            or teacher["protocol"]["scorer"] != lock["sha256"]["src/drydistill/eval_score.py"]
            or teacher["tokenizer_sha256"] != lock["sha256"][str(MODELS["teacher"] / "tokenizer.json")]
            or any(lock["sha256"][str(MODELS["teacher"] / name)] != digest
                   for name, digest in teacher["source_hashes"].items())):
        raise ValueError("Holdout scoring differs from the preregistered protocol")
    scores = {"teacher": truth[TASK]}
    for name in ("shift56", "shift54"):
        metadata, scores[name] = checked_result(args.results, name, TASK, teacher, truth[TASK])
        checked_student(metadata, MODELS[name])
    rows = []
    for name, baseline in (("shift56", "teacher"), ("shift54", "teacher"), ("shift54", "shift56")):
        ppl, change, lower, upper = relative(scores[name], scores[baseline])
        rows.append({"model": name, "reference": baseline, "documents": len(scores[name]),
                     "ppl": ppl, "pct_ppl_change": change, "lower": lower, "upper": upper,
                     "upper_at_most_2pct": upper <= lock["candidate_ppl_upper_pct"] if baseline == "teacher" else ""})
    save(args.output / "scores.csv", rows)
    save(args.output / "per_document.csv", [
        {"model": name, **row} for name, items in scores.items() for row in items
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report"))
    parser.add_argument("--data", type=Path, default=Path("data/query_c4_host_holdout"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/c4_host_holdout"))
    parser.add_argument("--results", type=Path, default=Path("results/query_c4_host_holdout"))
    args = parser.parse_args()
    {"freeze": freeze, "report": report}[args.action](args)
