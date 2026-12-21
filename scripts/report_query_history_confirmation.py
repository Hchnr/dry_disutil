"""Freeze and check independent 2K and 8K evaluation of the joint 6% history-aware student."""

import argparse
import csv
import json
from pathlib import Path

from report_query_frontier import audit_checkpoint, relative, save
from report_query_output_kl_swaps import checked_result

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run

BASELINE_PROTOCOL = Path("reports/query_compact/layered_ffn_holdout_protocol.json")
ALIASES = ("teacher", "historycorrffn2048")
DEVELOPMENT = ("wiki_pg19_validation", "wiki_c4_validation")


def checkpoint_files(path):
    return [path / file for file in ("tokenizer.json", "config.json", "source.json", "mapping.json",
                                    "model.safetensors.index.json", "model.safetensors") if (path / file).is_file()]


def checked_student(metadata, path):
    if Path(metadata["checkpoint"]).resolve() != path.resolve():
        raise ValueError("Wrong combined-model checkpoint")
    for file in ("config.json", "mapping.json"):
        if metadata["source_hashes"][file] != sha256(path / file):
            raise ValueError(f"Changed checkpoint file {file}")
    manifest = json.loads((path / "mapping.json").read_text())
    if (manifest["parameters"] != 6_860_128_256 or manifest["parameters"] != metadata["parameters"]
            or manifest["teacher_forward_tokens_unique"] != 2048 or manifest["new_teacher_forwards"] != 0):
        raise ValueError("Unexpected combined model size or calibration")
    audit_checkpoint(path, manifest, expected_usage=None)


def freeze(args):
    args.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads(BASELINE_PROTOCOL.read_text())
    teacher = Path(plan["models"]["teacher"])
    candidate = args.checkpoint
    files = [BASELINE_PROTOCOL, Path(__file__), Path("scripts/compression_nll.py"), Path("scripts/long_book_nll.py"),
             Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py")]
    files += checkpoint_files(teacher) + checkpoint_files(candidate)
    for path in plan["cohorts"].values():
        folder = Path(path["data"])
        files += [folder / "manifest.json", folder / f"{path['task']}.jsonl"]
    scores = {}
    for task in DEVELOPMENT:
        folder = args.development / task
        teacher_record, truth = read_run(folder / "teacher")
        metadata, rows = checked_result(folder, ALIASES[1], task, teacher_record, truth[task])
        checked_student(metadata, candidate)
        summary = folder / "summary.csv"
        with summary.open(newline="", encoding="utf-8") as handle:
            official = next(row for row in csv.DictReader(handle) if row["name"] == ALIASES[1])
        if official["parameters"] != "6860128256" or float(official["ppl_ratio_ci_hi"]) > 1.02:
            raise ValueError(f"The prior development gate did not pass for {task}")
        if len(rows) != int(official["documents"]):
            raise ValueError(f"Different summary and raw score coverage at {summary}")
        scores[task] = official
        files.append(summary)
        for alias in ALIASES:
            files.extend((folder / alias / "collected.json", folder / alias / f"{task}.jsonl"))
    hashes = {str(path): sha256(path) for path in files}
    mapping = json.loads((candidate / "mapping.json").read_text())
    if hashes[str(candidate / "model.safetensors")] != mapping["model_sha256"]:
        raise ValueError("Frozen checkpoint file does not match the export digest")
    plan.update({"models": dict(zip(ALIASES, map(str, (teacher, candidate)), strict=True)),
                 "selection": "Single joint candidate with a frozen FFN allocation and long-history cross-plane terms",
                 "development": scores, "sha256": hashes})
    with (args.output / "freeze.json").open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
        handle.write("\n")


def verify(args):
    path = args.output / "freeze.json"
    plan = json.loads(path.read_text())
    for name, digest in plan["sha256"].items():
        if sha256(name) != digest:
            raise ValueError(f"Changed frozen file {name}")
    return plan


def report(args):
    plan = verify(args)
    rows, documents = [], []
    for label, spec in plan["cohorts"].items():
        task = spec["task"]
        output = args.results / label
        teacher, original = read_run(output / "teacher")
        metadata, observed = checked_result(output, ALIASES[1], task, teacher, original[task])
        checked_student(metadata, Path(plan["models"][ALIASES[1]]))
        protocol = teacher["protocol"]
        expected = {"context_length": spec["context"], "tokens_per_batch": spec["tokens_per_batch"],
                    "logits_chunk": spec["logits_chunk"], "precision": plan["precision"],
                    "olmo_layer_rope": plan["sha256"]["src/drydistill/olmo_rope.py"]}
        scorer = "src/drydistill/eval_score.py" if spec["context"] == 2048 else spec["script"]
        expected["scorer"] = plan["sha256"][scorer]
        if spec["context"] == 2048:
            expected["fused_cross_entropy"] = spec["fused_cross_entropy"]
        else:
            expected["native_sliding_window"] = True
        dataset = Path(spec["data"]) / f"{task}.jsonl"
        if any(protocol.get(key) != value for key, value in expected.items()) or len(observed) != spec["documents"] or \
                teacher["data"][task]["sha256"] != plan["sha256"][str(dataset)]:
            raise ValueError(f"Evaluation deviated from the holdout freeze: {label}")
        for alias, shard in zip(ALIASES, (original[task], observed), strict=True):
            documents.extend({"cohort": label, "model": alias, **row} for row in shard)
        ppl, change, lo, hi = relative(observed, original[task])
        rows.append({"cohort": label, "documents": len(observed), "tokens": sum(x["tokens"] for x in observed),
                     "student_ppl": ppl, "pct_ppl_change": change, "lower": lo, "upper": hi, "pass_at_2pct": hi <= 2})
    save(args.output / "scores.csv", rows)
    save(args.output / "per_document.csv", documents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify", "report"))
    parser.add_argument("--development", type=Path, default=Path("results/query_history_cross_ffn"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/tmp/dry_disutil_20261218/query_history_cross_ffn/historycorrffn2048"))
    parser.add_argument("--results", type=Path, default=Path("results/query_history_confirmation"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/history_cross_confirmation"))
    args = parser.parse_args()
    {"freeze": freeze, "verify": verify, "report": report}[args.action](args)
