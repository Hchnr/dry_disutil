"""Audit the frozen variable-width FFN candidate against the teacher and Q/K predecessor."""

import argparse
import json
from pathlib import Path

from report_query_frontier import audit_checkpoint, relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run


def read_frozen(frozen, path):
    if frozen[path] != sha256(path):
        raise ValueError(f"Changed frozen input {path}")
    return frozen[path]


def checked_scores(plan, label, spec, results, frozen, expected_usage=None):
    task = spec["task"]
    data = Path(spec["data"]) / f"{task}.jsonl"
    source = read_frozen(frozen, str(data))
    adapter = read_frozen(frozen, "src/drydistill/olmo_rope.py")
    scorer = "src/drydistill/eval_score.py" if spec["context"] == 2048 else spec["script"]
    expected_protocol = {
        "task": task, "context_length": spec["context"], "tokens_per_batch": spec["tokens_per_batch"],
        "logits_chunk": spec["logits_chunk"], "precision": plan["precision"], "olmo_layer_rope": adapter,
        "scorer": read_frozen(frozen, scorer),
    }
    if spec["context"] == 2048:
        expected_protocol["fused_cross_entropy"] = spec["fused_cross_entropy"]
    else:
        expected_protocol["native_sliding_window"] = True
    scores, counts = {}, {}
    reference = None
    for alias, model in plan["models"].items():
        run, records = read_run(results / label / alias)
        rows = records[task]
        if run["checkpoint"] != model or run["tokenizer_sha256"] != read_frozen(frozen, f"{model}/tokenizer.json"):
            raise ValueError(f"Unexpected model or tokenizer in {label}/{alias}")
        if any(run["protocol"].get(key) != value for key, value in expected_protocol.items()):
            raise ValueError(f"Recorded protocol differs from frozen protocol in {label}/{alias}")
        if run["data"][task]["sha256"] != source or len(rows) != spec["documents"]:
            raise ValueError(f"Recorded data differ from frozen data in {label}/{alias}")
        if reference is None:
            reference = run
        if any(run[key] != reference[key] for key in ("protocol", "data", "tokenizer_sha256")):
            raise ValueError(f"Unpaired scoring in {label}/{alias}")
        for filename, digest in run["source_hashes"].items():
            if digest != read_frozen(frozen, f"{model}/{filename}"):
                raise ValueError(f"Changed checkpoint in {label}/{alias}")
        if alias != "teacher":
            checkpoint = Path(model)
            manifest = json.loads((checkpoint / "mapping.json").read_text())
            if manifest["model_sha256"] != frozen[f"{model}/model.safetensors"]:
                raise ValueError(f"Changed weight digest in {label}/{alias}")
            usage = (expected_usage or {}).get(alias, (0, 0, 0))
            audit_checkpoint(checkpoint, manifest, expected_usage=usage)
            if manifest["parameters"] != run["parameters"]:
                raise ValueError(f"Changed parameter count in {label}/{alias}")
        scores[alias], counts[alias] = rows, run["parameters"]
        if [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in scores["teacher"]]:
            raise ValueError(f"Unpaired document IDs or token counts in {label}/{alias}")
    return scores, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/query_layered_ffn_holdout"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact"))
    args = parser.parse_args()
    freeze = args.output / "layered_ffn_holdout_freeze.sha256"
    frozen = {k: v for v, k in (line.split(maxsplit=1) for line in freeze.read_text().splitlines())}
    path = args.output / "layered_ffn_holdout_protocol.json"
    read_frozen(frozen, str(path))
    plan = json.loads(path.read_text())
    out, documents = [], []
    for label, spec in plan["cohorts"].items():
        scores, counts = checked_scores(plan, label, spec, args.results, frozen)
        for alias, baseline in (("frozen5", "teacher"), ("tail_transport5098", "teacher"),
                                ("tail_transport5098", "frozen5")):
            current, truth = scores[alias], scores[baseline]
            ppl, change, lower, upper = relative(current, truth)
            out.append({
                "cohort": label, "name": alias, "reference": baseline, "parameters": counts[alias],
                "reduction_percent": 100 * (1 - counts[alias] / counts["teacher"]),
                "documents": len(current), "tokens": sum(r["tokens"] for r in current),
                "ppl": ppl, "reference_ppl": ppl / (1 + change / 100),
                "ppl_increase_percent": change, "ci_low_percent": lower, "ci_high_percent": upper,
                "verdict_at_2pct": "pass" if upper <= 2 else "fail" if lower > 2 else "inconclusive",
            })
        documents.extend(
            {"cohort": label, "name": alias, **row}
            for alias, rows in scores.items() for row in rows
        )
    save(args.output / "layered_ffn_holdout.csv", out)
    save(args.output / "layered_ffn_holdout_per_document.csv", documents)


if __name__ == "__main__":
    main()
