"""Audit the layer-aware RoPE compression frontier using development records only."""

import argparse
import json
from pathlib import Path

from report_query_frontier import audit_checkpoint, relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump

POPULATIONS = {
    "wiki_pg19_validation": Path("data/pg19/wiki_pg19_validation.jsonl"),
    "wiki_c4_validation": Path("data/compression_cross_domain/wiki_c4_validation.jsonl"),
}
SUFFIXES = ("", "_fixed", "_5p5", "_append", "_append_extra", "_tail")
MATCHED_FFN = {
    "tail_local6": "append10816",
    "tail_transport6": "append10816",
    "tail_transport5356": "append10944",
    "tail_transport5098": "append10992",
}


def run(args):
    rows, layer_rows, ffn_rows, paired, scores = [], [], [], [], {}
    adapter = sha256("src/drydistill/olmo_rope.py")
    freeze_inputs = {}
    records = {}
    for task, inputs in POPULATIONS.items():
        standard, reference = read_run(args.results / task / "teacher")
        teacher = reference[task]
        if standard["protocol"]["olmo_layer_rope"] != adapter:
            raise ValueError("Invalid rotation policy for the development baseline")
        if standard["data"][task]["sha256"] != sha256(inputs):
            raise ValueError(f"Development input mismatch for {task}")
        freeze_inputs[task] = {"path": str(inputs), "sha256": sha256(inputs), "items": len(teacher)}
        for suffix in SUFFIXES:
            folder = args.results / (task + suffix)
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.name == "teacher" or not (path / "collected.json").is_file():
                    continue
                name = path.name
                meta, raw = read_run(path)
                current = raw[task]
                if any(meta[k] != standard[k] for k in ("protocol", "data", "tokenizer_sha256")):
                    raise ValueError(f"Unpaired protocol for {path}")
                if [r["id"] for r in current] != [r["id"] for r in teacher]:
                    raise ValueError(f"Unpaired documents for {path}")
                checkpoint = Path(meta["checkpoint"])
                manifest_path = checkpoint / "mapping.json"
                mapping = json.loads(manifest_path.read_text())
                if any(meta["source_hashes"][file] != sha256(checkpoint / file)
                       for file in ("config.json", "mapping.json")):
                    raise ValueError("Checkpoint mapping changed after scoring")
                width = audit_checkpoint(checkpoint, mapping)
                count = mapping["parameters"]
                if count != meta["parameters"]:
                    raise ValueError("Mismatch between physical and reloaded parameter totals")
                ppl, delta, lo, hi = relative(current, teacher)
                verdict = "pass" if hi <= 2 else "fail" if lo > 2 else "inconclusive"
                record = {
                    "task": task, "name": name, "parameters": count, "ffn_width": width,
                    "reduction_percent": 100 * (1 - count / standard["parameters"]),
                    "ppl": ppl, "delta_ppl_percent": delta, "ci_low_percent": lo, "ci_high_percent": hi,
                    "pass_2pct": verdict, "model_sha256": mapping["model_sha256"],
                }
                rows.append(record)
                scores[name, task] = current
                records[name] = {"path": str(checkpoint), "parameters": count,
                                 "mapping_sha256": sha256(manifest_path), "weights_sha256": mapping["model_sha256"]}
                if task == "wiki_pg19_validation":
                    layer_rows.extend({"name": name, **r} for r in mapping.get("layers", []) if "self_mass" in r)
                    ffn_rows.extend(
                        {"name": name, "layer": r["layer"], "width": r["width"], "risk": r["risk"]}
                        for r in mapping.get("layers", []) if "widths_tested" in r
                    )
        for name, comparison in (
            ("ffn6", "qk6"), ("cross6", "qk6"), ("covrms6", "qk6"),
            ("covrms6_r17", "qk6"), ("qk6_fixed", "qk6"),
            ("cross5p5", "qk5p5"), ("covrms5p5", "qk5p5"),
            ("append10944", "frozen5"), ("append10880", "frozen5"),
            ("append10816", "frozen5"), ("append10992", "frozen5"),
            ("append10976", "frozen5"), ("append_moment10816", "append10816"), *MATCHED_FFN.items(),
        ):
            if (name, task) not in scores or (comparison, task) not in scores:
                continue
            if name in MATCHED_FFN and records[name]["parameters"] != records[comparison]["parameters"]:
                raise ValueError(f"Unequal FFN comparison budget for {name}")
            _, delta, lo, hi = relative(scores[name, task], scores[comparison, task])
            paired.append({"task": task, "name": name, "reference": comparison,
                           "delta_ppl_percent": delta, "ci_low_percent": lo, "ci_high_percent": hi})
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "layered6_development.csv", rows)
    save(args.output / "layered6_paired.csv", paired)
    save(args.output / "layered6_weights.csv", layer_rows)
    if ffn_rows:
        save(args.output / "layered6_ffn_budget.csv", ffn_rows)
    oracle = args.results / "oracle" / "summary.csv"
    if oracle.is_file():
        (args.output / "layered6_oracle.csv").write_bytes(oracle.read_bytes())
    if args.freeze:
        new = sorted({row["name"] for row in rows if row["name"] != "frozen5"})
        qualified = [
            name for name in new
            if all(any(row["name"] == name and row["task"] == task and row["pass_2pct"] == "pass" for row in rows)
                   for task in POPULATIONS)
        ]
        chosen = min(qualified, key=lambda name: records[name]["parameters"], default=None)
        dump(args.output / "layered6_dev_freeze.json", {
            "scope": "PG-19 and first-shard C4 development only",
            "adapter_sha256": adapter, "inputs": freeze_inputs, "candidates": records,
            "qualification": "paired document bootstrap 95% upper bound at most +2% on each fixed corpus",
            "selected_candidate": chosen, "selected": records.get(chosen),
            "score_table_sha256": sha256(args.output / "layered6_development.csv"),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/query_layered_frontier"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact"))
    parser.add_argument("--freeze", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
