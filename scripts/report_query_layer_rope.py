"""Summarize frozen OLMo Q/K checkpoints rescored with layer-specific RoPE."""

import argparse
import json
from pathlib import Path

from report_query_frontier import relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run

PARAMETERS = {
    "qk_plane5": 6932262912,
    "qk_gain_r16": 7101612032,
    "qk_ffn_wide": 7007404032,
}


def run(args):
    frozen = json.loads((args.output / "frontier_confirmation_freeze.json").read_text())
    adapter = sha256("src/drydistill/olmo_rope.py")
    results, per_document = [], []
    for task, data in frozen["confirmation_data"].items():
        folder = args.results / task
        ref, records = read_run(folder / "teacher")
        teacher = records[task]
        if ref["data"][task]["sha256"] != data["sha256"] or len(teacher) != data["items"]:
            raise ValueError(f"Data differs from the original freeze for {task}")
        if ref["parameters"] != frozen["teacher_parameters"]:
            raise ValueError(f"Teacher parameter total differs for {task}")
        if ref["source_hashes"]["source.json"] != frozen["source_sha256"]:
            raise ValueError(f"Teacher revision differs for {task}")
        protocol = ref["protocol"]
        if protocol["olmo_layer_rope"] != adapter or protocol["context_length"] != 2048:
            raise ValueError(f"Expected the pinned layer-RoPE replay and original context length for {task}")
        original_ids = [row["id"] for row in teacher]
        teacher_ppl = relative(teacher, teacher)[0]
        for method in args.models:
            meta, output = read_run(folder / method)
            current = output[task]
            for key in ("protocol", "tokenizer_sha256", "data"):
                if meta[key] != ref[key]:
                    raise ValueError(f"Unpaired replay protocol for {task}/{method}")
            if [row["id"] for row in current] != original_ids:
                raise ValueError(f"Document IDs differ for {task}/{method}")
            if meta["parameters"] != PARAMETERS[method]:
                raise ValueError(f"Student parameter total differs for {task}/{method}")
            if method == "qk_plane5" and (
                meta["source_hashes"]["mapping.json"] != frozen["mapping_sha256"]
                or meta["source_hashes"]["config.json"] != frozen["config_sha256"]
            ):
                raise ValueError(f"Student does not match the frozen checkpoint for {task}/{method}")
            ppl, delta, low, high = relative(current, teacher)
            status = "pass" if high <= 2 else "fail" if low > 2 else "inconclusive"
            results.append({
                "dataset": task, "name": method, "parameters": meta["parameters"],
                "reduction_percent": 100 * (1 - meta["parameters"] / ref["parameters"]),
                "documents": len(current), "tokens": sum(row["tokens"] for row in current),
                "teacher_ppl": teacher_ppl, "student_ppl": ppl, "ppl_change_percent": delta,
                "ci_low_percent": low, "ci_high_percent": high, "gate_2_percent": status,
                "adapter_sha256": adapter, "inputs_sha256": data["sha256"],
            })
            per_document.extend({
                "dataset": task, "name": method, "id": student["id"], "tokens": student["tokens"],
                "teacher_nll": baseline["nll"], "student_nll": student["nll"],
            } for student, baseline in zip(current, teacher, strict=True))
    save(args.output / "frontier_layer_rope.csv", results)
    save(args.output / "frontier_layer_rope_per_document.csv", per_document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/query_compact_layer_rope"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact"))
    parser.add_argument("--models", choices=tuple(PARAMETERS), nargs="+", default=list(PARAMETERS))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
