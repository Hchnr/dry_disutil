"""Audit and compare the exact-budget single-passage Q/K candidates."""

import argparse
import json
import math
from pathlib import Path

from query_body_fisher import METHODS, NET_ROWS, RANK
from report_query_frontier import relative, save
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump

TASK_DATA = {
    "wiki_pg19_validation": Path("data/pg19/wiki_pg19_validation.jsonl"),
    "wiki_c4_validation": Path("data/compression_cross_domain/wiki_c4_validation.jsonl"),
}
BUDGETS = {"cross5p5": 97996, "fisher55": 97996, "fisher57": 101559}
TEACHER = 7298011136


def physical(path, mapping, net_rows):
    cfg = json.loads((path / "config.json").read_text())
    h = cfg["hidden_size"]
    width = cfg["intermediate_size"]
    count = 0
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as file:
        for i in range(cfg["num_hidden_layers"]):
            for role, name in (("q", "compact_query"), ("k", "compact_key")):
                item = cfg[name][i]
                shape = file.get_slice(f"model.layers.{i}.self_attn.{role}_proj.weight").get_shape()
                if shape != [len(item["keep"]) + RANK, h] or item["rank"] != RANK or not item["diagonal"]:
                    raise ValueError(f"Bad Q/K projection or repair rank in {path}")
                count += h - shape[0]
            for name, shape in (("gate", [width, h]), ("up", [width, h]), ("down", [h, width])):
                if file.get_slice(f"model.layers.{i}.mlp.{name}_proj.weight").get_shape() != shape:
                    raise ValueError(f"Unexpected FFN narrowing in {path}")
        names = file.keys()
        parameters = sum(math.prod(file.get_slice(key).get_shape()) for key in names)
    if (parameters, count, width) != (TEACHER - net_rows * h, net_rows, 11008) or mapping["parameters"] != parameters:
        raise ValueError(f"Checkpoint differs from the fixed physical plan: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/query_body_fisher"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/body_fisher"))
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    score, contrasts, layers = [], [], []
    checkpoints = {}
    protocol = sha256("src/drydistill/olmo_rope.py")
    for task, data in TASK_DATA.items():
        where = args.input / task
        baseline, reference = read_run(where / "teacher")
        if baseline["protocol"]["olmo_layer_rope"] != protocol or baseline["data"][task]["sha256"] != sha256(data):
            raise ValueError("Expected unchanged scores on the fixed development data")
        docs = reference[task]
        per_candidate = {"teacher": docs}
        count_by_candidate = {"teacher": TEACHER}
        for name in ("cross6", *METHODS, *BUDGETS):
            if not (where / name / "collected.json").exists():
                continue
            current, records = read_run(where / name)
            if any(current[key] != baseline[key] for key in ("protocol", "data", "tokenizer_sha256")):
                raise ValueError(f"Scoring protocol differs for {task}/{name}")
            rows = records[task]
            if [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in docs]:
                raise ValueError(f"Unpaired scores for {task}/{name}")
            path = Path(current["checkpoint"])
            mapping = json.loads((path / "mapping.json").read_text())
            net_rows = BUDGETS.get(name, NET_ROWS)
            count = TEACHER - 4096 * net_rows
            if current["parameters"] != count:
                raise ValueError(f"Bad runtime parameter count for {task}/{name}")
            if any(current["source_hashes"][f] != sha256(path / f) for f in ("config.json", "mapping.json")):
                raise ValueError(f"Modified configuration in {task}/{name}")
            if name not in ("cross6", "cross5p5"):
                expected = int(mapping["variant"][-3:])
                if (mapping["calibration_tokens"], mapping["forward_passes"], mapping["backward_steps"],
                    mapping["optimizer_steps"]) != (expected, 1, 0, 0):
                    raise ValueError(f"Invalid calibration budget for {name}")
                if mapping["score_sha256"] != sha256(path.parent / "plane_scores.safetensors"):
                    raise ValueError(f"Changed calibration scores for {name}")
                calibration = mapping["calibration"]
                if sha256(calibration["dataset"]) != calibration["dataset_sha256"] or calibration["doc_id"] != "train-0000":
                    raise ValueError(f"Changed calibration data for {name}")
            physical(path, mapping, net_rows)
            checkpoints[name] = {"path": str(path), "weights_sha256": mapping["model_sha256"],
                                 "mapping_sha256": sha256(path / "mapping.json")}
            per_candidate[name] = rows
            count_by_candidate[name] = count
            ppl, change, low, high = relative(rows, docs)
            score.append({
                "task": task, "name": name, "parameters": count, "reduction_percent": (1 - count / TEACHER) * 100,
                "calibration_tokens": mapping["calibration_tokens"],
                "model_sha256": mapping["model_sha256"], "documents": len(rows), "student_ppl": ppl,
                "teacher_ppl": ppl / (1 + change / 100), "ppl_increase_percent": change,
                "ci_low_percent": low, "ci_high_percent": high, "mask_jaccard": mapping.get("mask_jaccard_against_cross6", 1),
            })
            if task == "wiki_pg19_validation":
                removed = mapping.get("rows_removed_per_layer")
                if removed is None:
                    removed = [row["q_removed"] + row["k_removed"] for row in mapping["layers"]]
                layers.extend({"name": name, "layer": i, "removed_rows": n} for i, n in enumerate(removed, 1))
        for name, rows in per_candidate.items():
            for reference in ("cross6", "activation512", "fisher512", "cross5p5"):
                if (name in ("teacher", reference) or reference not in per_candidate
                    or count_by_candidate[name] != count_by_candidate[reference]):
                    continue
                _, change, low, high = relative(rows, per_candidate[reference])
                contrasts.append({"task": task, "name": name, "reference": reference, "ppl_increase_percent": change,
                                  "ci_low_percent": low, "ci_high_percent": high})
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "development.csv", score)
    if contrasts:
        save(args.output / "paired.csv", contrasts)
    save(args.output / "layers.csv", layers)
    if args.freeze:
        tested = {"cross6", *METHODS, *BUDGETS}
        if set(checkpoints) != tested or len(score) != len(tested) * len(TASK_DATA):
            raise ValueError("Finish every specified development comparison before freezing")
        maxima = {name: max(r["ci_high_percent"] for r in score if r["name"] == name) for name in tested}
        passing = sorted({r["name"] for r in score if maxima[r["name"]] <= 2})
        best = min(passing, key=lambda name: (BUDGETS.get(name, NET_ROWS) * -1, maxima[name], name), default=None)
        dump(args.output / "development_freeze.json", {
            "claim_scope": "PG-19 and first-shard C4 development only",
            "criterion": "95% paired-bootstrap upper bound <= +2% versus teacher on each corpus",
            "corpora": {k: {"path": str(v), "sha256": sha256(v)} for k, v in TASK_DATA.items()},
            "olmo_layer_rope_sha256": protocol,
            "development_scores_sha256": sha256(args.output / "development.csv"),
            "candidate_max_upper_percent": dict(sorted(maxima.items())),
            "passing_candidates": passing, "selected_for_independent_confirmation": best,
            "checkpoints": checkpoints,
        })


if __name__ == "__main__":
    main()
