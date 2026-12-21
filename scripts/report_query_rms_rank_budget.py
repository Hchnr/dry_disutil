"""Audit the rank-only checkpoint and report its two predeclared development comparisons."""

import argparse
import json
import math
from pathlib import Path

import torch
from report_query_body_fisher import TASK_DATA
from report_query_frontier import relative, save
from report_query_output_kl_swaps import checked_result
from safetensors.torch import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.query_compact import PROJECTION_CONFIGS
from drydistill.single_probe import dump


def verify_rank_only(anchor, student, ranks):
    configs = [json.loads((model / "config.json").read_text()) for model in (anchor, student)]
    old_config, new_config = configs
    changed, budget = {}, 0
    for role, name in PROJECTION_CONFIGS.items():
        old, new = old_config.pop(name), new_config.pop(name)
        for layer, (prior, current) in enumerate(zip(old, new, strict=True)):
            rank = current["rank"]
            budget += rank
            if rank not in ranks or {**current, "rank": 9} != prior:
                raise ValueError("The rank intervention moved a retained coordinate")
            if rank != 9:
                key = f"model.layers.{layer}.self_attn.{role}_proj.weight"
                changed[key] = len(current["keep"])
    if old_config != new_config or budget != 2 * old_config["num_hidden_layers"] * 9:
        raise ValueError("Expected exactly the original repair row budget and other config")
    with safe_open(anchor / "model.safetensors", framework="pt") as old, safe_open(
        student / "model.safetensors", framework="pt"
    ) as new:
        names = old.keys()
        if names != new.keys():
            raise ValueError("Checkpoint tensor names changed")
        for key in names:
            left, right = (model.get_slice(key) for model in (old, new))
            if key in changed:
                left, right = left[:changed[key]], right[:changed[key]]
            else:
                left, right = old.get_tensor(key), new.get_tensor(key)
            if not torch.equal(left.view(torch.uint8), right.view(torch.uint8)):
                raise ValueError(f"A fixed weight was modified: {key}")
        counts = [sum(math.prod(model.get_slice(key).get_shape()) for key in names) for model in (old, new)]
        if counts[0] != counts[1]:
            raise ValueError("The saved checkpoint changed the parameter count")
        return {"parameters": counts[1], "rms_rows": budget, "changed_projections": len(changed),
                "unchanged_whole_tensors": len(names) - len(changed)}


def checked_checkpoint(metadata, path, parameters):
    if (Path(metadata["checkpoint"]).resolve() != path.resolve() or metadata["parameters"] != parameters
            or any(metadata["source_hashes"][name] != sha256(path / name)
                   for name in ("config.json", "mapping.json"))):
        raise ValueError(f"A run did not use the expected checkpoint: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("reports/query_compact/rms_rank_budget"))
    args = parser.parse_args()
    plan = args.report / "plan.json"
    frozen = json.loads((args.report / "freeze.json").read_text())
    for path, file_hash in frozen["files_sha256"].items():
        if sha256(path) != file_hash:
            raise ValueError(f"A scoring input differs from the pre-evaluation hash: {path}")
    mapping = json.loads((args.student / "mapping.json").read_text())
    specification = json.loads(plan.read_text())
    fingerprints = {str(args.anchor): specification["anchor_model_sha256"], str(args.student): mapping["model_sha256"]}
    if (mapping["plan_sha256"] != sha256(plan) or frozen["models_sha256"] != fingerprints
            or any(sha256(Path(path) / "model.safetensors") != value for path, value in fingerprints.items())):
        raise ValueError("A frozen checkpoint or plan changed before scoring was collected")
    audit = verify_rank_only(args.anchor, args.student, specification["rank_choices"])
    if mapping["parameters"] != audit["parameters"]:
        raise ValueError("Rank substitution changed the physical receipt")
    rows = []
    doc_rows = []
    student_uppers, versus_anchor = [], []
    for task, data in TASK_DATA.items():
        run = args.results / task
        ref, teacher_records = read_run(run / "teacher")
        teacher = teacher_records[task]
        if ref["data"][task]["sha256"] != sha256(data):
            raise ValueError(f"The evaluation documents changed for {task}")
        anchor_meta, anchor = checked_result(run, "historycorrffn2048", task, ref, teacher)
        student_meta, student = checked_result(run, "rms_rank", task, ref, teacher)
        checked_checkpoint(anchor_meta, args.anchor, audit["parameters"])
        checked_checkpoint(student_meta, args.student, audit["parameters"])
        for label, current, baseline in (("anchor_vs_teacher", anchor, teacher),
                                         ("rank_vs_teacher", student, teacher),
                                         ("rank_vs_anchor", student, anchor)):
            ppl, delta, lo, hi = relative(current, baseline)
            rows.append({"task": task, "comparison": label, "ppl": ppl,
                         "relative_percent": delta, "low": lo, "high": hi})
            if label == "rank_vs_teacher":
                student_uppers.append(hi)
            if label == "rank_vs_anchor":
                versus_anchor.append((delta, hi))
        doc_rows.extend({"task": task, "document": a["id"], "tokens": a["tokens"], "teacher_nll": a["nll"],
                         "anchor_nll": b["nll"], "student_nll": c["nll"]}
                        for a, b, c in zip(teacher, anchor, student, strict=True))
    advance = (all(upper < 2 for upper in student_uppers) and all(delta <= 0.05 for delta, _ in versus_anchor)
               and any(upper < 0 for _, upper in versus_anchor))
    save(args.report / "development.csv", rows)
    save(args.report / "per_document.csv", doc_rows)
    dump(args.report / "decision.json", {**audit, "candidate_model_sha256": mapping["model_sha256"],
         "uniform_fisher_cost": mapping["uniform_fisher_cost"], "adaptive_fisher_cost": mapping["adaptive_fisher_cost"],
         "rms_ranks_by_layer": mapping["rms_ranks_by_layer"], "advance_to_holdouts": advance})
    print(json.dumps({"advance_to_holdouts": advance, "results": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
