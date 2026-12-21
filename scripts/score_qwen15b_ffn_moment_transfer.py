"""Audit same-width Qwen2.5-1.5B FFN transfers and confirm eligible candidates."""

import argparse
import json
import math
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import collect, summarize
from report_query_frontier import relative, save
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import task_inputs
from drydistill.single_probe import dump


def checkpoint(plan, mode):
    return Path(plan["checkpoint_root"]) / f"qwen-1.5b_{plan['width']}_{mode}"


def audit(plan, report):
    teacher = Path(plan["teacher"])
    expected = json.loads((teacher / "config.json").read_text())
    if not expected["tie_word_embeddings"] or expected["intermediate_size"] != plan["original_width"]:
        raise ValueError("The physical source must be tied-embedding Qwen2.5-1.5B")
    expected["intermediate_size"] = plan["width"]
    checks = {}
    with safe_open(teacher / "model.safetensors", framework="pt", device="cpu") as source:
        for mode in plan["modes"]:
            student = checkpoint(plan, mode)
            mapping = json.loads((student / "mapping.json").read_text())
            if (mapping["parameters"] != plan["parameters"] or mapping["config"]["method"] != mode
                or any(mapping[k] for k in ("calibration_tokens", "forward_passes", "backward_steps"))
                or json.loads((student / "config.json").read_text()) != expected
                or sha256(student / "tokenizer.json") != sha256(teacher / "tokenizer.json")):
                raise ValueError(f"Unexpected transfer checkpoint: {student}")
            weights = student / "model.safetensors"
            with weights.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != mapping["model_sha256"]:
                    raise ValueError("Changed student weights")
            with safe_open(weights, framework="pt", device="cpu") as target:
                count = sum(math.prod(target.get_slice(key).get_shape()) for key in target.keys())
                if target.keys() != source.keys() or count != plan["parameters"] or "lm_head.weight" in target.keys():
                    raise ValueError("Changed physical parameters, keys, or embedding tie")
                ffn, other = 0, 0
                for key in source.keys():
                    before, after = source.get_tensor(key), target.get_tensor(key)
                    if ".mlp." not in key:
                        if not before.equal(after):
                            raise ValueError(f"Changed non-FFN weights: {key}")
                        other += 1
                        continue
                    layer = key.split(".")[2]
                    keep = mapping["layers_zero_based"][layer]["keep"]
                    axis = 1 if ".down_proj." in key else 0
                    if len(set(keep)) != plan["width"] or not before.index_select(axis, torch.tensor(keep)).equal(after):
                        raise ValueError(f"Incorrect raw FFN slice: {key}")
                    ffn += 1
            checks[mode] = {"weight_sha256": mapping["model_sha256"], "parameters": count,
                            "original_ffn_slices": ffn, "identical_non_ffn_tensors": other}
    dump(report / "physical_audit.json", checks)


def summarize_groups(groups, root, modes, report, stage, plan):
    results, pairs, documents = [], [], []
    for group, task in groups.items():
        statuses = {name: read_run(root / group / name) for name in ("teacher", *modes)}
        teacher_meta, truth = statuses["teacher"]
        if teacher_meta["parameters"] != plan["teacher_parameters"]:
            raise ValueError("Unexpected original native model parameter count")
        rows = {name: result[task] for name, (_, result) in statuses.items()}
        reference = [(r["id"], r["tokens"]) for r in truth[task]]
        for name, (meta, _) in statuses.items():
            if (any(meta[key] != teacher_meta[key] for key in ("data", "protocol", "tokenizer_sha256", "limit"))
                or [(r["id"], r["tokens"]) for r in rows[name]] != reference):
                raise ValueError(f"Unmatched documents or settings for {group}/{name}")
            if name != "teacher" and meta["parameters"] != plan["parameters"]:
                raise ValueError("Unequal native parameter budget")
            ppl, delta, low, high = relative(rows[name], truth[task])
            results.append({"task": task, "model": name, "documents": len(reference),
                            "tokens": sum(n for _, n in reference), "parameters": meta["parameters"],
                            "ppl": ppl, "change_percent": delta, "lower": low, "upper": high})
        for name, base in (("depth", "norm"), ("diagonal", "norm"), ("depth", "diagonal")):
            if name in modes and base in modes:
                _, delta, low, high = relative(rows[name], rows[base])
                pairs.append({"task": task, "model": name, "reference": base, "change_percent": delta,
                              "lower": low, "upper": high})
        for i, (identifier, tokens) in enumerate(reference):
            documents.append({"task": task, "id": identifier, "tokens": tokens,
                              **{f"{name}_nll": value[i]["nll"] for name, value in rows.items()}})
    upper = {name: {r["task"]: r["upper"] for r in results if r["model"] == name} for name in modes}
    limit = 100 * (plan["paired_ratio_upper"] - 1)
    qualified = [
        name for name, thresholds in upper.items()
        if len(thresholds) == len(groups) and all(math.isfinite(v) and v <= limit for v in thresholds.values())
    ]
    save(report / ("development.csv" if stage == "development" else "summary.csv"), results)
    if pairs:
        save(report / "paired.csv", pairs)
    save(report / "per_document.csv", documents)
    return {"upper_percent": upper, "gate_percent": limit, "qualified": qualified}


def development(path, plan):
    report = path.parent
    root = Path(plan["results"])
    audit(plan, report)
    groups = {task: task for task in plan["development"]}
    decision = summarize_groups(groups, root, plan["modes"], report, "development", plan)
    decision["plan_sha256"] = sha256(path)
    decision["mapping_sha256"] = {mode: sha256(checkpoint(plan, mode) / "mapping.json") for mode in plan["modes"]}
    decision["development_receipts"] = {f"{task}/{name}": sha256(root / task / name / "collected.json")
                                        for task in groups for name in ("teacher", *plan["modes"])}
    dump(report / "development_decision.json", decision)
    return decision


@torch.inference_mode()
def holdout(path, plan, device):
    report = path.parent
    original = json.loads((report / "development_decision.json").read_text())
    if sha256(path) != original["plan_sha256"]:
        raise ValueError("Changed the frozen candidate plan")
    modes = original["qualified"]
    if not modes:
        print("No configuration qualified for frozen holdout evaluation.")
        return
    for mode in modes:
        if sha256(checkpoint(plan, mode) / "mapping.json") != original["mapping_sha256"][mode]:
            raise ValueError("Changed candidate manifest after development")
    candidate_audit = audit(plan, report)
    for item, expected in original["development_receipts"].items():
        if sha256(Path(plan["results"]) / item / "collected.json") != expected:
            raise ValueError("Changed candidate development receipts")
    source = Path(plan["independent_cohorts_source"])
    if sha256(source) != plan["independent_cohorts_source_sha256"]:
        raise ValueError("Changed historical holdout cohorts")
    previous = json.loads(source.read_text())
    if any(previous[key] != plan[key] for key in ("paired_ratio_upper", "bootstrap")):
        raise ValueError("Changed independent decision rules")
    groups = previous["cohorts"]
    start = {"plan_sha256": sha256(path), "dev_decision": sha256(report / "development_decision.json"),
             "script_files": {str(Path(__file__)): sha256(__file__), **plan["files"]}, "cohorts": groups,
             "admitted": {mode: candidate_audit[mode] for mode in modes},
             "paired_ratio_upper": plan["paired_ratio_upper"], "bootstrap": plan["bootstrap"]}
    freeze = report / "holdout/freeze.json"
    if freeze.exists() and json.loads(freeze.read_text()) != start:
        raise ValueError("Changed already-frozen independent runs")
    dump(freeze, start)
    root = Path(plan["results"] + "_holdout")
    source = Path(plan["teacher"])
    tokenizer_path = source / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    models = [("teacher", source), *((mode, checkpoint(plan, mode)) for mode in modes)]
    for cohort, spec in groups.items():
        data, task = Path(spec["data"]), spec["task"]
        if (sha256(data / "manifest.json") != spec["manifest_sha256"]
            or sha256(data / f"{task}.jsonl") != spec["corpus_sha256"]):
            raise ValueError("Changed independent corpus")
        dataset = json.loads((data / "manifest.json").read_text())[task]
        window = plan["window"]
        prepared = task_inputs(data, task, tokenizer, {"context_length": window["context"]},
                               {"tokens_per_batch": window["tokens_per_batch"]}, None)
        args = SimpleNamespace(**window, device=device, olmo_layer_rope=False, output=root / cohort)
        for name, candidate in models:
            collect(args, task, dataset, sha256(tokenizer_path), prepared, name, candidate)
        summarize(args, task, models)
    summary = summarize_groups({label: spec["task"] for label, spec in groups.items()}, root,
                               modes, freeze.parent, "holdout", plan)
    dump(freeze.parent / "decision.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("step", choices=("development", "holdout"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.step == "development":
        development(args.plan, plan)
    else:
        holdout(args.plan, plan, args.device)
