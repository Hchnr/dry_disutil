"""Audit and score two frozen few-text Qwen2.5 FFN controls."""

import argparse
import json
import math
import shutil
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


def student(plan, mode):
    return Path(plan["checkpoint_root"]) / f"qwen-1.5b_8576_{mode}512"


def original_student(plan, mode):
    return Path(plan["checkpoint_root"]) / f"qwen-1.5b_8576_{mode}"


def digest(file):
    with file.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def audit(path, plan):
    report = path.parent
    teacher = Path(plan["teacher"])
    record = json.loads((report / "calibration_audit.json").read_text())
    split = plan["calibration"]
    if (record["plan_sha256"] != sha256(path) or record["unique_source_positions"] != split["independent_positions"]
        or record["body_calls"] != [{"shape": split["batch_shape"], "ordered_tokens_sha256": split["ordered_tokens_sha256"],
                                    "use_cache": False}]
        or record["output_head_calls"] != 0 or not record["reproduced_all_old_complete_moment_masks"]):
        raise ValueError("Unexpected sample provenance or teacher forwards")
    expected = json.loads((teacher / "config.json").read_text())
    expected["intermediate_size"] = plan["width"]
    reports = {}
    with safe_open(teacher / "model.safetensors", framework="pt", device="cpu") as original:
        for mode in plan["modes"]:
            folder = student(plan, mode)
            mapping = json.loads((folder / "mapping.json").read_text())
            if (mapping["parameters"] != plan["parameters"] or mapping["calibration_tokens"] != split["independent_positions"]
                or mapping["forward_passes"] != 1 or mapping["backward_steps"] != 0
                or mapping["calibration_raw_sha256"] != split["ordered_tokens_sha256"]
                or json.loads((folder / "config.json").read_text()) != expected):
                raise ValueError("Unexpected calibrated checkpoint metadata")
            weights = folder / "model.safetensors"
            if digest(weights) != mapping["model_sha256"]:
                raise ValueError("Changed calibrated parameter file")
            ffn, other = 0, 0
            with safe_open(weights, framework="pt", device="cpu") as actual:
                if original.keys() != actual.keys() or sum(math.prod(actual.get_slice(k).get_shape())
                                                            for k in actual.keys()) != plan["parameters"]:
                    raise ValueError("Changed real parameter shapes or embedding tie")
                for key in original.keys():
                    a, b = original.get_tensor(key), actual.get_tensor(key)
                    if ".mlp." not in key:
                        if not a.equal(b):
                            raise ValueError(f"Changed non-FFN weights: {key}")
                        other += 1
                        continue
                    layer = key.split(".")[2]
                    keep = mapping["layers_zero_based"][layer]["keep"]
                    axis = 1 if ".down_proj." in key else 0
                    if len(set(keep)) != plan["width"] or not a.index_select(axis, torch.tensor(keep)).equal(b):
                        raise ValueError(f"Invalid FFN retained slice: {key}")
                    ffn += 1
            reports[mode] = {"parameters": mapping["parameters"], "ffn_original_slices": ffn,
                             "identical_non_ffn_tensors": other, "weight_sha256": mapping["model_sha256"],
                             "mapping_sha256": sha256(folder / "mapping.json")}
    dump(report / "physical_audit.json", reports)
    return reports


def archived(plan, task, names, root, original):
    folder = Path(original["results"]) / task
    decision = json.loads((Path(plan["reference_plan"]).parent / "development_decision.json").read_text())
    hashes = {}
    for name in names:
        prior = folder / name
        target = root / task / name
        target.mkdir(parents=True, exist_ok=True)
        if sha256(prior / "collected.json") != decision["development_receipts"][f"{task}/{name}"]:
            raise ValueError("Changed frozen zero-text score receipt")
        read_run(prior)
        for filename in ("collected.json", f"{task}.jsonl"):
            path = target / filename
            digest_value = sha256(prior / filename)
            if path.exists() and sha256(path) != digest_value:
                raise ValueError("Do not overwrite frozen score records")
            if not path.exists():
                shutil.copyfile(prior / filename, path)
            hashes[str(path)] = digest_value
    return hashes


def summarize_stage(root, report, groups, models, plan):
    rows, paired, individual = [], [], []
    for group, task in groups:
        observed = {}
        native = None
        for name, _ in models:
            meta, values = read_run(root / group / name)
            if native is None:
                native = meta
            if any(meta[key] != native[key] for key in ("data", "protocol", "tokenizer_sha256", "limit")):
                raise ValueError(f"Unmatched native cohort for {group}/{name}")
            expected = plan["teacher_parameters"] if name == "teacher" else plan["parameters"]
            if meta["parameters"] != expected:
                raise ValueError("Unequal physical model budgets")
            blocks = values[task]
            observed[name] = blocks
            ppl, delta, lo, hi = relative(blocks, observed["teacher"])
            rows.append({"task": task, "model": name, "documents": len(blocks), "tokens": sum(r["tokens"] for r in blocks),
                         "parameters": meta["parameters"], "ppl": ppl, "change_percent": delta, "lower": lo, "upper": hi})
        keys = [(r["id"], r["tokens"]) for r in observed["teacher"]]
        if any([(r["id"], r["tokens"]) for r in blocks] != keys for blocks in observed.values()):
            raise ValueError("Unmatched evaluation documents")
        for current, before in (("activation", "depth"), ("guarded", "depth"), ("guarded", "activation")):
            if current in observed and before in observed:
                _, delta, lo, hi = relative(observed[current], observed[before])
                paired.append({"task": task, "model": current, "reference": before,
                               "change_percent": delta, "lower": lo, "upper": hi})
        for i, (identifier, tokens) in enumerate(keys):
            individual.append({"task": task, "id": identifier, "tokens": tokens,
                               **{f"{name}_nll": blocks[i]["nll"] for name, blocks in observed.items()}})
    save(report / "summary.csv", rows)
    if paired:
        save(report / "paired.csv", paired)
    save(report / "per_document.csv", individual)
    return rows


@torch.inference_mode()
def score(path, device, held_out):
    plan = json.loads(path.read_text())
    report = path.parent
    source = Path(plan["teacher"])
    reference = Path(plan["reference_plan"])
    if sha256(reference) != plan["reference_plan_sha256"]:
        raise ValueError("Changed locked zero-text reference")
    original = json.loads(reference.read_text())
    root = Path(plan["results"] + ("_holdout" if held_out else ""))
    results = report / ("holdout" if held_out else "development")
    start = results / "freeze.json"
    if held_out:
        prior = json.loads((report / "development/decision.json").read_text())
        if prior["plan_sha256"] != sha256(path):
            raise ValueError("Changed development plan after admission")
        if not prior["qualified"]:
            print("No eligible few-text configurations for independent evaluation.")
            return
        modes = prior["qualified"]
        previous = Path(plan["independent_cohorts_source"])
        if sha256(previous) != plan["independent_cohorts_source_sha256"]:
            raise ValueError("Changed fixed independent cohorts")
        independent = json.loads(previous.read_text())
        if any(independent[k] != plan[k] for k in ("bootstrap", "paired_ratio_upper")):
            raise ValueError("Changed independent decision rule")
        for record, hash_value in prior["records"].items():
            if sha256(record) != hash_value:
                raise ValueError("Changed admitted development scores")
        contexts = [(label, x["task"], Path(x["data"]), x["corpus_sha256"], x["manifest_sha256"])
                    for label, x in independent["cohorts"].items()]
        models = [("teacher", source), *((name, student(plan, name)) for name in modes)]
        receipt = {"development_decision": sha256(report / "development/decision.json")}
    else:
        modes = plan["modes"]
        contexts = [(key, key, Path(value["data"]), value["sha256"], None) for key, value in plan["development"].items()]
        models = [("teacher", source), *((name, original_student(original, name)) for name in plan["zero_modes"]),
                  *((name, student(plan, name)) for name in modes)]
        receipt = {}
        for _, task, *_ in contexts:
            receipt.update(archived(plan, task, ("teacher", *plan["zero_modes"]), root, original))
    checked = audit(path, plan)
    if held_out and checked != prior["model_audits"]:
        raise ValueError("Changed admitted 512-token models")
    for _, task, data, expected, schema in contexts:
        text, manifest = data / f"{task}.jsonl", data / "manifest.json"
        if sha256(text) != expected or schema is not None and sha256(manifest) != schema:
            raise ValueError(f"Changed frozen scoring corpus: {task}")
        receipt.update({str(text): expected, str(manifest): sha256(manifest)})
    tokenizer_path = source / "tokenizer.json"
    files = (path, Path(__file__), Path("scripts/compression_nll.py"), Path("src/drydistill/eval_score.py"),
             Path("src/drydistill/eval_run.py"), Path("src/drydistill/eval_report.py"), tokenizer_path)
    receipt.update({str(file): sha256(file) for file in files})
    freeze = {"inputs": receipt, "models": checked, "eligible": modes, "upper": plan["paired_ratio_upper"]}
    if start.exists() and json.loads(start.read_text()) != freeze:
        raise ValueError("Changed frozen evaluation inputs")
    dump(start, freeze)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    options = plan["window"]
    for label, task, data, *_ in contexts:
        corpus = json.loads((data / "manifest.json").read_text())[task]
        inputs = task_inputs(data, task, tokenizer, {"context_length": options["context"]},
                             {"tokens_per_batch": options["tokens_per_batch"]}, None)
        args = SimpleNamespace(**options, device=device, olmo_layer_rope=False, output=root / label)
        for name, model in models:
            collect(args, task, corpus, sha256(tokenizer_path), inputs, name, model)
        summarize(args, task, models)
    rows = summarize_stage(root, results, [(label, task) for label, task, *_ in contexts], models, plan)
    threshold = 100 * (plan["paired_ratio_upper"] - 1)
    bounds = {name: {r["task"]: r["upper"] for r in rows if r["model"] == name} for name in modes}
    qualified = [name for name, per_task in bounds.items() if len(per_task) == len(contexts)
                 and all(math.isfinite(high) and high <= threshold for high in per_task.values())]
    dump(results / "decision.json", {"qualified": qualified, "upper_percent": bounds, "gate_percent": threshold,
         "plan_sha256": sha256(path), "model_audits": checked,
         "records": {str(root / label / name / "collected.json"): sha256(root / label / name / "collected.json")
                     for label, *_ in contexts for name, _ in models}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("stage", choices=("development", "holdout"))
    args = parser.parse_args()
    score(args.plan, args.device, args.stage == "holdout")
