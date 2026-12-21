"""Score a native OLMo 2 variable-width FFN with exact frozen cohorts."""

import argparse
import gc
import json
import math
from copy import copy
from hashlib import file_digest
from pathlib import Path

import olmo2_plane_validation as native
import torch
from accelerate import init_empty_weights
from olmo2_ffn_diagonal_propagation import study
from report_query_frontier import relative, save as save_table
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.query_compact import PROJECTION_CONFIGS, CompactProjection, read_weights, validate_compact_gains
from drydistill.single_probe import dump


def load_variable(path, device, widths=None):
    cfg = native.olmo2_config(path)
    widths = widths if widths is not None else getattr(cfg, "intermediate_sizes", None)
    if (not widths or len(widths) != cfg.num_hidden_layers
        or any(type(w) is not int or w <= 0 for w in widths)):
        raise ValueError("Expected the physical FFN width of every layer")
    plans = {role: getattr(cfg, field) for role, field in PROJECTION_CONFIGS.items() if hasattr(cfg, field)}
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for layer, width in zip(model.model.layers, widths, strict=True):
            layer_cfg = copy(cfg)
            layer_cfg.intermediate_size = width
            layer.mlp = type(layer.mlp)(layer_cfg)
        for role, layers in plans.items():
            for layer, spec in zip(model.model.layers, layers, strict=True):
                if spec is not None:
                    key = f"{role}_proj"
                    projection = getattr(layer.self_attn, key)
                    setattr(layer.self_attn, key,
                            CompactProjection(projection.in_features, projection.out_features,
                                              spec["keep"], spec["rank"], device="meta", diagonal=spec["diagonal"]))
    state = {key: value.to(dtype=torch.bfloat16) for key, value in read_weights(path).items()}
    model.load_state_dict(state, strict=True, assign=True)
    validate_compact_gains(model, plans)
    model = model.to(device=device).eval()
    if model.model.rotary_emb.inv_freq.dtype != torch.float32:
        raise ValueError("The native OLMo 2 RoPE frequency buffer must remain in FP32")
    for layer, width in zip(model.model.layers, widths, strict=True):
        for role, shape in (("gate", (width, cfg.hidden_size)), ("up", (width, cfg.hidden_size)),
                            ("down", (cfg.hidden_size, width))):
            projection = getattr(layer.mlp, role + "_proj")
            if tuple(projection.weight.shape) != shape or projection.weight.dtype != torch.bfloat16:
                raise ValueError("Unexpected physical FFN slice or dtype")
    return model


@torch.inference_mode()
def parity(uniform, device):
    cfg = native.olmo2_config(uniform)
    fixed_widths = [cfg.intermediate_size] * cfg.num_hidden_layers
    ids = torch.randint(cfg.vocab_size, (1, 257), generator=torch.Generator().manual_seed(20261218)).to(device)
    old = native.load_checkpoint(uniform, device)
    truth = old(input_ids=ids, use_cache=False, logits_to_keep=8).logits.cpu()
    del old
    gc.collect()
    torch.cuda.empty_cache()
    new = load_variable(uniform, device, widths=fixed_widths)
    checked = new(input_ids=ids, use_cache=False, logits_to_keep=8).logits.cpu()
    if not torch.equal(truth, checked):
        raise ValueError(f"Uniform native/adapter BF16 parity failed: {(truth.float() - checked.float()).abs().max()}")
    del new
    gc.collect()
    torch.cuda.empty_cache()
    return {"identical_native_uniform_logits": True, "synthetic_prompt_tokens": ids.numel(),
            "diagnostic_forwards": 2, "logit_elements_compared": truth.numel()}


def file_hash(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def audit(path, plan, candidate):
    for line in (Path(plan["results"]) / "preconstruction.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256(name) != digest:
            raise ValueError(f"Changed frozen construction input: {name}")
    mapping = json.loads((candidate / "mapping.json").read_text())
    if (mapping["plan_sha256"] != sha256(path) or mapping["parameters"] != plan["parameters"]
        or mapping["model_sha256"] != file_hash(candidate / "model.safetensors")):
        raise ValueError("Changed variable-width candidate")
    config = json.loads((candidate / "config.json").read_text())
    widths = [layer["width"] for layer in mapping["layers"]]
    base = Path(plan["base"])
    original = json.loads((base / "config.json").read_text())
    expected = {**original, "intermediate_sizes": widths, "intermediate_size": plan["width"]}
    if config != expected or len(set(widths)) < 2:
        raise ValueError("Unexpected FFN widths or changed non-FFN configuration")
    checked_ffn, checked_other = 0, 0
    with (
        safe_open(base / "model.safetensors", framework="pt", device="cpu") as old,
        safe_open(candidate / "model.safetensors", framework="pt", device="cpu") as model,
    ):
        keys = model.keys()
        if keys != old.keys() or sum(math.prod(model.get_slice(k).get_shape()) for k in keys) != plan["parameters"]:
            raise ValueError("Unexpected checkpoint keys or physical parameter budget")
        for key in keys:
            initial = old.get_tensor(key)
            physical = model.get_tensor(key)
            if ".mlp." not in key:
                if not initial.equal(physical):
                    raise ValueError(f"Changed untouched tensor: {key}")
                checked_other += 1
                continue
            layer = int(key.split(".")[2])
            axis = 1 if ".down_proj." in key else 0
            keep = torch.ones(initial.shape[axis], dtype=torch.bool)
            keep[mapping["layers"][layer]["removed"]] = False
            if int(keep.sum()) != widths[layer] or not initial.index_select(axis, keep.nonzero().flatten()).equal(physical):
                raise ValueError(f"Invalid physical retained slice: {key}")
            checked_ffn += 1
    dump(path.parent / "physical_audit.json", {"parameter_count": mapping["parameters"], "widths": widths,
         "original_ffn_slices": checked_ffn, "identical_non_ffn_tensors": checked_other})
    return mapping


def native_protocol(task):
    return {"task": task, "context_length": 2048, "tokens_per_batch": 16384, "logits_chunk": 4096,
            "fused_cross_entropy": True, "precision": "bfloat16", "loader": sha256(native.__file__),
            "scorer": sha256("src/drydistill/eval_score.py")}


def score_group(task, data, archive, names, candidate, teacher, device, out):
    info = json.loads((data / "manifest.json").read_text())[task]
    if sha256(data / f"{task}.jsonl") != info["sha256"]:
        raise ValueError(f"Changed evaluation documents: {task}")
    tokenizer_path = teacher / "tokenizer.json"
    tokenizer_sha = sha256(tokenizer_path)
    if sha256(candidate / "tokenizer.json") != tokenizer_sha:
        raise ValueError("The student must use the original tokenizer")
    native_protocol_fields = native_protocol(task)
    evidence = {}
    for key, location in zip(names, archive, strict=True):
        meta, contents = read_run(location)
        if (meta["data"] != {task: info} or meta["protocol"] != native_protocol_fields
            or meta["tokenizer_sha256"] != tokenizer_sha or meta["limit"] is not None):
            raise ValueError(f"Mismatched original evaluation: {location}")
        evidence[key] = contents[task], meta["parameters"]
    output = out / candidate.name
    protocol = {**native_protocol_fields, "variable_width_adapter": sha256(__file__)}
    meta = {"protocol": protocol, "data": {task: info}, "tokenizer_sha256": tokenizer_sha, "limit": None,
            "source": str(candidate), "weights_manifest": sha256(candidate / "mapping.json"),
            "config": sha256(candidate / "config.json")}
    marker = output / "collected.json"
    if marker.exists():
        old, records = read_run(output)
        if any(old[key] != value for key, value in meta.items()):
            raise ValueError(f"Use isolated results for changed evaluation inputs: {output}")
        rows, count = records[task], old["parameters"]
    else:
        output.mkdir(parents=True, exist_ok=True)
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        prepared = task_inputs(data, task, tokenizer, {"context_length": 2048}, {"tokens_per_batch": 16384}, None)
        model = load_variable(candidate, device)
        rows = score_task(model, prepared, 4096, True)
        count = sum(p.numel() for p in model.parameters())
        if len(rows) != info["items"]:
            raise ValueError("Missing variable-width evaluation records")
        raw = output / f"{task}.jsonl"
        save(raw, rows, lines=True)
        save(marker, {**meta, "parameters": count, "tasks": {task: {"items": len(rows), "sha256": sha256(raw)}}})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    evidence[candidate.name] = rows, count
    matched = [(row["id"], row["tokens"]) for row in evidence["teacher"][0]]
    if any([(r["id"], r["tokens"]) for r in docs] != matched for docs, _ in evidence.values()):
        raise ValueError("Unpaired documents or token counts")
    return evidence


def summarize_group(task, current, evidence, records, comparisons, documents):
    truth = evidence["teacher"][0]
    for alias, (rows, count) in evidence.items():
        ppl, delta, low, high = relative(rows, truth)
        records.append({"task": task, "model": alias, "documents": len(rows), "tokens": sum(r["tokens"] for r in rows),
                        "parameters": count, "ppl": ppl, "change_percent": delta, "lower": low, "upper": high})
    rows = evidence[current][0]
    for alias, (reference, _) in evidence.items():
        if alias not in ("teacher", current):
            _, delta, low, high = relative(rows, reference)
            comparisons.append({"task": task, "model": current, "reference": alias,
                                "change_percent": delta, "lower": low, "upper": high})
    for i, row in enumerate(rows):
        documents.append({"task": task, "id": row["id"], "tokens": row["tokens"],
                          **{f"{alias}_nll": other[i]["nll"] for alias, (other, _) in evidence.items()}})
    print(f"{task}: {current} PPL {records[-1]['ppl']:.6f}, "
          f"relative {records[-1]['change_percent']:+.6f}% "
          f"[{records[-1]['lower']:+.6f}%, {records[-1]['upper']:+.6f}%]", flush=True)


def score_receipt(paths, hashes):
    for path in paths:
        hashes[str(path)] = sha256(path)


@torch.inference_mode()
def run(path, device, independent):
    plan = study(path)
    teacher, candidate, output = (Path(plan[key]) for key in ("teacher", "candidate", "results"))
    anchor = json.loads(Path(plan["reference_study"]).read_text())
    uniform = json.loads(Path(plan["uniform_study"]).read_text())
    archive = Path(uniform["results"])
    anchor_root = Path(anchor["results"])
    uniform_path, anchor_path = (Path(p["candidate"]) for p in (uniform, anchor))
    names = ("teacher", anchor_path.name, uniform_path.name)
    marker = path.parent / "predevelopment.json"
    if independent:
        result = json.loads((path.parent / "development_decision.json").read_text())
        if not result["passes_development"]:
            raise ValueError("Candidate has not met the prelocked development gate")
        freeze = json.loads(Path(plan["holdout_protocol_source"]).read_text())
        if plan["paired_ratio_upper"] != freeze["paired_ratio_upper"] or plan["bootstrap"] != freeze["bootstrap"]:
            raise ValueError("Changed held-out gate or paired bootstrap")
        names = ("teacher", anchor_path.name)
        anchor_root = Path(anchor["results"] + "_holdout")
        output = Path(plan["results"] + "_holdout")
        groups = {name: (item["task"], Path(item["data"]), [anchor_root / name / alias for alias in names])
                  for name, item in freeze["cohorts"].items()}
        for name, item in freeze["cohorts"].items():
            data = Path(item["data"])
            if (sha256(data / "manifest.json") != item["manifest_sha256"]
                or sha256(data / f'{item["task"]}.jsonl') != item["corpus_sha256"]):
                raise ValueError(f"Changed independent corpus: {name}")
        prior = json.loads(marker.read_text())["files"]
        if (prior[str(candidate / "mapping.json")] != result["mapping_sha256"]
            or prior[str(candidate / "model.safetensors")] != result["model_sha256"]
            or prior[str(Path(__file__))] != sha256(__file__)
            or result["mapping_sha256"] != sha256(candidate / "mapping.json")
            or result["model_sha256"] != file_hash(candidate / "model.safetensors")):
            raise ValueError("Changed admitted checkpoint")
        mapping = json.loads((candidate / "mapping.json").read_text())
        marker = path.parent / "holdout/freeze.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        hashes = {str(path.parent / "development_decision.json"): sha256(path.parent / "development_decision.json"),
                  str(path.parent / "predevelopment.json"): sha256(path.parent / "predevelopment.json"),
                  plan["holdout_protocol_source"]: sha256(plan["holdout_protocol_source"])}
    else:
        mapping = audit(path, plan, candidate)
        groups = {task: (task, Path(source["data"]), [archive / task / "teacher",
                  anchor_root / task / anchor_path.name, archive / task / uniform_path.name])
                  for task, source in plan["development"].items()}
        for task, source in plan["development"].items():
            if sha256(Path(source["data"]) / f"{task}.jsonl") != source["sha256"]:
                raise ValueError(f"Changed development corpus: {task}")
        dump(path.parent / "adapter_parity.json", parity(uniform_path, device))
        hashes = {str(path.parent / "adapter_parity.json"): sha256(path.parent / "adapter_parity.json")}
    score_receipt((path, Path(__file__), Path(native.__file__), Path("src/drydistill/eval_score.py"),
                   Path("src/drydistill/eval_run.py"), Path("src/drydistill/eval_report.py"),
                   candidate / "config.json", candidate / "mapping.json", candidate / "tokenizer.json"), hashes)
    for task, data, controls in groups.values():
        score_receipt((data / "manifest.json", data / f"{task}.jsonl"), hashes)
        for source in controls:
            score_receipt((source / "collected.json", source / f"{task}.jsonl"), hashes)
    hashes[str(candidate / "model.safetensors")] = mapping["model_sha256"]
    receipt = {"files": hashes, "device": device, "paired_ratio_upper": plan["paired_ratio_upper"],
               "bootstrap": plan["bootstrap"]}
    if marker.exists() and json.loads(marker.read_text()) != receipt:
        raise ValueError("The immutable scoring receipt changed")
    dump(marker, receipt)
    scores, comparisons, documents = [], [], []
    for label, (task, data, controls) in groups.items():
        observations = score_group(task, data, controls, names, candidate, teacher, device, output / label)
        if observations[candidate.name][1] != plan["parameters"] or observations["teacher"][1] != plan["teacher_parameters"]:
            raise ValueError("Unexpected loaded parameter count")
        if not independent and observations[uniform_path.name][1] != plan["parameters"]:
            raise ValueError("Unmatched uniform control budget")
        summarize_group(task, candidate.name, observations, scores, comparisons, documents)
    upper = {row["task"]: row["upper"] for row in scores if row["model"] == candidate.name}
    limit = 100 * (plan["paired_ratio_upper"] - 1)
    passed = all(math.isfinite(hi) and hi <= limit for hi in upper.values())
    report = marker.parent
    save_table(report / ("summary.csv" if independent else "development.csv"), scores)
    save_table(report / "paired.csv", comparisons)
    save_table(report / "per_document.csv", documents)
    dump(report / ("decision.json" if independent else "development_decision.json"), {
        "upper_percent": upper, "gate_percent": limit,
        ("passes_holdout" if independent else "passes_development"): passed,
        "model_sha256": mapping["model_sha256"], "mapping_sha256": sha256(candidate / "mapping.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("stage", choices=("development", "holdout"))
    args = parser.parse_args()
    run(args.plan, args.device, args.stage == "holdout")
