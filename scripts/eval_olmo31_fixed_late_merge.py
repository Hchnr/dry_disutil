"""Test a direct two-checkpoint Math merge without a fitted BF16 dose target."""

import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from query_layered_frontier import write_student
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights
from drydistill.generation_report import bootstrap
from drydistill.query_compact import read_weights
from scripts import eval_olmo31_late_uniform_formal as previous
from scripts import eval_olmo31_topology_formal as formal
from scripts import olmo31_late_uniform_donor as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

REPORT = prior.REPORT / "fixed_scalar"
ART = prior.ART / "fixed_scalar"
RAW = prior.RAW / "fixed_scalar"
DESIGN, FORMAL = REPORT / "design.json", REPORT / "formal_protocol.json"
ROLES = ("fixed_masked", "fixed_all_columns")
REFERENCES = ("uniform_donor", "uniform_reciprocal", "trace_reciprocal", "code31", "math31")
SCALE = 0.75
LAYERS = tuple(range(16, 32))
AXES = {"q": "compact_query", "k": "compact_key"}
PARAMETERS = 7_298_011_136


def sources(records):
    for name, mark in records.items():
        verify(Path(name), mark)


def freeze_design():
    if DESIGN.is_file():
        lock = prior.read(DESIGN)
        sources(lock["metadata_sha256"])
        return lock
    code, math = (Path(f"data/models/olmo-{name}31") for name in ("code", "math"))
    gain_design = prior.read(prior.phase.PLAN)
    mask = Path(gain_design["legacy_mask_config"])
    stock_support = prior.read(prior.LOCK)
    code_support = stock_support["suppressed_columns_excluded"]
    if len(code_support) != 32 or any(len(set(row)) != 128 for row in code_support):
        raise ValueError("Expected the original 128-column masks")
    config, other = [prior.read(p / "config.json") for p in (code, math)]
    for key in ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size", "num_attention_heads"):
        if config[key] != other[key]:
            raise ValueError(f"Teacher architecture mismatch for {key}")
    if config["num_hidden_layers"] != 32 or config["hidden_size"] != 4096:
        raise ValueError("The registered full OLMo 3.1 topology changed")
    teacher_files = {}
    for name, folder in (("code31", code), ("math31", math)):
        manifest = prior.read(folder / "source.json")
        teacher_files[name] = {"path": str(folder), "shards": {
            item["path"]: item["lfs"]["oid"] for item in manifest["entries"] if item["path"].endswith(".safetensors")}}
    files = [Path(__file__), prior.phase.PLAN, prior.LOCK, mask, *(p / n for p in (code, math)
                                                                  for n in ("source.json", "config.json", "tokenizer.json"))]
    REPORT.mkdir(parents=True, exist_ok=True)
    lock = {
        "metadata_sha256": {str(p): sha(p) for p in files}, "teachers": teacher_files,
        "reciprocal_mask_config": str(mask), "suppressed_columns_for_masked_control": code_support,
        "layers_one_based": [i + 1 for i in LAYERS], "scalar": SCALE, "parameters": PARAMETERS,
        "roles": ROLES, "training_tokens": 0, "teacher_forwards": 0, "backwards": 0,
        "rule": "Use fixed 3/4 interpolation in the last 16 down projections. Directly round to native BF16 once. "
                "Recompute the established analytic Q/K gain transform from Code3.1 and the frozen projection mask. "
                "The masked variant retains the prior 128 diagnostic columns unchanged. The all-column variant merges "
                "every coordinate of those sixteen projections. Do not read a trace-selected FFN checkpoint, a target dose, "
                "task examples, scores, or a previously rounded output during construction. The architecture support and "
                "scalar are fixed historical design choices, not novel fitted or tuned quantities in these two runs.",
    }
    write_json(DESIGN, lock)
    return lock


def reciprocal_gains(state, mask):
    result = {}
    for layer in range(32):
        frozen, kernels, keys = [], [], []
        for axis, conf in AXES.items():
            key = f"model.layers.{layer}.self_attn.{axis}_norm.weight"
            value = state[key].float().reshape(32, 2, 64)
            dropped = torch.ones(4096)
            dropped[mask[conf][layer]["keep"]] = 0.0
            frozen.append(value)
            kernels.append(dropped.reshape_as(value))
            keys.append(key)
        q, k = kernels
        log_scale = (k - q) * (0.5 * np.log(2.0))
        log_scale = 0.5 * (log_scale - log_scale.flip(1))
        log_scale[:, :, :32] = 0.0
        for key, value, sign in zip(keys, frozen, (1, -1), strict=True):
            result[key] = (value * (sign * log_scale).exp()).flatten().bfloat16()
    return result


@torch.inference_mode()
def build(device):
    lock = freeze_design()
    for teacher in lock["teachers"].values():
        sources({str(Path(teacher["path"]) / name): mark for name, mark in teacher["shards"].items()})
    started = monotonic()
    torch.cuda.set_device(device)
    code, math = [Path(lock["teachers"][r]["path"]) for r in ("code31", "math31")]
    state, math_source = read_weights(code), Weights(math)
    gains = reciprocal_gains(state, prior.read(Path(lock["reciprocal_mask_config"])))
    old_bundle = prior.read(prior.LOCK)["reciprocal_gain_bundle"]
    verify(Path(old_bundle["path"]), old_bundle["sha256"])
    expected = load_file(old_bundle["path"])
    if set(gains) != set(expected) or not all(torch.equal(gains[k], expected[k]) for k in gains):
        raise ValueError("Recomputed analytic gains differ from the fixed known physical transform")
    outputs = {role: {} for role in ROLES}
    stats = {role: [] for role in ROLES}
    for layer in LAYERS:
        key = f"model.layers.{layer}.mlp.down_proj.weight"
        anchor = state[key].to(device).float()
        delta = math_source.tensor(key, device).float() - anchor
        all_columns = (anchor + SCALE * delta).bfloat16()
        frozen = lock["suppressed_columns_for_masked_control"][layer]
        masked = all_columns.clone()
        masked[:, frozen] = anchor[:, frozen].bfloat16()
        for role, values in zip(ROLES, (masked, all_columns), strict=True):
            real = values.float() - anchor
            stats[role].append({"layer": layer + 1, "actual_squared_dose": float(real.square().sum(dtype=torch.float64)),
                                "changed_coordinates": int(real.count_nonzero())})
            outputs[role][key] = values.cpu()
    total = sum(t.numel() for t in state.values())
    if total != PARAMETERS or len(state) != 355 or any(t.dtype != torch.bfloat16 for t in state.values()):
        raise ValueError("Direct results must remain full original-size native BF16")
    for role in ROLES:
        live = state | outputs[role] | gains
        out = ART / role
        mark = write_student(live, prior.read(code / "config.json"), code, out)
        with safe_open(out / "model.safetensors", framework="pt") as stored:
            if set(stored.keys()) != set(live) or any(not torch.equal(stored.get_tensor(k), v) for k, v in live.items()):
                raise ValueError("Stored direct weights do not match their teacher-derived tensors")
        proof = {"design_sha256": sha(DESIGN), "path": str(out), "weights_sha256": mark, "parameters": total,
                 "config_sha256": sha(out / "config.json"), "tokenizer_sha256": sha(out / "tokenizer.json"),
                 "analytic_gain_matches_previous_bf16": True, "native_tensor_count": len(live), "layers": stats[role],
                 "actual_squared_dose": sum(r["actual_squared_dose"] for r in stats[role]),
                 "construction_seconds_since_start": monotonic() - started}
        write_json(REPORT / f"{role}.json", proof)
        print(role, proof["weights_sha256"], proof["actual_squared_dose"], flush=True)


def freeze_formal():
    if FORMAL.is_file():
        plan = prior.read(FORMAL)
        sources(plan["sources"])
        return plan
    inherited = prior.read(previous.LOCK)
    files = {str(Path(__file__)): sha(Path(__file__)), str(DESIGN): sha(DESIGN), str(previous.LOCK): sha(previous.LOCK),
             str(previous.REPORT / "scores.json"): sha(previous.REPORT / "scores.json"), **inherited["sources"]}
    candidates = {}
    for role in ROLES:
        receipt = REPORT / f"{role}.json"
        properties = prior.read(receipt)
        verify(DESIGN, properties["design_sha256"])
        files[str(receipt)] = sha(receipt)
        folder = Path(properties["path"])
        for filename, field in (("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256")):
            verify(folder / filename, properties[field])
            files[str(folder / filename)] = properties[field]
        candidates[role] = {"receipt_sha256": sha(receipt), "weights_sha256": properties["weights_sha256"],
                            "config_sha256": properties["config_sha256"]}
    saved = prior.read(previous.REPORT / "scores.json")
    verify(previous.LOCK, saved["protocol_sha256"])
    archive = {"code31": inherited["paired_teacher_sources"]["code31"], "math31": inherited["paired_teacher_sources"]["math31"],
               "trace_reciprocal": inherited["trace_formal_references"]["trace_reciprocal"]}
    for role in ("uniform_donor", "uniform_reciprocal"):
        path = previous.RAW / f"{role}.json"
        archive[role] = {"path": str(path), "sha256": sha(path)}
    for item in archive.values():
        verify(Path(item["path"]), item["sha256"])
        files[item["path"]] = item["sha256"]
    tokenizer, identity, items = formal.prompt_batches(inherited["settings"], inherited["expected_ids"])
    if identity != inherited["prompt_sha256"] or len(items) != 1483:
        raise ValueError("Exact formal prompts or measures changed")
    for role in ROLES:
        native = Tokenizer.from_file(str(ART / role / "tokenizer.json"))
        if native.get_vocab() != tokenizer.get_vocab() or any(native.encode(s, add_special_tokens=False).ids != ids
                                                               for _, ids, _, s in items):
            raise ValueError("The formal prompt tokenization differs")
    plan = {**{key: inherited[key] for key in ("settings", "expected_ids", "prompt_sha256", "parameters", "bootstrap")},
            "sources": files, "archive": archive, "candidates": candidates,
            "scope": "Precisely paired original formal tasks. Report strongest-teacher comparison and both simpler "
                     "physical candidates against the same-dose fitted reference. This reused benchmark permits comparison "
                     "with original acceptance but is not a new independent sample."}
    write_json(FORMAL, plan)
    return plan


def run(role, device):
    plan = freeze_formal()
    with patch.multiple(formal, LOCK=FORMAL, RUN=RAW, freeze=lambda: plan), patch.object(formal.transfer, "ART", ART):
        formal.run(role, device)


def report():
    plan = freeze_formal()
    data, raw = {}, {}
    for role in REFERENCES + ROLES:
        if role in ROLES:
            path = RAW / f"{role}.json"
            run_result = prior.read(path)
            verify(FORMAL, run_result["protocol_sha256"])
            verify(REPORT / f"{role}.json", run_result["checkpoint_sha256"])
            rows = run_result["rows"]
        else:
            path = Path(plan["archive"][role]["path"])
            rows = ([json.loads(line) for line in path.read_text().splitlines()] if path.suffix == ".jsonl"
                    else prior.read(path)["rows"])
        data[role] = {(r["task"], r["id"]): r for r in rows}
        expected = {(task, item) for task, ids in plan["expected_ids"].items() for item in ids}
        if set(data[role]) != expected or len(rows) != len(expected):
            raise ValueError(f"Different paired formal prompts for {role}")
        raw[role] = sha(path)
    roles = REFERENCES + ROLES
    teacher_slots = [roles.index(r) for r in ("code31", "math31")]
    scores = {}
    for mode in ("raw", "true_eos"):
        by_task = {task: np.asarray([[bool(data[r][task, i]["correct"]) and (
            mode == "raw" or task != "gsm8k" or data[r][task, i]["finish"] == "eos")
            for i in ids] for r in roles], dtype=float) for task, ids in plan["expected_ids"].items()}
        point, draws = bootstrap(by_task, *plan["bootstrap"])
        both, intervals = point["specialty"], draws["specialty"]
        comparisons = {}
        for role in ROLES:
            k = roles.index(role)
            comparisons[role] = {ref: paired(both[k] - both[j], intervals[k] - intervals[j])
                                 for ref in (*REFERENCES[:3], *ROLES) if ref != role for j in (roles.index(ref),)}
            comparisons[role]["max_teacher"] = paired(both[k] - both[teacher_slots].max(),
                                                       intervals[k] - intervals[teacher_slots].max(axis=0))
        scores[mode] = {"counts": {k: dict(zip(roles, map(int, v.sum(1)), strict=True)) for k, v in by_task.items()},
                        "specialty_paired": comparisons}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(FORMAL), "raw_sha256": raw, "scores": scores})
    print({label: value["counts"] for label, value in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "freeze_formal", "run", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "build":
        build(torch.device(args.device))
    elif args.action == "freeze_formal":
        freeze_formal()
    elif args.action == "run":
        run(args.role, args.device)
    else:
        report()
