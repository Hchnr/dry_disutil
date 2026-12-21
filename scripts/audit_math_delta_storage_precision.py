"""Separate the interpolation's storage rounding from the native compute dtype."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation_report import bootstrap
from scripts import math_delta_path_fold as fold
from scripts import math_delta_path_protocol as experiment
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

LOCK = REPORTS / "math_delta_storage_precision_lock.json"
SCORES = REPORTS / "math_delta_storage_precision_scores.json"
WORK = experiment.WORK / "storage_precision"
ARTIFACT = experiment.ARTIFACTS / "directional-fp16"
ROLE_KINDS = {
    "native": ("directional", torch.bfloat16),
    "bf16_target_fp16_runtime": ("directional", torch.float16),
    "fp16_target_fp16_runtime": ("directional-fp16", torch.float16),
    "code_fp16_runtime": ("code", torch.float16),
    "math31_fp16_runtime": ("math31", torch.float16),
}


def freeze():
    receipt = experiment.receipt("directional")
    manifest = read_json(receipt)
    verify(experiment.LOCK, manifest["lock_sha256"])
    verify(fold.FIT, manifest["fit_sha256"])
    verify(receipt, experiment.checked_run("holdout", "directional")["checkpoint_sha256"])
    frozen = {"prior_lock": sha(experiment.LOCK), "fit_sha256": sha(fold.FIT), "dose": fold.DOSE,
              "selected_groups": read_json(fold.FIT)["selected"], "directed_checkpoint": sha(receipt),
              "teacher_checkpoints": {n: sha(experiment.receipt(n)) for n in ("code", "math31")},
              "holdout": "Same 64 arithmetic and 24 execution cases; fixed direction and coefficient.",
              "primary": "FP16 target minus BF16-rounded target using identical FP16 runtime",
              "runtime_control": "Re-run the original BF16 student on the same device.",
              "runtime_teacher_reference": "Both source teachers also run in FP16.",
              "source_sha256": {str(f): sha(f) for f in (Path(__file__), Path(fold.__file__))}}
    if LOCK.exists() and read_json(LOCK) != frozen:
        raise ValueError("storage precision protocol changed after registration")
    if not LOCK.exists():
        write_json(LOCK, frozen)
    return frozen


def model_path(name):
    return ARTIFACT if name == "directional-fp16" else experiment.receipt(name).parent


def source_files(name, frozen):
    path = model_path(name)
    if name in ("code", "math31"):
        receipt = experiment.receipt(name)
        verify(receipt, frozen["teacher_checkpoints"][name])
        hashes = Weights(path).source["weights"]
    else:
        receipt = path / "fusion.json"
        manifest = read_json(receipt)
        if name == "directional":
            verify(receipt, frozen["directed_checkpoint"])
        else:
            verify(LOCK, manifest["precision_lock_sha256"])
        hashes = manifest["shards"] | manifest["extra_files"]
    for file, digest in hashes.items():
        verify(path / file, digest)
    return sha(receipt)


def squared_energy(value):
    return float(value.square().sum(dtype=torch.float64))


@torch.inference_mode()
def export(frozen):
    source_files("code", frozen)
    source_files("math31", frozen)
    source_files("directional", frozen)
    sources = [Weights(model_path(n)) for n in ("code", "math31", "directional")]
    anchor, math, previous = sources
    if set(anchor.mapping) != set(math.mapping) or anchor.mapping != previous.mapping:
        raise ValueError("incompatible weight inventory or base shard mapping")
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if (ARTIFACT / "fusion.json").exists():
        raise FileExistsError(ARTIFACT / "fusion.json")
    groups = fold.task_groups()
    selected = frozen["selected_groups"]
    projections = {}
    record = {"method": "directional-fp16", "precision_lock_sha256": sha(LOCK), "shards": {},
              "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    with ExitStack() as files:
        tensors = [{f: files.enter_context(safe_open(s.path / f, framework="pt", device="cpu"))
                    for f in sorted(set(s.mapping.values()))} for s in sources]
        for file, shard in tensors[0].items():
            weights = {}
            keys = shard.keys()
            for key in keys:
                old = shard.get_tensor(key)
                rounded = tensors[2][previous.mapping[key]].get_tensor(key)
                if key not in groups or not selected[groups[key]]:
                    if not torch.equal(old, rounded):
                        raise ValueError(f"untouched source tensor differs: {key}")
                    weights[key] = old.half()
                    continue
                target = torch.lerp(old.float(), tensors[1][math.mapping[key]].get_tensor(key).float(), fold.DOSE)
                if not torch.equal(rounded, target.bfloat16()):
                    raise ValueError(f"original directed rounded target differs: {key}")
                new = weights[key] = target.half()
                projections[key] = {"values": new.numel(), "different_cast_values": int((new != rounded.half()).sum()),
                                    "target_energy": squared_energy(target - old.float()),
                                    "bf16_then_fp16_error": squared_energy(rounded.half().float() - target),
                                    "direct_fp16_error": squared_energy(new.float() - target)}
            saved, _ = _serialize(ARTIFACT, file, weights, record)
            with safe_open(saved, framework="pt", device="cpu") as check:
                if any(not torch.equal(value, check.get_tensor(key)) for key, value in weights.items()):
                    raise ValueError("physical FP16 export failed verification")
            print("wrote", saved, flush=True)
    if len(projections) != 112 or record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("changed projections or physical parameter budget differ")
    record["projections"] = projections
    anchor.cfg["dtype"] = "float16"
    finalize("directional-fp16", anchor, ARTIFACT, {"results": str(WORK)}, record)


@torch.inference_mode()
def run(role, frozen, device):
    name, dtype = ROLE_KINDS[role]
    identity = source_files(name, frozen)
    out = WORK / f"run_{role}.json"
    if out.exists():
        raise FileExistsError(out)
    plan, settings, tokenizer = experiment.plan()
    torch.cuda.set_device(device)
    model, details = AutoModelForCausalLM.from_pretrained(
        model_path(name), dtype=dtype, device_map={"": device}, local_files_only=True,
        attn_implementation="sdpa", output_loading_info=True)
    if (any(details.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
            or sum(p.numel() for p in model.parameters()) != 7_298_011_136):
        raise ValueError(f"non-strict same-parameter model load: {details}")
    model.eval()
    rows, preflight = experiment.counter.generate(model, plan["cohort"]["holdout"], tokenizer, settings)
    write_json(out, {"lock_sha256": sha(LOCK), "checkpoint_sha256": identity, "dtype": str(dtype),
                     "device": device, "preflight": preflight, "rows": rows})
    print(role, len(rows), preflight, flush=True)


def report():
    plan, _, _ = experiment.plan()
    ids = {c["row"]["id"] for c in plan["cohort"]["holdout"]}
    names = list(ROLE_KINDS)
    receipts = [read_json(WORK / f"run_{n}.json") for n in names]
    runs = [{r["id"]: r for r in rec["rows"]} for rec in receipts]
    if any(set(run) != ids or len(rec["rows"]) != 88 or rec["lock_sha256"] != sha(LOCK)
           for run, rec in zip(runs, receipts, strict=True)) or len({r["device"] for r in receipts}) != 1:
        raise ValueError("incomplete or mismatched cohort for precision comparison")
    math_ids = sorted(key for key in ids if runs[0][key]["task"] == "gsm_diag")
    code_ids = sorted(ids - set(math_ids))
    samples = {"math": [[r[i]["correct"] for i in math_ids] for r in runs],
               "completed_math": [[r[i]["correct"] and r[i]["finish"] != "length" for i in math_ids] for r in runs],
               "code": [[r[i]["correct"] for i in code_ids] for r in runs]}
    arrays = {k: np.asarray(x, dtype=float) for k, x in samples.items()}
    contrasts = {}
    for task, math in (("original", "math"), ("natural_completion", "completed_math")):
        score, draws = bootstrap({"gsm8k": arrays[math], "humaneval": arrays["code"]}, 5000, 20261219)
        contrasts[task] = {
            label: {m: paired(s[a] - s[b], draws[m][a] - draws[m][b]) for m, s in score.items()}
            for label, a, b in (("storage_at_same_fp16_compute", 2, 1), ("compute_at_same_bf16_storage", 1, 0))}
    exact = {"math_same_storage_changed_compute": sum(runs[0][i]["generated"] == runs[1][i]["generated"]
                                                       for i in math_ids),
             "math_same_compute_changed_storage": sum(runs[1][i]["generated"] == runs[2][i]["generated"]
                                                       for i in math_ids)}
    result = {"lock_sha256": sha(LOCK), "checkpoint_sha256": dict(zip(names, [r["checkpoint_sha256"]
              for r in receipts], strict=True)), "unchanged_math_trajectories": exact,
              "counts": {k: dict(zip(names, map(int, a.sum(axis=1)), strict=True)) for k, a in arrays.items()},
              "paired_contrasts": contrasts}
    write_json(SCORES, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "run", "report"))
    parser.add_argument("--role", choices=ROLE_KINDS)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    torch.set_num_threads(4)
    locked = freeze()
    if args.stage == "export":
        export(locked)
    elif args.stage == "run":
        if args.role is None:
            parser.error("--role is required for run")
        run(args.role, locked, args.device)
    else:
        report()
