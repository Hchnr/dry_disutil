"""Solve, serialize and evaluate a fixed BF16 reference TF-OPD student."""

import argparse
import gc
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation_report import bootstrap
from drydistill.regmean_dual import DualRegMean
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as counter
from scripts import math_delta_path_protocol as heldout
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.tf_opd_capture import CACHE, LOCK, REPORT, TEACHER_DIRS, checked_lock, groups


FOLDER = CACHE / "student"
SHARD_SIZE = 2
TILE_ROWS = 1024
TOTAL = 7_298_011_136


def partition(key):
    if key.startswith("model.layers."):
        return int(int(key.split(".")[2]) >= 16)
    return 0 if key == "lm_head.weight" else 1


def shell_index():
    return {"metadata": {"total_size": 0, "total_parameters": 0}, "weight_map": {}}


def capture_receipt(role, lock):
    receipt = read_json(CACHE / f"{role}_inputs.json")
    verify(LOCK, receipt["plan_sha256"])
    verify(CACHE / f"{role}_inputs.safetensors", receipt["inputs_sha256"])
    expected = sum(len(r["input"]) + len(r["completion"]) for r in lock["inputs"][role])
    if receipt["groups"] != 129 or receipt["input_tokens"] != expected or receipt["weights"] != lock["weights"][role]:
        raise ValueError("The native input capture changed")
    return receipt


@torch.inference_mode()
def one_tensor(key, source_tensors, solver, device):
    math, code, base = (source.tensor(key, "cpu") for source in source_tensors)
    if math.shape != code.shape or math.shape != base.shape:
        raise ValueError(f"Source tensors differ at {key}")
    result = torch.empty_like(code, dtype=torch.bfloat16)
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    residual = None
    for row in range(0, len(result), TILE_ROWS):
        rows = slice(row, row + TILE_ROWS)
        m, c, b = (value[rows].to(device, dtype=torch.float64) for value in (math, code, base))
        if solver is None:
            full = m + c - b
        else:
            full, check = solver.solve(m, c, check=(row == 0))
            if check is not None:
                residual = check
        rounded = full.bfloat16()
        result[rows].copy_(rounded.cpu())
        delta, stored = full - b, rounded.double() - b
        totals += torch.stack((delta.square().sum(), stored.square().sum(), (delta * stored).sum()))
    return result, totals.tolist(), residual


@torch.inference_mode()
def solve_part(part, device):
    torch.set_num_threads(6)
    device = torch.device(device)
    torch.cuda.set_device(device)
    lock = checked_lock()
    start = time.perf_counter()
    artifact = CACHE / f"part_{part}.json"
    if artifact.exists():
        raise FileExistsError(artifact)
    FOLDER.mkdir(parents=True, exist_ok=True)
    roles = ("math31", "code")
    stats = {role: capture_receipt(role, lock) for role in roles}
    for role, folders in lock["weights"].items():
        for file, digest in folders.items():
            verify(TEACHER_DIRS[role] / file, digest)
    readers = tuple(Weights(TEACHER_DIRS[role]) for role in (*roles, "base"))
    if any(other.keys != readers[0].keys for other in readers[1:]):
        raise ValueError("The three frozen checkpoints have different tensor keys")
    new, epsilon, rounding = {}, {}, {}
    solved = set()
    verified_residual_maximum = 0.
    torch.cuda.reset_peak_memory_stats(device)
    with ExitStack() as contexts:
        files = [contexts.enter_context(safe_open(CACHE / f"{role}_inputs.safetensors", framework="pt", device="cpu"))
                 for role in roles]
        for label, modules in groups():
            keys = [x + ".weight" for x in modules]
            if partition(keys[0]) != part:
                continue
            if any(partition(key) != part for key in keys):
                raise ValueError("A shared Gram group straddles shards")
            matrix = [f.get_tensor(label).to(device, dtype=torch.float64) for f in files]
            solver = DualRegMean(*matrix, alpha=lock["alpha"])
            epsilon[label] = int((solver.total_diagonal == 0).sum())
            for key in keys:
                tensor, accum, residual = one_tensor(key, readers, solver, device)
                if residual is None or not 0 <= residual < 1e-7:
                    raise ValueError(f"RegMean residual inconsistent at {key}: {residual}")
                new[key], rounding[key] = tensor, accum
                verified_residual_maximum = max(verified_residual_maximum, residual)
                solved.add(key)
            del matrix, solver
            if label.endswith(".down") and int(label[:2]) % 4 == 3:
                print(part, "solved through layer", label, flush=True)
    for key in readers[0].keys:
        if partition(key) == part and key not in solved:
            new[key], rounding[key], _ = one_tensor(key, readers, None, device)
    peak = torch.cuda.max_memory_allocated(device)
    record = {"index": shell_index(), "shards": {}, "part": part, "device": str(device), "plan_sha256": sha(LOCK),
              "exporter_sha256": sha(Path(__file__)), "native_capture": stats, "rounding_sums": rounding,
              "group_zero_input_coordinates": epsilon, "regressed_weights": sorted(solved),
              "first_tile_max_relative_normal_residual": verified_residual_maximum, "peak_allocated_bytes": peak}
    shard = f"model-{part + 1:05d}-of-{SHARD_SIZE:05d}.safetensors"
    _serialize(FOLDER, shard, new, record)
    record["wall_seconds"] = time.perf_counter() - start
    write_json(artifact, record)
    print(part, shard, record["shards"][shard], len(solved), record["wall_seconds"], flush=True)


def join():
    lock = checked_lock()
    partitions = [read_json(CACHE / f"part_{i}.json") for i in range(SHARD_SIZE)]
    if (FOLDER / "fusion.json").exists():
        raise FileExistsError(FOLDER / "fusion.json")
    layer_entries, rounding, fitted = {}, {}, []
    record = {"index": shell_index(), "shards": {}, "plan_sha256": sha(LOCK), "method": "tf-opd-low-data",
              "sources": lock["weights"], "exporter_sha256": sha(Path(__file__)), "teacher_weights": [1, 1],
              "alpha": lock["alpha"], "solver": "exact FP64 Woodbury with diagonal shrinkage",
              "storage": "BF16", "backward_steps": 0, "generated_new_tokens": 0,
              "captures": partitions[0]["native_capture"], "full_current_input_tokens": 2848,
              "other_weights": "math31 + code - base",
              "holdout_lock_sha256": sha(heldout.LOCK), "partitions": []}
    for item in partitions:
        if (item["plan_sha256"], item["exporter_sha256"]) != (sha(LOCK), sha(Path(__file__))):
            raise ValueError("The independently exported shards disagree")
        if item["native_capture"] != record["captures"]:
            raise ValueError("Partitions used different statistics")
        for shard, digest in item["shards"].items():
            verify(FOLDER / shard, digest)
        record["shards"].update(item["shards"])
        record["index"]["weight_map"].update(item["index"]["weight_map"])
        for key, value in item["index"]["metadata"].items():
            record["index"]["metadata"][key] += value
        record["partitions"].append({k: item[k] for k in ("part", "device", "first_tile_max_relative_normal_residual",
                                                           "peak_allocated_bytes", "wall_seconds")})
        layer_entries.update(item["group_zero_input_coordinates"])
        fitted.extend(item["regressed_weights"])
        rounding.update(item["rounding_sums"])
    if record["index"]["metadata"]["total_parameters"] != TOTAL or len(fitted) != 225 or len(layer_entries) != 129:
        raise ValueError("The BF16 student has a missing parameter group or an incorrect physical budget")
    check = np.array([rounding[x] for x in fitted]).sum(axis=0)
    fused_norm, bf16_norm, product = check
    record["weight_rounding_cosine_regressed"] = float(product / np.sqrt(fused_norm * bf16_norm))
    record["group_zero_input_coordinates"] = layer_entries
    record["regressed_weights"] = sorted(fitted)
    finalize("student", Weights(TEACHER_DIRS["code"]), FOLDER, {"results": REPORT}, record)
    print(FOLDER, sha(FOLDER / "fusion.json"), record["weight_rounding_cosine_regressed"], flush=True)


@torch.inference_mode()
def evaluate(device):
    checked_lock()
    score_dir = Path("results/ifeval_fusion/tf_opd_low_data")
    score_dir.mkdir(parents=True, exist_ok=True)
    destination = score_dir / "holdout_tf_opd.json"
    if destination.exists():
        raise FileExistsError(destination)
    receipt = FOLDER / "fusion.json"
    item = read_json(receipt)
    verify(LOCK, item["plan_sha256"])
    verify(heldout.LOCK, item["holdout_lock_sha256"])
    frozen = read_json(heldout.LOCK)
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    if sha(FOLDER / "tokenizer.json") != sha(Path(settings["tokenizer"])):
        raise ValueError("The native Code tokenizer must exactly match the frozen scoring tokenizer")
    for name, digest in (item["shards"] | item["extra_files"]).items():
        verify(FOLDER / name, digest)
    torch.cuda.set_device(device)
    model, info = AutoModelForCausalLM.from_pretrained(FOLDER, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, attn_implementation="sdpa", device_map={"": device}, output_loading_info=True)
    if (any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
            or sum(p.numel() for p in model.parameters()) != TOTAL):
        raise ValueError("The native BF16 checkpoint did not strictly load at the same size")
    start = time.perf_counter()
    model.eval()
    tokens = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
    rows, preflight = counter.generate(model, frozen["cohort"]["holdout"], tokens, settings)
    write_json(destination, {"lock_sha256": sha(heldout.LOCK), "construction_lock_sha256": sha(LOCK),
                             "checkpoint_sha256": sha(receipt), "preflight": preflight, "rows": rows,
                             "wall_seconds": time.perf_counter() - start})
    print(len(rows), destination, sha(destination), flush=True)


def score():
    lock = checked_lock()
    roots = (heldout.data_path("holdout", "code"), heldout.data_path("holdout", "math31"),
             Path("results/ifeval_fusion/tf_opd_low_data/holdout_tf_opd.json"))
    names = ("code", "math31", "tf_opd")
    expected = [heldout.receipt("code"), heldout.receipt("math31"), FOLDER / "fusion.json"]
    evidence = {n: read_json(p) for n, p in zip(names, roots, strict=True)}
    frozen = read_json(heldout.LOCK)
    gold = {family: [r["row"]["id"] for r in frozen["cohort"]["holdout"] if r["row"]["task"] == task]
            for task, family in (("gsm_diag", "math"), ("mbpp_diag", "code"))}
    checked = {}
    for name, receipt in zip(names, expected, strict=True):
        verify(heldout.LOCK, evidence[name]["lock_sha256"])
        verify(receipt, evidence[name]["checkpoint_sha256"])
        rows = evidence[name]["rows"]
        if len(rows) != 88 or {r["id"] for r in rows} != set(gold["math"] + gold["code"]):
            raise ValueError("The candidate or one cached teacher does not match the 88 frozen IDs")
        checked[name] = {r["id"]: r for r in rows}
    result = {}
    for stage in ("raw", "completed"):
        metrics = {group: np.asarray([[bool(checked[n][row]["correct"]) and
                    (stage == "raw" or group == "code" or checked[n][row]["finish"] != "length")
                    for row in rows] for n in names], dtype=np.float64) for group, rows in gold.items()}
        point, draws = bootstrap(metrics, 10_000, 20261219)
        combine = point["specialty"]
        candidate = draws["specialty"][2]
        result[stage] = {
            "counts": {k: dict(zip(names, m.sum(axis=1).tolist(), strict=True)) for k, m in metrics.items()},
            "macro_percent": dict(zip(names, combine.tolist(), strict=True)),
            "vs_teacher_pp": {n: float(combine[2] - combine[i]) for i, n in enumerate(names[:2])},
            "vs_teacher_95_pp": {n: np.quantile(candidate - draws["specialty"][i], [.025, .975]).tolist()
                                 for i, n in enumerate(names[:2])},
            "vs_best_teacher_pp": float(combine[2] - max(combine[:2])),
            "vs_best_teacher_95_pp": np.quantile(candidate - draws["specialty"][:2].max(axis=0), [.025, .975]).tolist(),
            "paired_endpoint_95_pp": {
                family: {name: np.quantile(draws[family][2] - draws[family][i], [.025, .975]).tolist()
                         for i, name in enumerate(names[:2])} for family in gold
            },
        }
    write_json(REPORT / "holdout_scores.json", {"plan_sha256": sha(LOCK), "holdout_sha256": sha(heldout.LOCK),
        "source_evaluations": {n: sha(p) for n, p in zip(names, roots, strict=True)}, "input_counts": {k: len(v) for k, v in gold.items()},
        "training_sequences": {n: len(seqs) for n, seqs in lock["inputs"].items()}, "scores": result})
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("part", "join", "holdout", "score"))
    parser.add_argument("--part", type=int, choices=range(SHARD_SIZE))
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    args = parser.parse_args()
    if args.action == "part":
        if args.part is None:
            parser.error("The part action requires a part number")
        solve_part(args.part, args.device)
    elif args.action == "join":
        join()
    elif args.action == "holdout":
        evaluate(args.device)
    else:
        score()
