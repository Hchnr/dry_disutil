"""Protect 32B full-attention FFNs without changing their four-layer budget."""

import argparse
import fcntl
import gc
import json
import os
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn import FFN_NAMES, load_variable_sharded, score_cohorts
from score_olmo32b_gqa_frontier import compare
from score_olmo32b_gqa_frontier import plan as original_plan
from score_sharded_olmo_qk import PROTOCOL, TASKS, TensorShards, source_index
from score_sharded_olmo_qk_holdout import prepare
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope

ROOT = Path("/tmp/dry_disutil_20261218/olmo32b")
OUT = ROOT / "quartet_ffn_protection"
PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/query_compact/32b_quartet_ffn_protection"
SOURCE = ROOT / "source"
DEV = ROOT / "frozen_layer_rope"
HOLD = ROOT / "holdout_layer_rope"
GRAM = ROOT / "q_ffn_gram"
LOWER = ROOT / "ffn_diagonal_controls"
PRESSURE = ROOT / "ffn_balanced_pressure"
GROUPED = ROOT / "ffn_conditional_group"
LEASE = ROOT.parent / "cuda6.lease"
PARAMETERS = 30_929_622_016
FROZEN_LOWER = 31_165_551_616
BLOCK = 16
RESTORE = 48
SPLIT = 41
PG = "wiki_pg19_validation"
PUBLIC = REPORT.parent


def read(path):
    return json.loads(path.read_text())


def masks(paths):
    return [load_file(p)["remove"] for p in paths]


def payload_digest(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def protected_mask(old, lower, pressure, grouped, types):
    if torch.any(lower & ~old) or old.shape != (64, 27648):
        raise ValueError("The lower tier must be a true subset of the original same-budget FFN mask")
    selected = old.clone()
    moves = []
    for first in range(0, 64, 4):
        full = first + 3
        sliding = range(first, full)
        if types[first:full + 1] != ["sliding_attention"] * 3 + ["full_attention"]:
            raise ValueError("The source must have the frozen three-local, one-global topology")
        returning = torch.where(old[full] & ~lower[full])[0]
        if len(returning) < RESTORE:
            raise ValueError(f"Layer {full + 1} cannot return the frozen channel count")
        # Prefer contested channels that at least one earlier construction retained.
        votes = pressure[full, returning].int() + grouped[full, returning].int()
        restored = returning[votes.argsort(stable=True)[:RESTORE]]
        selected[full, restored] = False
        capacities = {i: torch.where(pressure[i] & grouped[i] & ~old[i])[0] for i in sliding}
        spent = {i: 0 for i in sliding}
        for _ in range(RESTORE // BLOCK):
            eligible = [i for i in sliding if spent[i] + BLOCK <= len(capacities[i])]
            i = min(eligible, key=lambda i: (spent[i], int((selected[i] & ~lower[i]).sum()), i))
            selected[i, capacities[i][spent[i]:spent[i] + BLOCK]] = True
            spent[i] += BLOCK
        if selected[first:full + 1].sum() != old[first:full + 1].sum():
            raise ValueError("The local and global change did not balance within a quartet")
        moves.append({"restored_full_layer": full + 1, "restored_channels": restored.tolist(),
                      "paid_by_sliding": {str(i + 1): capacities[i][:count].tolist() for i, count in spent.items()}})
    if torch.any(lower & ~selected) or (selected & ~old).sum() != 16 * RESTORE or selected.sum() != old.sum():
        raise ValueError("The result changed the count or dropped a lower-tier invariant")
    return selected, moves


def freeze():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    cfg = read(SOURCE / "config.json")
    archive = original_plan(argparse.Namespace(source=SOURCE, development=DEV, holdout=HOLD))
    old_receipt = GRAM / "overlay/overlay.json"
    low_receipt = LOWER / "dual_old_widths/overlay/overlay.json"
    selection_inputs = [GRAM / "mask.safetensors", LOWER / "dual_old_widths_mask.safetensors",
                        PRESSURE / "mask.safetensors", GROUPED / "mask.safetensors"]
    for i, overlay, params in ((0, old_receipt, PARAMETERS), (1, low_receipt, FROZEN_LOWER),
                               (2, PRESSURE / "overlay/overlay.json", PARAMETERS),
                               (3, GROUPED / "overlay/overlay.json", PARAMETERS)):
        desc = read(overlay)
        if desc["mask_sha256"] != sha256(selection_inputs[i]) or archive["source_parameters"] - desc["saved_parameters"] != params:
            raise ValueError("An archived mask or original parameter count has changed")
    baseline = read(PUBLIC / "32b_q_ffn_gram_results.json")["result"]
    anchor = read(PUBLIC / "32b_ffn_diagonal_controls_holdout.json")["variants"]["dual_old_widths"]
    if (baseline["overlay_sha256"] != sha256(old_receipt) or anchor["overlay_sha256"] != sha256(low_receipt)
            or not anchor["holdout"]["all_cohorts_pass"]):
        raise ValueError("The authoritative quality comparison is missing")
    files = [Path(__file__), old_receipt, low_receipt, *selection_inputs, DEV / "freeze.json", HOLD / "freeze.json",
             SOURCE / "config.json", SOURCE / "source.json", SOURCE / "model.safetensors.index.json",
             PUBLIC / "32b_q_ffn_gram_results.json", PUBLIC / "32b_ffn_diagonal_controls_holdout.json",
             PROJECT / "scripts/score_olmo32b_ffn.py", Path("src/drydistill/eval_score.py")]
    for task in TASKS:
        files.extend(folder / "development" / f"{task}.jsonl" for folder in (GRAM, LOWER / "dual_old_widths"))
    physical = {"pins": {str(path): sha256(path) for path in files}, "original": archive,
                "gpu": 6, "resident_prefix_layers": SPLIT, "restored_per_full_layer": RESTORE,
                "tile": BLOCK, "parameters": PARAMETERS, "calibration_tokens": 0,
                "scope": "Restore the highest archived disagreement among 48 optional FFN channels in each full "
                         "layer, tie-break by original channel index. Move three 16-channel blocks into the same "
                         "quartet's sliding layers, balancing added blocks and then current deletions; only "
                         "channels both prior pressure variants removed are eligible. Retain all original Q/K, "
                         "the lower-tier deletion subset and total capacity within every quartet. One new model.",
                "scoring": "No CUDA device other than 6. CPU-offload all remaining layers; native BF16 operations "
                           "execute on CUDA6. First replicate archived same-budget Gram PG-19 on all original "
                           "windows under offload. Require identical IDs/counts and <=0.002% corpus relative "
                           "PPL difference, <=0.005 nat per token per document, then score the single new candidate. "
                           "Both original 95% upper limits must be <=+2% for independent holdout eligibility."}
    if lock.exists():
        if read(lock) != physical:
            raise ValueError("Frozen 32B protection protocol changed")
    else:
        save(lock, physical)
    old, lower, pressure, grouped = masks(selection_inputs)
    mask, moves = protected_mask(old, lower, pressure, grouped, cfg["layer_types"])
    return physical, mask, moves


@torch.inference_mode()
def export(plan, mask, moves):
    final = OUT / "overlay"
    desc = read(GRAM / "overlay/overlay.json")
    old = load_file(GRAM / "mask.safetensors")["remove"]
    if (final / "overlay.json").exists():
        if not load_file(OUT / "mask.safetensors")["remove"].equal(mask):
            raise ValueError("The existing derived physical mask differs")
        return
    pending = final.with_name("overlay.partial")
    pending.mkdir(exist_ok=True)
    file_to_names = {file: [name for name, dest in desc["replacement_index"].items() if dest == file]
                     for file in desc["sha256"]}
    with TensorShards(SOURCE, source_index(SOURCE)) as dense:
        for i, row in enumerate(mask):
            shard = f"layer-{i + 1:02d}.safetensors"
            previous = GRAM / "overlay" / shard
            if payload_digest(previous) != desc["sha256"][shard]:
                raise ValueError(f"The original same-budget shard changed: {shard}")
            output = pending / shard
            if output.exists():
                output.unlink()
            if old[i].equal(row):
                os.link(previous, output)
                continue
            with safe_open(previous, framework="pt", device="cpu") as f:
                members = {name: f.get_tensor(name) for name in file_to_names[shard] if ".mlp." not in name}
                keep = torch.where(~row)[0]
                for side in FFN_NAMES:
                    key = f"model.layers.{i}.mlp.{side}_proj.weight"
                    weight = dense.weight(key)
                    members[key] = weight.index_select(1 if side == "down" else 0, keep)
                    if key not in desc["replacement_index"]:
                        raise ValueError("The protected move must retain the known FFN overlay topology")
                save_file(members, output, metadata={"format": "pt"})
                with safe_open(output, framework="pt", device="cpu") as written:
                    for name, tensor in members.items():
                        bits = written.get_tensor(name).view(torch.int16)
                        if ".mlp." not in name and not bits.equal(f.get_tensor(name).view(torch.int16)):
                            raise ValueError(f"A frozen non-FFN tensor changed: {name}")
                        if not bits.equal(tensor.view(torch.int16)):
                            raise ValueError(f"The saved candidate tensor differs from the source slice: {name}")
            desc["sha256"][shard] = payload_digest(output)
            print("32B quartet physical layer", i + 1, flush=True)
    save_file({"remove": mask}, OUT / "mask.safetensors")
    desc.update(ffn_widths=(~mask).sum(1).tolist(), mask_sha256=sha256(OUT / "mask.safetensors"))
    save(pending / "overlay.json", desc)
    pending.rename(final)
    build = {"protocol_sha256": sha256(REPORT / "protocol.json"), "parameters": plan["parameters"],
             "overlay_sha256": sha256(final / "overlay.json"), "mask_sha256": desc["mask_sha256"],
             "restored_ffn": int((old & ~mask).sum()), "removed_ffn": int((mask & ~old).sum()),
             "physical_parameters_each_way": int((old & ~mask).sum()) * 3 * 5120, "quartets": moves}
    save(REPORT / "construction.json", build)


def model_and_tokenizer(overlay):
    model = load_variable_sharded(SOURCE, ["cuda:6", "cpu"], SPLIT, overlay)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Native 32B physical parameter count changed")
    return model, Tokenizer.from_file(str(SOURCE / "tokenizer.json"))


@torch.inference_mode()
def run(plan, stage):
    with LEASE.open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(6)
        free, total = torch.cuda.mem_get_info()
        if free < 45 * 2**30:
            raise RuntimeError(f"CUDA6 does not have the 45 GiB free required by the offload split: {free}")
        if stage == "parity":
            model, tokenizer = model_and_tokenizer(GRAM / "overlay")
            started = perf_counter()
            with olmo_layer_rope(model):
                batches = task_inputs(TASKS[PG], PG, tokenizer, PROTOCOL, PROTOCOL, None)
                actual = score_task(model, batches, PROTOCOL["logits_chunk"], True)
            rows = OUT / "same_gram_pg19_offload.jsonl"
            save(rows, actual, lines=True)
            path = GRAM / "development" / f"{PG}.jsonl"
            result = compare(path, rows)
            worst = max(abs(a["nll"] - b["nll"]) / a["tokens"] for a, b in zip(actual, read_jsonl(path), strict=True))
            passed = abs(result["ppl_ratio"] - 1) <= .00002 and worst <= .005
            save(REPORT / "offload_parity.json", result | {"max_abs_nll_per_token_by_document": worst,
                 "passed": passed, "sha256": sha256(rows), "seconds": perf_counter() - started,
                 "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "initial_free_bytes": free,
                 "gpu_total_bytes": total})
            print("offload parity", passed, result, worst, flush=True)
            return
        if not read(REPORT / "offload_parity.json")["passed"]:
            raise RuntimeError("The reused original 32B protocol did not pass offload parity")
        model, tokenizer = model_and_tokenizer(OUT / "overlay")
        score_args = argparse.Namespace(output=OUT, development=DEV, holdout=HOLD)
        with olmo_layer_rope(model):
            development = {task: (task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
                           for task, folder in TASKS.items()}
            dev = score_cohorts(model, tokenizer, score_args, plan["original"], "development", development)
            refs = {"gram": GRAM, "lower": LOWER / "dual_old_widths"}
            controls = {role: {task: compare(folder / "development" / f"{task}.jsonl",
                                             OUT / "development" / f"{task}.jsonl") for task in TASKS}
                        for role, folder in refs.items()}
            result = {"development": dev, "controls": controls, "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "holdout": None, "parameters": PARAMETERS, "protocol_sha256": sha256(REPORT / "protocol.json")}
            save(REPORT / "result.json", result)
            if dev["all_cohorts_pass"]:
                hold = {label: (prepare(spec, tokenizer), spec) for label, spec in plan["original"]["holdout"].items()}
                result["holdout"] = score_cohorts(model, tokenizer, score_args, plan["original"], "holdout", hold)
                save(REPORT / "result.json", result)
        del model
        gc.collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "export", "parity", "evaluate"))
    args = cli.parse_args()
    plan, mask, moves = freeze()
    print("32B quartet lock", sha256(REPORT / "protocol.json"), flush=True)
    if args.action == "export":
        export(plan, mask, moves)
    if args.action in ("parity", "evaluate"):
        run(plan, args.action)
