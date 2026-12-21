"""Pair both compact Q/K fast paths with the same original generation entry."""

import argparse
import json
import os
import statistics
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
from bench_fixed_olmo_mask_graph import MASK, request
from bench_fixed_olmo_prefill import cases, input_tensor
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ARMS = ("teacher_native", "student_native", "student_decode_graph", "student_combined")
STEPS = {512: 32, 2048: 128}
MEASURES = ("first_token_request_ms", "decode_wall_ms_per_step", "complete_request_ms")


def check_generate(model, runtime, item, device):
    ids = input_tensor(model, item["ids"]["student"], 1, device)
    masks = torch.ones_like(ids)
    recorded = []
    for scope in (nullcontext(), runtime.active(), nullcontext()):
        with scope:
            logits = model(ids, use_cache=True, logits_to_keep=1).logits
            seq = model.generate(input_ids=ids, attention_mask=masks, pad_token_id=model.config.eos_token_id,
                                 do_sample=False, max_new_tokens=8)
        recorded.append((logits, seq[:, ids.shape[1]:].tolist()))
    if not all(torch.equal(r[0], recorded[0][0]) and r[1] == recorded[0][1] for r in recorded):
        raise ValueError("The combined native generate changed the initial logits or later IDs")
    return [r[1] for r in recorded]


@torch.inference_mode()
def run(device, destination):
    if destination.exists() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Set a deterministic workspace and select a fresh result path")
    device = torch.device(device)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    plan_path, previous_path = MASK / "plan.json", MASK / "native_device_pairs.json"
    plan = source_plan(plan_path)
    previous = json.loads(previous_path.read_text())
    if previous["plan_sha256"] != file_hash(plan_path):
        raise ValueError("The certified benchmark provenance changed")
    models, tokenizers = {}, {}
    result = {"device": str(device), "start_gpu": gpu_snapshot(device), "plan_sha256": file_hash(plan_path),
              "script_sha256": file_hash(Path(__file__)), "source_sha256": {},
              "weights_bytes": {}, "cases": []}
    for f in ("src/drydistill/compact_projection_runtime.py", "src/drydistill/compact_projection_graph.py",
              "src/drydistill/compact_projection_prefill.py", "scripts/bench_fixed_olmo_mask_graph.py",
              "scripts/bench_fixed_olmo_prefill.py"):
        result["source_sha256"][f] = file_hash(Path(f))
    for role, key in (("teacher", "teacher"), ("student", "ascii")):
        entry = plan["models"][key]
        folder = Path(entry["path"])
        if any(file_hash(folder / f) != digest for f, digest in entry["files"].items()):
            raise ValueError(f"The frozen {role} checkpoint changed")
        before = torch.cuda.memory_allocated(device)
        models[role] = load_checkpoint(folder, device)
        if sum(p.numel() for p in models[role].parameters()) != entry["parameters"]:
            raise ValueError("The physical budget changed")
        result["weights_bytes"][role] = torch.cuda.memory_allocated(device) - before
        tokenizers[role] = (VisibleBPE.from_pretrained(folder) if role == "student"
                            else Tokenizer.from_file(str(folder / "tokenizer.json")))
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize(device)
    before, start = torch.cuda.memory_allocated(device), time.perf_counter()
    runtime = CompactProjectionRuntime(models["student"])
    torch.cuda.synchronize(device)
    result["setup"] = {"wall_ms": 1000 * (time.perf_counter() - start),
                       "allocated_addition_bytes": torch.cuda.memory_allocated(device) - before}
    scopes = {"student_decode_graph": runtime.decoder.active, "student_combined": runtime.active}
    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(olmo_layer_rope(model, enabled=True))
        for i, item in enumerate(cases(plan, previous, tokenizers, (1,))):
            proof = check_generate(models["student"], runtime, item, device)
            calls = []
            steps = STEPS[item["byte_limit"]]
            for turn in range(4):
                offset = (turn + i) % len(ARMS)
                order = ARMS[offset:] + ARMS[:offset]
                entries = {}
                for arm in order:
                    role = arm.split("_")[0]
                    with scopes.get(arm, nullcontext)():
                        timing = request(models[role], tokenizers[role], item, role, device, steps=steps)
                    timing["complete_request_ms"] = timing["first_token_request_ms"] + steps * timing["decode_and_seed_wall_ms_per_step"]
                    entries[arm] = timing
                if turn:
                    calls.append({"order": order, "measurements": entries})
            matches = {arm: sum(x["measurements"][arm]["ids"] == x["measurements"]["student_native"]["ids"]
                                for x in calls) for arm in ARMS[2:]}
            if min(matches.values()) != len(calls):
                raise ValueError("A graph-enabled path diverged from native greedy output")
            medians = {arm: {k: statistics.median(x["measurements"][arm][k] for x in calls)
                             for k in MEASURES} for arm in ARMS}
            relative = {ref: {k: statistics.median(100 * (x["measurements"]["student_combined"][k] /
                                                          x["measurements"][ref][k] - 1) for x in calls)
                              for k in MEASURES} for ref in ARMS[:-1]}
            result["cases"].append({"locale": item["locale"], "utf8_bytes": item["utf8_bytes"],
                                    "sha256": item["sha256"], "steps": steps,
                                    "token_counts": {r: len(ids) + 1 for r, ids in item["ids"].items()},
                                    "requests": calls, "api_greedy_proof": proof, "matches": matches,
                                    "medians": medians, "combined_relative_percent": relative})
            dump(destination, result)
            print(item["locale"], item["utf8_bytes"], steps, matches, relative["student_native"], flush=True)
    result["end_gpu"] = gpu_snapshot(device)
    dump(destination, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.device, args.output)
