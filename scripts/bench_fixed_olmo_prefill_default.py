"""Check prefill restoration against the same student under default CUDA settings."""

import argparse
import json
import os
import statistics
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_fixed_olmo_prefill import MASK, cases, exact_outputs, profile, time_request
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan

from drydistill.bpe_visibility import VisibleBPE
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


@torch.inference_mode()
def run(device_name, output):
    if output.exists() or torch.are_deterministic_algorithms_enabled() or os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise ValueError("Use a new artifact and ordinary CUDA settings")
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    lock = MASK / "plan.json"
    original = MASK / "native_device_pairs.json"
    plan = source_plan(lock)
    spec = plan["models"]["ascii"]
    folder = Path(spec["path"])
    if (not spec["files"]["model.safetensors"].startswith("c4282737f122")
            or any(file_hash(folder / name) != sha for name, sha in spec["files"].items())):
        raise ValueError("The fixed entity has changed")
    initial = gpu_snapshot(device)
    t = VisibleBPE.from_pretrained(folder)
    native = Tokenizer.from_file(str(Path(plan["models"]["teacher"]["path"]) / "tokenizer.json"))
    inputs = list(cases(plan, json.loads(original.read_text()), {"student": t, "teacher": native}, (1,)))
    model = load_checkpoint(folder, device)
    if sum(w.numel() for w in model.parameters()) != spec["parameters"]:
        raise ValueError("Incorrect physical budget")
    optimized = CompactPrefillRows(model)
    result = {"model_sha256": spec["files"]["model.safetensors"], "device": device_name, "initial_gpu": initial,
              "plan_sha256": file_hash(lock), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "requests": [],
              "sources": {str(p): file_hash(Path(p)) for p in (Path(__file__), "scripts/bench_fixed_olmo_prefill.py",
                                                               "src/drydistill/compact_projection_prefill.py")}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with olmo_layer_rope(model, enabled=True):
        for i, item in enumerate(inputs):
            exact = exact_outputs(model, optimized, item, device)
            records = []
            for step in range(8):
                order = ("original", "restore") if (step + i) % 2 == 0 else ("restore", "original")
                pair = {"order": order}
                for name in order:
                    with optimized.active() if name == "restore" else nullcontext():
                        pair[name] = time_request(model, t, item, "student", device)
                if step >= 2:
                    records.append(pair)
            fields = ("prefill_cuda_ms", "first_token_wall_ms")
            ratios = {f: statistics.median(100 * (p["restore"][f] / p["original"][f] - 1) for p in records)
                      for f in fields}
            profiles = {"original": profile(model, item, device, "student")}
            with optimized.active():
                profiles["restore"] = profile(model, item, device, "student")
            row = {**{k: v for k, v in item.items() if k not in ("ids", "text")}, "exact": exact,
                   "prompt_tokens": len(item["ids"]["student"]) + 1,
                   "paired": records, "profiles": profiles, "paired_restore_vs_original_percent": ratios,
                   "medians": {name: {f: statistics.median(p[name][f] for p in records) for f in fields}
                               for name in ("original", "restore")}}
            result["requests"].append(row)
            dump(output, result)
            print(item["locale"], item["byte_limit"], exact["native_prefill_logits_bitwise"], ratios, flush=True)
    result["final_gpu"] = gpu_snapshot(device)
    dump(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.device, args.output)
