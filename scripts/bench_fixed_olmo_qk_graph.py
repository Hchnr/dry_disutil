"""Isolate Q/K graph replay while preserving native attention and KV caching."""

import argparse
import json
import os
import statistics
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_fixed_olmo_mask_graph import MASK, original_inputs, profile_native, request
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan

from drydistill.bpe_visibility import VisibleBPE
from drydistill.compact_projection_graph import CompactProjectionGraphs
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


ARMS = ("teacher_native", "student_native", "student_qk_graph")


@torch.inference_mode()
def run(device_name, output):
    path, original = MASK / "plan.json", MASK / "native_device_pairs.json"
    freeze = source_plan(path)
    if output.exists() or not freeze["models"]["ascii"]["files"]["model.safetensors"].startswith("c4282737f122"):
        raise ValueError("Expected the frozen student and a fresh report path")
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace != ":4096:8":
        raise ValueError("Set the deterministic CUDA workspace before importing the model")
    torch.use_deterministic_algorithms(True)
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    initial = gpu_snapshot(device)
    models, tokens, resident = {}, {}, {}
    for family, key in (("teacher", "teacher"), ("student", "ascii")):
        case = freeze["models"][key]
        folder = Path(case["path"])
        if any(file_hash(folder / name) != sha for name, sha in case["files"].items()):
            raise ValueError(f"Changed frozen weights or tokenizer: {family}")
        before = torch.cuda.memory_allocated(device)
        models[family] = load_checkpoint(folder, device)
        if sum(p.numel() for p in models[family].parameters()) != case["parameters"]:
            raise ValueError("Physical budget changed")
        resident[family] = torch.cuda.memory_allocated(device) - before
        tokens[family] = (VisibleBPE.from_pretrained(folder) if family == "student"
                          else Tokenizer.from_file(str(folder / "tokenizer.json")))
    prompts = original_inputs(freeze, json.loads(original.read_text()), tokens)
    source = {
        str(p): file_hash(p) for p in (Path(__file__), Path("src/drydistill/compact_projection_graph.py"),
                                     Path("src/drydistill/query_compact.py"), Path("src/drydistill/olmo_rope.py"),
                                     Path("scripts/bench_fixed_olmo_mask_graph.py"), Path("scripts/compression_nll.py"))
    }
    before = torch.cuda.memory_allocated(device)
    graphs = CompactProjectionGraphs(models["student"])
    graph_allocated = torch.cuda.memory_allocated(device) - before
    generator = torch.Generator(device=device).manual_seed(20261219)
    for replay in graphs.replays:
        hidden = torch.randn(replay.input.shape, generator=generator, device=device, dtype=replay.input.dtype)
        if not torch.equal(replay.forward(hidden), replay(hidden)):
            raise ValueError("Native and replayed Q/K projections differ for a test input")
    result = {"device": device_name, "initial_gpu": initial, "sources": source, "plan_sha256": file_hash(path),
              "original_timing_sha256": file_hash(original), "deterministic": True, "cublas_workspace_config": workspace,
              "resident_weights_bytes": resident, "extra_graph_allocated_bytes": graph_allocated,
              "projection_graph_count": len(graphs.replays), "requests": [], "profiles": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as contexts:
        for model in models.values():
            contexts.enter_context(olmo_layer_rope(model, enabled=True))
        for i, prompt in enumerate(prompts):
            cases = []
            for rep in range(5):
                split = (i + rep) % len(ARMS)
                order = ARMS[split:] + ARMS[:split]
                if i % 2:
                    order = order[::-1]
                data = {"order": order}
                for arm in order:
                    model = arm.split("_")[0]
                    optimization = graphs.active() if arm == "student_qk_graph" else nullcontext()
                    with optimization:
                        data[arm] = request(models[model], tokens[model], prompt, model, device)
                if rep:
                    cases.append(data)
            result["requests"].append({"locale": prompt["locale"], "document": prompt["document"],
                                       "sha256": prompt["sha256"], "pairs": cases})
            qk_matches = sum(row["student_native"]["ids"] == row["student_qk_graph"]["ids"] for row in cases)
            print(prompt["locale"], qk_matches, [statistics.median(x[a]["decode_wall_ms_per_step"] for x in cases) for a in ARMS], flush=True)
            dump(output, result)
        for original in prompts:
            x = original["locale"]
            result["profiles"][x + "_native_qk"] = profile_native(models["student"], original, "student", device)
            with graphs.active():
                result["profiles"][x + "_graph_qk"] = profile_native(models["student"], original, "student", device)
    rows = [q for sample in result["requests"] for q in sample["pairs"]]
    names = [k for k in rows[0]["teacher_native"] if k != "ids"]
    result["median"] = {a: {k: statistics.median(q[a][k] for q in rows) for k in names} for a in ARMS}
    result["relative"] = {
        f"student_qk_graph_vs_{b}": {k: statistics.median(100 * (q["student_qk_graph"][k] / q[b][k] - 1) for q in rows)
                                     for k in names if all(q[b][k] > 0 for q in rows)}
        for b in ("teacher_native", "student_native")
    }
    result["matched_greedy_sequences"] = sum(q["student_native"]["ids"] == q["student_qk_graph"]["ids"] for q in rows)
    result["final_gpu"] = gpu_snapshot(device)
    dump(output, result)
    if result["matched_greedy_sequences"] != len(rows):
        raise ValueError("Some native greedy outputs changed when Q/K entered the graph")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.device, args.output)
