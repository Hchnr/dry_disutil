"""Benchmark one shared graph for each attention layer's compact Q and K projections."""

import argparse
import json
import os
import statistics
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import torch
from bench_fixed_olmo_mask_graph import MASK, original_inputs, request
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.compact_projection_graph import CompactProjectionGraphs
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import CompactProjection
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ARMS = ("teacher_native", "student_native", "student_qk_graph", "student_pair_graph")


class QKPair:
    @torch.inference_mode()
    def __init__(self, query, key, stream):
        if query.weight.device != key.weight.device or query.weight.dtype != key.weight.dtype:
            raise ValueError("Q and K must share a device and dtype")
        if query.weight.shape[1] != key.weight.shape[1]:
            raise ValueError("Q and K must have the same input width")
        self.query, self.key = query, key
        self.query_eager, self.key_eager = query.forward, key.forward
        self.pending = None
        self.input = query.weight.new_zeros((1, 1, query.weight.shape[1]))
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self.query_eager(self.input)
            self.key_eager(self.input)
        with torch.cuda.graph(self.graph, stream=stream):
            self.q = self.query_eager(self.input)
            self.k = self.key_eager(self.input)

    def project_query(self, hidden):
        self.pending = None
        if (hidden.shape != self.input.shape or hidden.device != self.input.device
                or hidden.dtype != self.input.dtype or not hidden.is_contiguous()):
            return self.query_eager(hidden)
        self.input.copy_(hidden)
        self.graph.replay()
        self.pending = hidden
        return self.q

    def project_key(self, hidden):
        source, self.pending = self.pending, None
        return self.k if hidden is source else self.key_eager(hidden)


class PairedProjectionGraphs:
    """Capture Q and K together for an otherwise ordinary single-stream forward."""

    def __init__(self, model):
        if model.training or model.device.type != "cuda":
            raise ValueError("The paired graph requires an evaluation CUDA model")
        self.device = model.device
        self.caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(self.caller)
        modules = [(b.self_attn.q_proj, b.self_attn.k_proj) for b in model.model.layers]
        self.pairs = [QKPair(q, k, stream) for q, k in modules
                      if isinstance(q, CompactProjection) and isinstance(k, CompactProjection)]
        self.caller.wait_stream(stream)
        if not self.pairs:
            raise ValueError("No compact Q/K projection pair was found")
        self.running = False

    @contextmanager
    def active(self):
        if self.running or torch.cuda.current_stream(self.device) != self.caller:
            raise ValueError("The paired context is single-stream and cannot be nested")
        self.running = True
        try:
            for pair in self.pairs:
                pair.query.forward = pair.project_query
                pair.key.forward = pair.project_key
            yield
        finally:
            for pair in self.pairs:
                pair.query.forward = pair.query_eager
                pair.key.forward = pair.key_eager
                pair.pending = None
            self.running = False


def setup(kind, model):
    torch.cuda.synchronize(model.device)
    allocated = torch.cuda.memory_allocated(model.device)
    start = time.perf_counter()
    graphs = kind(model)
    torch.cuda.synchronize(model.device)
    return graphs, {"capture_wall_ms": (time.perf_counter() - start) * 1000,
                    "additional_allocated_bytes": torch.cuda.memory_allocated(model.device) - allocated}


@torch.inference_mode()
def run(device_name, output):
    if output.exists() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Use a fresh output and deterministic CUDA workspace")
    torch.use_deterministic_algorithms(True)
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    timing = MASK / "native_device_pairs.json"
    lock = MASK / "plan.json"
    frozen = source_plan(lock)
    originals = json.loads(timing.read_text())
    if not frozen["models"]["ascii"]["files"]["model.safetensors"].startswith("c4282737f122"):
        raise ValueError("The speed test requires the same accepted 7.397% student")
    models, tokens = {}, {}
    report = {"device": device_name, "freeze_sha256": file_hash(lock), "script_sha256": file_hash(Path(__file__)),
              "benchmark_sha256": file_hash(Path("scripts/bench_fixed_olmo_mask_graph.py")),
              "single_projection_sha256": file_hash(Path("src/drydistill/compact_projection_graph.py")),
              "device_before": gpu_snapshot(device), "requests": [], "steps": 128}
    for kind, name in (("teacher", "teacher"), ("student", "ascii")):
        cfg = frozen["models"][name]
        folder = Path(cfg["path"])
        if any(file_hash(folder / f) != h for f, h in cfg["files"].items()):
            raise ValueError("The original teacher or compact student changed")
        models[kind] = load_checkpoint(folder, device)
        if cfg["parameters"] != sum(p.numel() for p in models[kind].parameters()):
            raise ValueError("The physical parameter count changed")
        tokens[kind] = VisibleBPE.from_pretrained(folder) if kind == "student" else Tokenizer.from_file(str(folder / "tokenizer.json"))
    single, one_cost = setup(CompactProjectionGraphs, models["student"])
    paired, pair_cost = setup(PairedProjectionGraphs, models["student"])
    report["capture"] = {"single": one_cost, "paired": pair_cost, "paired_projection_graphs": len(paired.pairs)}
    generator = torch.Generator(device=device).manual_seed(20261219)
    for pair in paired.pairs:
        hidden = torch.randn(pair.input.shape, device=device, dtype=pair.input.dtype, generator=generator)
        if not torch.equal(pair.query_eager(hidden), pair.project_query(hidden)):
            raise ValueError("A paired query graph changed the BF16 result")
        if not torch.equal(pair.key_eager(hidden), pair.project_key(hidden)):
            raise ValueError("A paired key graph changed the BF16 result")
        if not torch.equal(pair.key_eager(hidden), pair.project_key(hidden)):
            raise ValueError("An isolated call must fall back to the eager key projection")
    inputs = [x for x in original_inputs(frozen, originals, tokens) if x["locale"] in {"en", "ja"}]
    graph = {"student_qk_graph": single, "student_pair_graph": paired}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as active:
        for model in models.values():
            active.enter_context(olmo_layer_rope(model, enabled=True))
        for i, example in enumerate(inputs):
            for trial in range(5):
                rotate = (trial + i) % len(ARMS)
                order = ARMS[rotate:] + ARMS[:rotate]
                requests = {}
                for arm in order:
                    kind = arm.split("_")[0]
                    with graph[arm].active() if arm in graph else nullcontext():
                        requests[arm] = request(models[kind], tokens[kind], example, kind, device, steps=128)
                if trial:
                    equivalent = {arm: requests[arm]["ids"] == requests["student_native"]["ids"] for arm in graph}
                    report["requests"].append({"locale": example["locale"], "content_sha256": example["sha256"],
                                               "order": order, "equivalent": equivalent, "results": requests})
                    dump(output, report)
    report["device_after"] = gpu_snapshot(device)
    report["equivalence"] = {arm: sum(r["equivalent"][arm] for r in report["requests"]) for arm in graph}
    report["relative_paired_median_percent"] = {
        arm: {ref: {metric: statistics.median(100 * (r["results"][arm][metric] / r["results"][ref][metric] - 1)
                                              for r in report["requests"])
                    for metric in ("decode_wall_ms_per_step", "first_token_request_ms")}
              for ref in ARMS if ref != arm} for arm in graph
    }
    dump(output, report)
    print(report["equivalence"], report["relative_paired_median_percent"], flush=True)
    if report["equivalence"]["student_pair_graph"] != len(report["requests"]):
        raise ValueError("The paired graph differed from matching ordinary greedy decoding")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:5")
    cli.add_argument("--output", required=True, type=Path)
    config = cli.parse_args()
    run(config.device, config.output)
