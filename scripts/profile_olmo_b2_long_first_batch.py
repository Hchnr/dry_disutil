"""Attribute fixed OLMo B2x1280 first-token time under symmetric native graphs."""

import argparse
import fcntl
import itertools
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.nn.functional as F

import confirm_olmo_b2_rms_long_requests as long
from bench_olmo_b2_prefill_short_terms import bitwise
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_prefill_short_terms import _square_prefill_inputs
from drydistill.olmo3_b2_rms_scalar_write import (
    CompactOlmo3RMSScalarWritePairs,
    _energy_and_squares,
    _variance_restore,
)
from drydistill.olmo3_b2_shared_prefix_storage import CapturedOlmo3B2AttachedPrefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.qwen_vocab_subspace_runtime import without_eos
from profile_olmo2_compact_decode import Spans

ROOT = long.ROOT.parent / "matched_b2_long_first_batch_profile"
LOCK = ROOT / "protocol.json"
anchor = long.earlier.anchor
ARM_NAMES = ("teacher_clean", "teacher_marked", "student_clean", "student_marked")
LAYERS = (0, 15, 31)


def freeze():
    parent = long.freeze()
    source_list = (Path(__file__), long.LOCK, Path(long.__file__),
                   Path("src/drydistill/olmo3_b2_shared_prefix_storage.py"),
                   Path("src/drydistill/olmo3_b2_rms_scalar_write.py"),
                   Path("scripts/profile_olmo2_compact_decode.py"))
    pins = parent["sources_sha256"] | {str(p): sha256(p) for p in source_list}
    orders = list(itertools.permutations(ARM_NAMES))
    random.Random(202612191812).shuffle(orders)
    protocol = {"pins": pins, "parent_sha256": sha256(long.LOCK),
                "cases": parent["cases"], "models": parent["models"], "readiness": parent["readiness"],
                "policy": parent["policy"], "precision": parent["precision"],
                "delivery": parent["delivery"], "orders": [list(x) for x in orders],
                "local_layers": list(LAYERS), "local_rounds": 16, "local_graph_repeats": 4,
                "scope": "Run the two existing fixed 1280-token B2 batches for mechanism diagnosis. "
                         "Symmetric CUDA-external timing nodes span Q/K, remaining attention, FFN, and readout. "
                         "Compare each marked graph with uninstrumented same-weight native graph and eager "
                         "on fixed and free BF16 logits, delivered IDs, and effective KV bytes. "
                         "Whole-first-batch latency comes from clean roles. "
                         "Isolated Q/K analyses keep native arithmetic and time an instrumented graph for "
                         "actual layer activations, and compare their outputs to registered Q/K. "
                         "Instrumentation may affect scheduling. Blocks on unqualified GPU load are descriptive."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        if long.current.prior.read(LOCK) != protocol:
            raise ValueError("First-batch profile protocol changed")
    else:
        save(LOCK, protocol)
    return protocol


class MarkedPrefill(CapturedOlmo3B2AttachedPrefill):
    """Only the symmetric prefill graph receives CUDA timing nodes."""

    def __init__(self, model, example, run_scope, seeds):
        self.marks = {}

        def stamp(name, module):
            def hook(*_):
                if name not in self.marks:
                    self.marks[name] = torch.cuda.Event(enable_timing=True, external=True)
                self.marks[name].record()

            return module.register_forward_pre_hook(hook)

        @contextmanager
        def marked_scope():
            with ExitStack() as scope:
                for i, layer in enumerate(model.model.layers):
                    points = (("q", layer.self_attn.q_proj), ("v", layer.self_attn.v_proj), ("mlp", layer.mlp))
                    for name, module in points:
                        scope.callback(stamp((i, name), module).remove)
                scope.callback(stamp("begin", model).remove)
                scope.callback(stamp("final_norm", model.model.norm).remove)
                scope.callback(stamp("head", model.lm_head).remove)
                scope.enter_context(run_scope())
                yield

        super().__init__(model, example, marked_scope, seeds)

    def durations(self, graph_finish):
        def span(a, b):
            return self.marks[a].elapsed_time(self.marks[b])

        count = len(self.model.model.layers)
        layers = []
        for i in range(count):
            following = (i + 1, "q") if i + 1 < count else "final_norm"
            layers.append({"qk": span((i, "q"), (i, "v")),
                           "attention_rest": span((i, "v"), (i, "mlp")),
                           "ffn_and_residual": span((i, "mlp"), following)})
        total = {k: sum(row[k] for row in layers) for k in layers[0]}
        total["before_layer_0"] = span("begin", (0, "q"))
        total["final_norm"] = span("final_norm", "head")
        total["head_to_return"] = self.marks["head"].elapsed_time(graph_finish)
        return total, layers


@contextmanager
def scope_for(weight, graph):
    with graph.compact.active() if hasattr(graph, "compact") else ExitStack():
        weight.install(True)
        yield


def hidden_states(graph, cpu):
    values = {}
    model = graph.model

    def hook(layer):
        def keep(_, args):
            values[layer] = args[0].detach()
        return keep

    with ExitStack() as hooks:
        for i in LAYERS:
            module = model.model.layers[i].self_attn.q_proj
            hooks.callback(module.register_forward_pre_hook(hook(i)).remove)
        hooks.enter_context(scope_for(graph.w, graph))
        model(input_ids=long.old.prior.common.upload(cpu, model.device), use_cache=False, logits_to_keep=1)
    if set(values) != set(LAYERS):
        raise ValueError("Could not capture all required activation shapes")
    return values


def compact_ops(hidden, pair, spans):
    thin = []
    for name, weight in zip(("q_gemm", "k_gemm"), pair.weights, strict=True):
        with spans.mark(name):
            thin.append(F.linear(hidden, weight))
    strides = [t.shape[-1] for t in thin]
    block, rank = 512, 8
    rows = hidden.shape[0] * hidden.shape[1]
    grid = 2, rows * pair.width // block
    with spans.mark("squared_input_and_rank_prepare"):
        square = torch.empty_like(hidden, dtype=torch.float32)
        scratch = tuple(hidden.new_empty((*hidden.shape[:2], rank), dtype=torch.float32) for _ in pair.modules)
        _square_prefill_inputs[(rows, pair.input_width // block)](
            hidden, *thin, *strides, *pair.active, square, *scratch, pair.input_width, block, rank,
            enable_fp_fusion=False,
        )
    with spans.mark("rank_sums"):
        ranks = [s.sum(-1) for s in scratch]
    with spans.mark("diagonal_gemv"):
        diagonal = [square @ d for d in pair.diagonal]
    with spans.mark("squared_restore"):
        energy = tuple(hidden.new_empty(hidden.shape[:2]) for _ in pair.modules)
        squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in pair.modules)
        _energy_and_squares[grid](
            *thin, *pair.inverse, *ranks, *diagonal, *energy, *squares, *strides, *pair.slots,
            pair.width, block, enable_fp_fusion=False,
        )
    with spans.mark("rms_means"):
        means = tuple(s.mean(-1, keepdim=True) for s in squares)
    with spans.mark("normalized_restore"):
        out = tuple(torch.empty_like(hidden) for _ in pair.modules)
        _variance_restore[grid](
            *thin, *pair.inverse, *energy, *means, *pair.gain, *out, *strides, *pair.slots,
            pair.width, block, *pair.eps, enable_fp_fusion=False,
        )
    return out


def dense_ops(hidden, module, spans):
    values = []
    for label, linear, norm in (("q", module.q_proj, module.q_norm), ("k", module.k_proj, module.k_norm)):
        with spans.mark(f"{label}_gemm"):
            value = linear(hidden)
        with spans.mark(f"{label}_rms"):
            values.append(norm(value))
    return values


def local_graph(hidden, run, expected):
    side = torch.cuda.Stream(device=hidden.device)
    caller = torch.cuda.current_stream(hidden.device)
    side.wait_stream(caller)
    spans = Spans(hidden.device)
    with torch.cuda.stream(side):
        run(hidden, spans)
    caller.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        actual = run(hidden, spans)
    graph.replay()
    torch.cuda.synchronize(hidden.device)
    difference = [bitwise(a, b) for a, b in zip(actual, expected, strict=True)]
    return graph, spans, difference


def local_profile(graphs, cpu, plan):
    teacher, student = (graphs[f"{name}_clean"] for name in ("teacher", "student"))
    teacher_hidden, student_hidden = [hidden_states(g, cpu) for g in (teacher, student)]
    out = []
    for i in LAYERS:
        t, s = teacher_hidden[i], student_hidden[i]
        dense = teacher.model.model.layers[i].self_attn
        compact = student.compact.pairs[i]
        expected = (dense.q_norm(dense.q_proj(t)), dense.k_norm(dense.k_proj(t)))
        graphs_spans_diff = {
            "teacher": local_graph(t, lambda h, marks: dense_ops(h, dense, marks), expected),
            "student": local_graph(s, lambda h, marks: compact_ops(h, compact, marks), compact.normalized(s)),
        }
        if any(any(row[2]) for row in graphs_spans_diff.values()):
            raise ValueError("Isolated marked projections changed Q/K bits")
        measurements = []
        order = ("teacher", "student")
        for repeat in range(plan["local_rounds"]):
            times = {}
            for name in order if repeat % 2 == 0 else order[::-1]:
                graph, marks, _ = graphs_spans_diff[name]
                for _ in range(plan["local_graph_repeats"]):
                    graph.replay()
                torch.cuda.synchronize(t.device)
                times[name] = marks.durations()
            measurements.append(times)
        out.append({"layer_one_based": i + 1,
                    "thin_output_widths": [int(x.shape[0]) for x in compact.weights],
                    "different_bf16": {k: v[2] for k, v in graphs_spans_diff.items()},
                    "operations_median_ms": {name: {k: median(row[name][k] for row in measurements)
                                                   for k in measurements[0][name]} for name in order},
                    "measurements": measurements})
    return out


def profile_first(graphs, cpu, expected, orders):
    rows = []
    device = graphs[ARM_NAMES[0]].model.device
    for order in orders:
        row = {"order": order, "arms": {}}
        for name in order:
            graph = graphs[name]
            a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            a.record()
            result = graph.prefill(cpu)
            b.record()
            ids = without_eos(result.logits, graph.model.config.eos_token_id)
            c.record()
            if ids.flatten().tolist() != expected[name]:
                raise ValueError("First-ID timing changed native delivery")
            c.synchronize()
            item = {"first_id_cuda_ms": a.elapsed_time(c)}
            if name.endswith("_marked"):
                item["phase_ms"], item["layers_ms"] = graph.prefill_graph.durations(b)
            row["arms"][name] = item
        rows.append(row)
    return rows


@torch.inference_mode()
def run(plan, case_name, index):
    out = ROOT / f"{case_name}_gpu{index}"
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease_path.open("r+") as lease, patch.object(long.old, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        with patch.object(long.old, "LOCK", LOCK):
            readiness = long.old.readiness(out / "readiness.json", plan["readiness"])
        if readiness["minimum_free_mib"] < plan["readiness"]["minimum_free_mib"]:
            raise RuntimeError("Insufficient same-card free capacity")
        if any(r["name"] != "NVIDIA H100 80GB HBM3" for r in readiness["samples"]):
            raise ValueError("Unexpected device class")
        print("source validation", len(long.old.validate(long.old.freeze())["verified_model_files"]), flush=True)
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        weights = dict(zip(("teacher", "student"),
                           [long.current.Weight(r, plan["models"][r], device) for r in long.old.ROLES], strict=True))
        case = plan["cases"][case_name]
        cpu, suffix = long.current.tensor_inputs(case, 2, device)
        mirror = cpu.flip(0).contiguous().pin_memory()
        evidence = {name: {} for name in ARM_NAMES}
        with ExitStack() as scopes:
            for weight in weights.values():
                scopes.enter_context(olmo_layer_rope(weight.model))
            graphs = {}
            for name in ARM_NAMES:
                role, variant = name.split("_")
                with ExitStack() as builder:
                    builder.enter_context(patch.object(anchor, "CompactOlmo3B2Pairs", CompactOlmo3RMSScalarWritePairs))
                    if variant == "marked":
                        builder.enter_context(patch.object(anchor, "CapturedOlmo3B2AttachedPrefill", MarkedPrefill))
                    graphs[name] = anchor.HandoffGraph(weights[role], cpu, mirror, plan["policy"], attached=True)
                print("captured", name, flush=True)
            states = (("forced", cpu, suffix), ("free", cpu, None))
            for role, w in weights.items():
                for name, tokens, fixed in states:
                    w.install(False)
                    native = long.old.prior.native_trace(w.model, long.old.prior.common.upload(tokens, device), fixed)
                    w.install(True)
                    for variant in ("clean", "marked"):
                        name_arm = f"{role}_{variant}"
                        g = graphs[name_arm]
                        evidence[name_arm][name] = anchor.parity_trace(native, anchor.trace(w.model, g.prefill, g.decode, tokens, fixed))
            passed = all(long.current.proof_ok(v, 2, case["length"]) for arm in evidence.values() for v in arm.values())
            report = {"protocol_sha256": sha256(LOCK), "cohort": case_name, "gpu_index": index,
                      "readiness_qualified": readiness["eligible"], "bitwise_gate": passed, "precision": evidence,
                      "capture": {name: graph.creation for name, graph in graphs.items()}}
            save(out / "result.json", report)
            print("bitwise", passed, flush=True)
            if not passed:
                return
            expected = {name: v["forced"]["old_ids"][:2] for name, v in evidence.items()}
            with long.process_samples(index, out / "nvml_process_samples.jsonl"):
                staged = profile_first(graphs, cpu, expected, plan["orders"])
                report["first_batch_rounds"] = staged
                for name in ARM_NAMES:
                    items = [r["arms"][name] for r in staged]
                    print("first batch", name, median(r["first_id_cuda_ms"] for r in items),
                          {k: median(r["phase_ms"][k] for r in items) for k in items[0].get("phase_ms", {})}, flush=True)
                save(out / "result.json", report)
                report["local_projections"] = local_profile(graphs, cpu, plan)
            report["nvml_sha256"] = sha256(out / "nvml_process_samples.jsonl")
            save(out / "result.json", report)
            print("local", [(r["layer_one_based"], r["operations_median_ms"]) for r in report["local_projections"]], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    cli.add_argument("--device", choices=(3, 5, 6), type=int, default=3)
    args = cli.parse_args()
    lock = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(lock, args.cohort, args.device)
