"""Exact, equal-graph attribution of FFN128 B2 prefill time on real requests."""

import argparse
import gc
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from bench_olmo2_decode_fusion import bitwise
from bench_olmo_bpe_native import gpu_snapshot
from profile_olmo2_compact_decode import Spans

from drydistill.compact_olmo3_b2 import CompactOlmo3B2Pairs, Olmo3B2Decoder
from drydistill.compact_olmo3_prefill_norm import _paired_prefill_squares, _paired_prefill_write
from drydistill.olmo3_b2_buffered import BufferedB2Decode, FixedFlashB2Prefill
from scripts import bench_fused_qk_ffn_compact_norm as loader
from scripts import bench_fused_qk_ffn_native as base
from scripts import confirm_olmo3_b2_chunked as prior
from scripts import profile_fused_qk_ffn_k_alignment as kernels
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = prior.ROOT.parent/"math_delta_path_ffn128_b2_first_token"
LOCK,OUT = ROOT/"protocol.json",ROOT/"result.json"
PRIOR_SHA = "604fc20b085a16ab6b2b29dd900d564e637459fb04a0fe64bd05311b97a92ec7"
ROLES = ("dense","ffn128")
LOCAL = (0,15,31)
ARMS = ("dense","ffn128","dense_profile","ffn128_profile")
ROTATIONS = [ARMS[i:] + ARMS[:i] for i in range(len(ARMS))]
FIRST_ORDERS = tuple(o for initial in ROTATIONS for o in (initial,initial[::-1])) * 3
LOCAL_REPS = 8


def freeze():
    parent,inputs = prior.freeze()
    verify(prior.OUT,PRIOR_SHA)
    old = read_json(prior.OUT)
    if old["protocol_sha256"] != sha(prior.LOCK) or not old["native_gate"] or not old["chunk_exact_both"]:
        raise ValueError("Expected the fully archived same-weight B2 timing and parity")
    files = [Path(__file__), prior.LOCK, prior.OUT, Path("src/drydistill/olmo3_b2_buffered.py"),
             Path("src/drydistill/compact_olmo3_b2.py"), Path("src/drydistill/olmo_decode.py"),
             Path("scripts/profile_olmo2_compact_decode.py"), Path(kernels.__file__)]
    lock = base.seal(LOCK,{
        "source_sha256":{str(p):sha(p) for p in files},"checkpoints":parent["checkpoints"],
        "cases":parent["cases"],"batch":2,"decode_steps":64,"context_cache":parent["context_cache"],
        "timing_orders":[list(o) for o in FIRST_ORDERS],"local_layers_one_based":[i+1 for i in LOCAL],
        "local_replays":LOCAL_REPS,
        "whole_graph":"The same fixed-shape direct Flash forward for both physical models, with equal external "
                      "CUDA events just before each Q, V and FFN, before final norm and around the whole graph. "
                      "Repeat clean and instrumented TTFT in balanced same-round order. Attribution applies to "
                      "instrumented CUDA event spans, not a derived uninstrumented isolated kernel time.",
        "local":"On each actual model's layer1/16/32 hidden state, time original BF16 Q and K GEMMs, native "
                "or paired RMS, and compact repair/restore. Compare K original against one transposed "
                "destination layout, including its contiguous copy. Audit CUDA dispatch at layer16.",
        "precision":"Require both models' measured clean and instrumented graphs to match eager-prefill decoding "
                    "on all fixed BF16 vocab vectors, true free greedy IDs, and populated prefix and decoded KV "
                    "bytes. Compare the transposed raw BF16 K outputs on all six states before considering deployment.",
        "delivery":"First ID per row synchronized to host, unchanged existing buffered single-step decode "
                   "for the strict proof. This run diagnoses first token and does not retest chunk sizes.",
    })
    return lock, inputs


class MarkedPrefill(FixedFlashB2Prefill):
    """Apply symmetric graph-external timestamps without changing the forward."""

    def __init__(self, decoder, length, runtime):
        self.events = {}

        def hook(name):
            return lambda *_: self.mark(name)

        def scope():
            stack = ExitStack()
            try:
                model = decoder.model
                for i,layer in enumerate(model.model.layers):
                    for name,module in (("q",layer.self_attn.q_proj),("v",layer.self_attn.v_proj),("ffn",layer.mlp)):
                        stack.callback(module.register_forward_pre_hook(hook((i,name))).remove)
                stack.callback(model.model.norm.register_forward_pre_hook(hook("final")).remove)
                stack.enter_context(runtime())
            except BaseException:
                stack.close()
                raise
            return stack

        super().__init__(decoder, length, scope)

    def mark(self, key):
        if key not in self.events:
            self.events[key] = torch.cuda.Event(enable_timing=True, external=True)
        self.events[key].record()

    def _prefill(self):
        self.mark("begin")
        values=super()._prefill()
        self.mark("end")
        return values

    def phases(self):
        def span(a,b):
            return self.events[a].elapsed_time(self.events[b])
        k=32
        detail = []
        for i in range(k):
            last = "final" if i==k-1 else (i+1,"q")
            detail.append({"qk":span((i,"q"),(i,"v")), "attention_rest":span((i,"v"),(i,"ffn")),
                           "ffn":span((i,"ffn"),last)})
        phases = {name:sum(row[name] for row in detail) for name in detail[0]}
        phases["embed_rope"] = span("begin",(0,"q"))
        phases["readout"] = span("final","end")
        phases["graph_body"] = span("begin","end")
        return phases, detail


def during_capture(call, device):
    parent = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(parent)
    with torch.cuda.stream(side):
        for _ in range(2):
            call()
    parent.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        out = call()
    return graph, out


def hidden_inputs(decoder, scope, prefixes):
    values = {}

    def layer_hook(index):
        def save(_module, args):
            values[index] = args[0].clone()
        return save

    with ExitStack() as stack:
        for i in LOCAL:
            q = decoder.model.model.layers[i].self_attn.q_proj
            stack.callback(q.register_forward_pre_hook(layer_hook(i)).remove)
        stack.enter_context(scope())
        decoder.prefill(prefixes, range(2))
    return values


def dense_projection(h, a, s):
    with s.mark("q_gemm"):
        q = a.q_proj(h)
    with s.mark("q_rms"):
        q = a.q_norm(q)
    with s.mark("k_gemm"):
        k = a.k_proj(h)
    with s.mark("k_rms"):
        k = a.k_norm(k)
    return q, k


def compact_projection(h, p, s):
    with s.mark("q_gemm"):
        q = F.linear(h, p.weights[0])
    with s.mark("k_gemm"):
        k = F.linear(h, p.weights[1])
    thin = q, k
    strides = tuple(x.shape[-1] for x in thin)
    with s.mark("hidden_square"):
        x = h.float().square()
    with s.mark("low_rank"):
        rank = tuple(y[..., n:].float().square().sum(-1) for y, n in zip(thin, p.active, strict=True))
    with s.mark("diagonal"):
        diagonal = tuple(x @ d for d in p.diagonal)
    with s.mark("bf16_energy"):
        energy = tuple((r + d).sqrt().to(h.dtype) for r, d in zip(rank, diagonal, strict=True))
    grid = 2, h.shape[0] * h.shape[1] * p.width // 512
    squares = tuple(torch.empty_like(h, dtype=torch.float32) for _ in p.modules)
    with s.mark("restore_squares"):
        _paired_prefill_squares[grid](
            *thin, *p.inverse, *energy, *squares, *strides, *p.slots,
            p.width, 512, enable_fp_fusion=False,
        )
    with s.mark("rms"):
        scales = tuple((value.mean(-1, keepdim=True) + eps).rsqrt()
                       for value, eps in zip(squares, p.eps, strict=True))
    out = tuple(torch.empty_like(h) for _ in p.modules)
    with s.mark("restore_rms_write"):
        _paired_prefill_write[grid](
            *thin, *p.inverse, *energy, *scales, *p.gain, *out, *strides, *p.slots,
            p.width, 512, enable_fp_fusion=False,
        )
    return out


def transpose_probe(h, w, profile):
    device = h.device

    def native():
        return F.linear(h, w)

    def transposed():
        flat = h.view(-1, h.shape[-1])
        return (w @ flat.T).T.contiguous().view(*h.shape[:-1], w.shape[0])

    ops = {"native": native, "transpose": transposed}
    graphs, outputs = {}, {}
    for name, call in ops.items():
        graphs[name], outputs[name] = during_capture(call, device)
        graphs[name].replay()
    torch.cuda.synchronize(device)
    result = {"precision": kernels.compare(outputs["native"], outputs["transpose"]), "raw_rounds_us": []}
    for i in range(LOCAL_REPS):
        row = {}
        for name in (tuple(ops) if i % 2 == 0 else tuple(reversed(ops))):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(16):
                graphs[name].replay()
            end.record()
            end.synchronize()
            row[name] = 1000 * start.elapsed_time(end) / 16
        result["raw_rounds_us"].append(row)
    result["timing_us"] = {name: pair_stats(result["raw_rounds_us"], "native", name) for name in ops}
    if profile:
        result["dispatch"] = {name: kernels.profile_one(fn, device) for name,fn in ops.items()}
    return result


def local_profile(decoder, scope, compact, prefixes):
    result = {}
    for i, h in hidden_inputs(decoder, scope, prefixes).items():
        s = Spans(h.device)
        if compact is None:
            a = decoder.model.model.layers[i].self_attn
            reference = a.q_norm(a.q_proj(h)), a.k_norm(a.k_proj(h))
            graph, probe = during_capture(lambda: dense_projection(h, a, s), h.device)
            widths = [a.q_proj.out_features, a.k_proj.out_features]
        else:
            p = compact.pairs[i]
            reference = p.normalized(h)
            graph, probe = during_capture(lambda: compact_projection(h, p, s), h.device)
            widths = [x.shape[0] for x in p.weights]
        graph.replay()
        torch.cuda.synchronize(h.device)
        exact = [bitwise(left, right) for left,right in zip(reference,probe,strict=True)]
        data = {"projection_outputs_exact":exact,"actual_widths_including_sketch":widths,"raw_replays_ms":[]}
        if all(exact):
            for _ in range(LOCAL_REPS):
                graph.replay()
                torch.cuda.synchronize(h.device)
                data["raw_replays_ms"].append(s.durations())
            data["median_us"] = {name:1000*float(np.median([row[name] for row in data["raw_replays_ms"]]))
                                 for name in s.events}
        if compact is not None:
            data["transposed_k"] = transpose_probe(h, p.weights[1], i == LOCAL[1])
        result[str(i+1)] = data
    return result


def take_time(graph, prefix):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(graph.decoder.device)
    t0 = perf_counter()
    start.record()
    _, first = graph(torch.tensor(prefix, dtype=torch.long))
    end.record()
    first_ids = first.tolist()
    wall_ms = (perf_counter() - t0) * 1000
    record = {"ttft_wall_ms": wall_ms, "ttft_cuda_ms": start.elapsed_time(end), "first_ids": first_ids}
    if isinstance(graph, MarkedPrefill):
        record["phase_ms"], record["layer_ms"] = graph.phases()
    return record


def pair_stats(rows, reference, candidate, metric=None, sub=None):
    def vals(key):
        col = [row[key] for row in rows]
        if sub is not None:
            col = [value[sub] for value in col]
        if metric is not None:
            col = [value[metric] for value in col]
        return np.array(col)

    left, right = vals(reference), vals(candidate)
    rng = np.random.default_rng(20261219)
    draws = rng.integers(len(rows), size=(10_000, len(rows)))
    relative = 100 * (np.median(right[draws],axis=1) / np.median(left[draws],axis=1) - 1)
    paired_difference = right - left
    interval = lambda sample: np.quantile(sample, [.025,.975]).tolist()
    return {
        "reference_median": float(np.median(left)), "candidate_median": float(np.median(right)),
        "mean_delta": float(paired_difference.mean()),
        "mean_delta_95": interval(paired_difference[draws].mean(axis=1)),
        "median_relative_percent": 100 * float(np.median(right) / np.median(left) - 1),
        "median_relative_95_percent": interval(relative),
    }


def matching_archive(audit, archive):
    current, older = audit["end_to_end"], archive["end_to_end"]
    return (current["native_logits_sha256"] == older["native_logits_sha256"]
            and current["native_free_ids"] == older["native_free_ids"]
            and audit["reference_prefill_kv"] == archive["reference_prefill_kv"]
            and audit["reference_full_kv"] == archive["reference_full_kv"])


@torch.inference_mode()
def run(device):
    device = torch.device(device)
    if OUT.exists():
        raise FileExistsError(OUT)
    lock, cases = freeze()
    archive = read_json(prior.OUT)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 30 * 2**30:
        raise RuntimeError("Need at least 30 GiB free to compare both physical weights on one GPU")
    data = {"protocol_sha256": sha(LOCK), "gpu_start": gpu_snapshot(device), "cases": {}}
    sm = loader.verified_model(lock, "ffn128", device)
    compact = CompactOlmo3B2Pairs(sm)
    student = Olmo3B2Decoder(sm, lock["context_cache"], runtime=compact)
    dm = loader.verified_model(lock, "dense", device)
    dense = Olmo3B2Decoder(dm, lock["context_cache"], shared_cache=student.cache)
    models = {"dense": dense, "ffn128": student}
    scopes = {"dense": nullcontext, "ffn128": compact.active}
    for name, (prefix, suffix) in cases.items():
        length = len(prefix[0])
        record = {"precision": {}, "gpu_before": gpu_snapshot(device)}
        data["cases"][name] = record
        clean = {r: FixedFlashB2Prefill(d, length, scopes[r]) for r,d in models.items()}
        marked = {r: MarkedPrefill(d, length, scopes[r]) for r,d in models.items()}
        for r, d in models.items():
            buffer = BufferedB2Decode(d, length, lock["decode_steps"])
            ref = prior.trace(d, scopes[r], clean[r], buffer, prefix, suffix)
            marked_trace = prior.trace(d, scopes[r], marked[r], buffer, prefix, suffix)
            evidence = prior.audit(ref, marked_trace)
            evidence["matches_prior_eager"] = matching_archive(evidence, archive["cases"][name]["chunk_exact"][r])
            record["precision"][r] = evidence
            print("precision", name, r, evidence["end_to_end"]["exact_vectors"],
                  evidence["end_to_end"]["same_free_id_count"], evidence["exact"],
                  evidence["matches_prior_eager"], flush=True)
            del ref, marked_trace, buffer
        write_json(OUT, data)
        if not all(x["exact"] and x["matches_prior_eager"] for x in record["precision"].values()):
            record["timing_stopped"] = "exactness_gate"
            write_json(OUT, data)
            continue
        graphs = {**clean, **{f"{r}_profile":g for r,g in marked.items()}}
        for arm in ARMS:
            take_time(graphs[arm], prefix)
        rows = []
        for order in FIRST_ORDERS:
            rows.append({arm:take_time(graphs[arm], prefix) for arm in order})
        record["raw_rounds"] = rows
        record["timing"] = {
            f"{b}_vs_{a}": {metric: pair_stats(rows, a, b, metric) for metric in ("ttft_wall_ms","ttft_cuda_ms")}
            for a,b in (("dense","ffn128"),("dense_profile","ffn128_profile"),
                        ("dense","dense_profile"),("ffn128","ffn128_profile"))
        }
        record["phases"] = {metric:pair_stats(rows, "dense_profile","ffn128_profile",metric,"phase_ms")
                            for metric in rows[0]["dense_profile"]["phase_ms"]}
        del clean, marked, graphs
        gc.collect()
        torch.cuda.empty_cache()
        print("timing", name, record["timing"]["ffn128_vs_dense"]["ttft_wall_ms"], flush=True)
        write_json(OUT, data)
        record["local_projection"] = {
            r:local_profile(d, scopes[r], compact if r=="ffn128" else None, prefix)
            for r,d in models.items()
        }
        record["gpu_after"] = gpu_snapshot(device)
        print("local", name, {i:x["transposed_k"]["precision"] for i,x in record["local_projection"]["ffn128"].items()},
              flush=True)
        write_json(OUT, data)
    data["gpu_final"] = gpu_snapshot(device)
    write_json(OUT, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("freeze","run"))
    cli.add_argument("--device", default="cuda:3")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.device)
