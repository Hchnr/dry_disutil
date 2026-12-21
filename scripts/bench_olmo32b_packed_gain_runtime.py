"""Compare native, once-expanded, and original dense gain streaming on one H100."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

import bench_olmo32b_quartet_resident as native
import olmo32b_exact_packed_qk_gain as exact_bundle
from open_olmo32b_cached_packed_gain import cache_gains

REPORT = exact_bundle.REPORT / "runtime_cached_b1"
PARENT = exact_bundle.PARENT
PACKED = exact_bundle.OUT / exact_bundle.ROLE
MANIFEST = exact_bundle.MANIFEST
PROMPT = exact_bundle.source.ranked.REPORT / "runtime_pg19_b1" / "protocol.json"
ARMS = ("packed", "cached", "dense_parent")
LENGTHS = (256, 3584)
ORDERS = tuple(permutations(ARMS)) * 2
DRAW, SEED = 20000, 20261220
LOGIT_CHUNK = 128
METRICS = ("prefill_device_ms", *native.MEASURES, "cached_23_tokens_ms")


def freeze(device):
    base, shared = exact_bundle.base, exact_bundle.shared
    qualification = exact_bundle.REPORT / "outcome.json"
    if base.read(qualification) != {"selected": exact_bundle.ROLE, "independent_pass": True,
                                   "original_utility": "pass", "finished": True}:
        raise ValueError("The packed checkpoint must already have full qualification")
    original = base.read(PROMPT)["prompt"]
    if len(original["ids"]) != LENGTHS[-1]:
        raise ValueError("The frozen real request differs from the earlier 3,584-token test")
    manifests = {name: base.read(folder / MANIFEST) for name, folder in (("packed", PACKED), ("dense_parent", PARENT))}
    q = base.read(PACKED / "overlay.json")
    parent = base.read(PARENT / "overlay.json")
    if q["projections"] != parent["projections"] or q["ffn_widths"] != parent["ffn_widths"]:
        raise ValueError("Expected identical physical projection and FFN layouts")
    head = base.read(PACKED / exact_bundle.first.INDEX)["weight_map"]["lm_head.weight"]
    if ((not (PACKED / head).samefile(PARENT / head)) or
            manifests["packed"]["physical_parameters"] != exact_bundle.TARGET or
            manifests["dense_parent"]["physical_parameters"] != exact_bundle.PARENT_PARAMS):
        raise ValueError("The original readout or physical counts changed")
    import open_olmo32b_cached_packed_gain as deployment
    checks = [Path(__file__), Path(native.__file__), Path(deployment.__file__), Path(exact_bundle.__file__),
              PROMPT, qualification, exact_bundle.REPORT / "physical_audit.json", PACKED / MANIFEST, PARENT / MANIFEST]
    plan = {
        "gpu": str(device), "device_name": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "cuda": torch.version.cuda, "requests": [dict(original, ids=original["ids"][:n]) for n in LENGTHS],
        "arm_preparation": "One shared strict-loaded packed body from the fully qualified bundle. "
                           "Restore native compact gains from its stored packed values, cache a fresh immutable BF16 "
                           "dense vector once per norm, or swap in the original parent's exact physical dense gain values. "
                           "Only the active arm is on the device. Setup, parity audits, and transfers are outside timing.",
        "scope": "Original deterministic BF16 SDPA/native RoPE, one B=1 H100 for all arms. "
                 "Exact full prompt logits for every position in chunks of 128, all 24 streamed complete logits, "
                 "generated IDs and all final K/V caches. CUDA prefill event around native forward with one retained logit, "
                 "and separate wall timings with 24 actual host token deliveries. Independent post-warm-up allocator peaks.",
        "number_of_steps": native.STEPS, "arms": list(ARMS), "orders": [list(v) for v in ORDERS],
        "seed": SEED, "draws": DRAW, "source_sha256": {str(p): shared.sha256(p) for p in checks},
        "checkpoints": {name: {"path": str(path), "manifest_sha256": shared.sha256(path / MANIFEST),
                              "parameters": manifests[name]["physical_parameters"],
                              "file_bytes": sum(x.stat().st_size for x in path.iterdir() if x.is_file())}
                        for name, path in (("packed", PACKED), ("dense_parent", PARENT))},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("Changing the fixed native deployment timing is not allowed")
    else:
        shared.save(lock, plan)
    return plan


def gain_sources(model):
    index = exact_bundle.base.read(PARENT / exact_bundle.first.INDEX)["weight_map"]
    gains = {}
    with ExitStack() as scope:
        handles = {
            name: scope.enter_context(safe_open(PARENT / name, framework="pt", device="cpu"))
            for name in sorted({v for k, v in index.items() if k.endswith(("q_norm.weight", "k_norm.weight"))})
        }
        for i, layer in enumerate(model.model.layers):
            for side in exact_bundle.SIDES:
                proj, norm = exact_bundle.attrs(layer, side)
                key = f"model.layers.{i}.self_attn.{side}_norm.weight"
                source = handles[index[key]].get_tensor(key).clone()
                compressed = norm.weight.detach().cpu()
                if not exact_bundle.exact(source, norm.dense_weight().cpu()) or proj.keep.data_ptr() != norm.keep.data_ptr():
                    raise ValueError("Packed and parent Q/K gains are not fully identical when expanded")
                gains[i, side] = (source, compressed, norm.variance_epsilon)
    return gains


def activate(model, data, arm):
    for (i, side), (parent, packed, eps) in data.items():
        layer = model.model.layers[i]
        projection, _ = exact_bundle.attrs(layer, side)
        device = projection.weight.device
        if arm == "dense_parent":
            module = Olmo3RMSNorm(0, eps=eps)
            module.weight = nn.Parameter(parent.to(device), requires_grad=False)
        else:
            module = exact_bundle.PackedGainRMSNorm(projection, eps)
            module.weight = nn.Parameter(packed.to(device), requires_grad=False)
        setattr(layer.self_attn, f"{side}_norm", module.eval())
    if arm == "cached":
        cache_gains(model)


def full_prompt_logits(model, request):
    states = model.model(input_ids=request, use_cache=False).last_hidden_state
    digest = hashlib.sha256()
    count = 0
    for chunk in states.split(LOGIT_CHUNK, dim=1):
        logits = model.lm_head(chunk)
        if logits.shape[-1] != model.config.vocab_size or logits.dtype != torch.bfloat16:
            raise ValueError("Full prompt did not produce every logical BF16 logit")
        digest.update(logits.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        count += logits.numel()
    return {"sha256": digest.hexdigest(), "values": count}


def prefill(model, request, device):
    start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    first = model(input_ids=request, use_cache=True, logits_to_keep=1)
    finish.record()
    finish.synchronize()
    elapsed = start.elapsed_time(finish)
    if first.past_key_values.get_seq_length() != request.shape[-1]:
        raise ValueError("CUDA prefill did not materialize the full prefix")
    del first
    return elapsed


def memory(model, arm):
    weights = [exact_bundle.attrs(l, s)[1].weight for l in model.model.layers for s in exact_bundle.SIDES]
    active_bytes = sum(v.numel() * v.element_size() for v in weights)
    expected = 2 * (264980 if arm == "packed" else 393216)
    if active_bytes != expected:
        raise ValueError("The current mode still has the wrong number of gain values")
    if arm == "cached" and any(isinstance(weight, nn.Parameter) for weight in weights):
        raise ValueError("Cached gains must be immutable runtime buffers")
    return active_bytes


def timed(model, request, device):
    prefill_ms = prefill(model, request, device)
    row, _ = native.stream(model, request, [device])
    row["prefill_device_ms"] = prefill_ms
    row["cached_23_tokens_ms"] = row["request_ms"] - row["ttft_ms"]
    row["resident_bytes"] = torch.cuda.memory_allocated(device)
    row["request_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    row["request_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    return row


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    started = perf_counter()
    model = exact_bundle.load_packed(PACKED, [device, device])
    data = gain_sources(model)
    streamed, timing, metrics = {}, {}, {}
    print("One strict packed body resident", round(perf_counter() - started, 2), flush=True)
    with exact_bundle.shared.olmo_layer_rope(model):
        for request_info in plan["requests"]:
            text = request_info["ids"]
            length = str(len(text))
            request = torch.tensor([text], device=device)
            # Audit both alternatives against the exact physically admitted parent.
            activate(model, data, "dense_parent")
            parent_full = full_prompt_logits(model, request)
            parent_stream = native.stream(model, request, [device], audit=True)
            parent_ids = parent_stream[0]["delivered"]
            proof = {}
            for arm in ARMS:
                activate(model, data, arm)
                actual_full = full_prompt_logits(model, request)
                if actual_full != parent_full:
                    raise ValueError(f"Prompt logits changed at {length} in {arm}")
                measured = native.stream(model, request, [device], audit=True)
                row = native.check_exact(parent_stream, measured)
                proof[arm] = {"full_prompt": actual_full, "streamed_logits_and_kv": row,
                              "gain_tensor_bytes": memory(model, arm)}
                del measured
            del parent_stream
            streamed[length] = {"shape": [1, len(text)], "modes": proof, "delivered_ids": parent_ids}
            gc.collect()
            torch.cuda.empty_cache()
            rows = []
            for arm in ARMS:
                activate(model, data, arm)
                timed(model, request, device)
            for order in ORDERS:
                trial = {}
                for arm in order:
                    activate(model, data, arm)
                    row = timed(model, request, device)
                    if row["delivered"] != parent_ids:
                        raise ValueError(f"Timed greedy host deliveries differ at {length}")
                    trial[arm] = row
                rows.append(trial)
                print("Gain streaming", length, len(rows),
                      {a: round(v["request_ms"], 2) for a, v in trial.items()}, flush=True)
            timing[length] = rows
            rng = np.random.default_rng(SEED)
            metrics[length] = {}
            for key in METRICS:
                rec = {arm: {"median": median(r[arm][key] for r in rows)} for arm in ARMS}
                for arm in ("cached", "dense_parent"):
                    rec[arm]["pct_vs_packed"] = native.bootstrap_percent(
                        [100 * (r[arm][key] / r["packed"][key] - 1) for r in rows], rng, DRAW)
                rec["cached_vs_dense"] = native.bootstrap_percent(
                    [100 * (r["cached"][key] / r["dense_parent"][key] - 1) for r in rows], rng, DRAW)
                metrics[length][key] = rec
            metrics[length]["memory"] = {
                arm: {name: int(median(r[arm][name] for r in rows)) for name in
                      ("resident_bytes", "request_peak_allocated_bytes", "request_peak_reserved_bytes")}
                for arm in ARMS
            }
            exact_bundle.shared.save(REPORT / "parity_and_rounds.json", {"parity": streamed, "rounds": timing})
            exact_bundle.shared.save(REPORT / "result.json", {"metrics": metrics, "blocks_per_shape": len(ORDERS)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, choices=(5, 6), default=5)
    args = cli.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        device = torch.device(f"cuda:{args.gpu}")
        for path in (REPORT / "run.lock", exact_bundle.base.ROOT.parent / f"cuda{args.gpu}.lease"):
            lease = stack.enter_context(path.open("a"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)
