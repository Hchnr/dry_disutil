"""Pair native and graph greedy decoding on the fixed 7.396698% OLMo entity."""

import argparse
import hashlib
import json
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_olmo_bpe_native import STEADY_STEPS, gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import normalized_inputs, source_plan

from drydistill.bpe_visibility import VisibleBPE
from drydistill.head_major_decode import HeadMajorDecoder
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump
from drydistill.static_packed_decode import StaticDecoder


REPORT = Path("reports/query_compact/olmo3_bpe_vocab_body_channel_swaps")
MASK = REPORT / "wiki40b_mask_only"
ARMS = ("teacher_native", "student_native", "student_graph", "teacher_graph")
VARIANTS = ("head_major", "static_packed_native_norm", "static_flash_native_norm")
WATCH = ("attention", "qk_projection", "ffn", "lm_head")


def event():
    return torch.cuda.Event(enable_timing=True)


def original_inputs(plan, prior, tokenizers):
    inputs = []
    for row in prior["records"]:
        locale = row["locale"]
        values = normalized_inputs(Path(plan["corpora"][locale]["path"]), 2048)
        doc, text = next((key, value) for key, value in values.items() if len(value.encode()) >= 1024)
        sha = hashlib.sha256(text.encode()).hexdigest()
        if (doc, sha) != (row["document"], row["text_sha256"]):
            raise ValueError("The original timing text differs")
        ids = {arm: tok.encode(text, add_special_tokens=False).ids for arm, tok in tokenizers.items()}
        if any(tok.decode(ids[arm], skip_special_tokens=False) != text for arm, tok in tokenizers.items()):
            raise ValueError("The same original text did not roundtrip")
        if any(len(values) != row["prompt_tokens"][{"teacher": "teacher", "student": "ascii"}[arm]]
               for arm, values in ids.items()):
            raise ValueError("The original native token count differs")
        inputs.append({"locale": locale, "document": doc, "sha256": sha, "text": text, "ids": ids})
    return inputs


def make_decoder(kind, model, capacity):
    if kind == "head_major":
        return HeadMajorDecoder(model, 1, capacity)
    return StaticDecoder(model, 1, capacity, packed=(kind == "static_packed_native_norm"), fuse_norm=False)


@torch.inference_mode()
def request(model, tok, item, model_name, device, decoder=None, steps=STEADY_STEPS):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    resident = torch.cuda.memory_allocated(device)
    wall = time.perf_counter()
    ids = tok.encode(item["text"], add_special_tokens=False).ids
    after_encoding = time.perf_counter()
    if ids != item["ids"][model_name]:
        raise ValueError("The native tokenizer output changed")
    tokens = torch.tensor([[model.config.eos_token_id, *ids]], device=device)
    a, b, c, d, e, f = (event() for _ in range(6))
    a.record()
    out = model(tokens, use_cache=True, logits_to_keep=1)
    b.record()
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    first = int(token.item())
    after_first = time.perf_counter()
    c.record()
    cache = out.past_key_values
    if decoder is not None:
        decoder.seed(cache, tokens.shape[1])
        del out, cache
    d.record()
    d.synchronize()
    after_seed = time.perf_counter()
    generated = []
    e.record()
    for _ in range(steps):
        if decoder is None:
            out = model(token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache, logits = out.past_key_values, out.logits
        else:
            logits = decoder.step(token)
        token = logits[:, -1].argmax(-1, keepdim=True)
        generated.append(token)
    f.record()
    f.synchronize()
    done = time.perf_counter()
    result_ids = [first, *torch.cat(generated, dim=1)[0].tolist()]
    return {
        "tokenizer_cpu_ms": 1000 * (after_encoding - wall),
        "native_prefill_cuda_ms": a.elapsed_time(b), "first_token_request_ms": 1000 * (after_first - wall),
        "seed_cuda_ms": c.elapsed_time(d) if decoder is not None else 0,
        "seed_wall_ms": 1000 * (after_seed - after_first) if decoder is not None else 0,
        "decode_cuda_ms_per_step": e.elapsed_time(f) / steps,
        "decode_wall_ms_per_step": 1000 * (done - after_seed) / steps,
        "decode_and_seed_wall_ms_per_step": 1000 * (done - after_first) / steps,
        "scratch_peak_bytes": torch.cuda.max_memory_allocated(device) - resident,
        "ids": result_ids,
    }


@torch.inference_mode()
def profile_native(model, item, name, device, steps=4):
    ids = torch.tensor([[model.config.eos_token_id, *item["ids"][name]]], device=device)
    out = model(ids, use_cache=True, logits_to_keep=1)
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    out = model(token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize(device)
    regions = {
        "attention": [block.self_attn for block in model.model.layers],
        "qk_projection": [m for block in model.model.layers for m in (block.self_attn.q_proj, block.self_attn.k_proj)],
        "ffn": [block.mlp for block in model.model.layers], "lm_head": [model.lm_head],
    }
    handles, traces, section = [], [], None
    for name, modules in regions.items():
        for module in modules:
            current = []

            def before(_module, _args, stack=current):
                start = event()
                start.record()
                stack.append(start)

            def after(_module, _args, _output, stack=current, bucket=name):
                end = event()
                end.record()
                section[bucket].append((stack.pop(), end))

            handles.extend((module.register_forward_pre_hook(before), module.register_forward_hook(after)))
    try:
        for _ in range(steps):
            section = {group: [] for group in WATCH}
            start, end = event(), event()
            start.record()
            submit = time.perf_counter()
            out = model(token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            host_submit = time.perf_counter() - submit
            end.record()
            end.synchronize()
            ms = {area: sum(x.elapsed_time(y) for x, y in pairs) for area, pairs in section.items()}
            total = start.elapsed_time(end)
            rest = total - sum(ms[a] for a in ("attention", "ffn", "lm_head"))
            traces.append({**ms, "total": total, "outside_attention_ffn_head": rest, "host_submit": host_submit * 1e3})
    finally:
        for handle in handles:
            handle.remove()
    return traces


def summarize(result):
    rows = [row for item in result["requests"] for row in item["pairs"]]
    metrics = [k for k in rows[0]["teacher_native"] if k.endswith(("_ms", "_per_step", "_bytes"))]
    summary = {arm: {k: statistics.median(row[arm][k] for row in rows) for k in metrics} for arm in ARMS}
    comparisons = (("student_native", "teacher_native"), ("student_graph", "student_native"),
                   ("student_graph", "teacher_native"), ("student_graph", "teacher_graph"),
                   ("teacher_graph", "teacher_native"))
    effects = {}
    for a, b in comparisons:
        effects[f"{a}_vs_{b}"] = {k: statistics.median(100 * (row[a][k] / row[b][k] - 1) for row in rows)
                                  for k in metrics if all(row[b][k] for row in rows)}
    return {"median": summary, "paired_change_percent": effects,
            "student_greedy_ids_exact": all(p["student_native"]["ids"] == p["student_graph"]["ids"] for p in rows),
            "teacher_greedy_ids_exact": all(p["teacher_native"]["ids"] == p["teacher_graph"]["ids"] for p in rows)}


@torch.inference_mode()
def run(device_name, output):
    plan_path = MASK / "plan.json"
    prior_path = MASK / "native_device_pairs.json"
    plan = source_plan(plan_path)
    prior = json.loads(prior_path.read_text())
    if prior["plan_sha256"] != file_hash(plan_path) or output.exists():
        raise ValueError("Changed old timing plan or existing result")
    if not plan["models"]["ascii"]["files"]["model.safetensors"].startswith("c4282737f122"):
        raise ValueError("Unexpected student")
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    initial = gpu_snapshot(device)
    models, tokenizers, weights = {}, {}, {}
    for name, alias in (("teacher", "teacher"), ("student", "ascii")):
        spec = plan["models"][alias]
        folder = Path(spec["path"])
        if any(file_hash(folder / key) != sha for key, sha in spec["files"].items()):
            raise ValueError(f"Benchmark entity changed: {name}")
        begin = torch.cuda.memory_allocated(device)
        models[name] = load_checkpoint(folder, device)
        weights[name] = torch.cuda.memory_allocated(device) - begin
        if sum(x.numel() for x in models[name].parameters()) != spec["parameters"]:
            raise ValueError("Physical parameter count changed")
        tokenizers[name] = (VisibleBPE.from_pretrained(folder) if name == "student"
                            else Tokenizer.from_file(str(folder / "tokenizer.json")))
    prompts = original_inputs(plan, prior, tokenizers)
    capacity = max(len(seq) for p in prompts for seq in p["ids"].values()) + STEADY_STEPS + 2
    sources = (Path(__file__), Path("scripts/compression_nll.py"), Path("scripts/bench_olmo_bpe_native.py"),
               Path("src/drydistill/static_packed_decode.py"), Path("src/drydistill/head_major_decode.py"),
               Path("src/drydistill/packed_decode.py"), Path("src/drydistill/olmo_rope.py"),
               Path("src/drydistill/packed_attention_kernels.py"))
    result = {"plan_sha256": file_hash(plan_path), "original_timing_sha256": file_hash(prior_path),
              "sources": {str(p): file_hash(p) for p in sources}, "device": device_name, "initial_gpu": initial,
              "resident_weights_bytes": weights, "capacity": capacity, "greedy_tokens_per_request": STEADY_STEPS + 1,
              "variants": {}, "profiles": {}, "requests": []}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for m in models.values():
            stack.enter_context(olmo_layer_rope(m, enabled=True))
        student = models["student"]
        originals = [request(student, tokenizers["student"], p, "student", device)["ids"] for p in prompts]
        best = None
        for kind in VARIANTS:
            began = time.perf_counter()
            before = torch.cuda.memory_allocated(device)
            try:
                decoder = make_decoder(kind, student, capacity)
                graph_bytes = torch.cuda.memory_allocated(device) - before
                checks = [request(student, tokenizers["student"], p, "student", device, decoder)["ids"] for p in prompts]
            except (ValueError, RuntimeError, ImportError) as exc:
                result["variants"][kind] = {"error": str(exc)}
                continue
            match = [sum(a == b for a, b in zip(obs, ref, strict=True)) for obs, ref in zip(checks, originals, strict=True)]
            result["variants"][kind] = {"agreements": match, "sequences": checks, "setup_wall_seconds": time.perf_counter() - began,
                                         "graph_and_cache_bytes": graph_bytes, "cache_bytes": decoder.cache_bytes()}
            if all(x == STEADY_STEPS + 1 for x in match):
                best = decoder
                result["student_variant"] = kind
                break
            del decoder
        dump(output, result)
        if best is None:
            for prompt in prompts:
                for name in ("teacher", "student"):
                    result["profiles"][prompt["locale"] + "_" + name] = profile_native(models[name], prompt, name, device)
            dump(output, result)
            raise ValueError("None of the existing static execution paths preserves native greedy outputs")
        comparison = make_decoder("static_flash_native_norm", models["teacher"], capacity)
        decoder = {"teacher_graph": comparison, "student_graph": best}
        for i, original in enumerate(prompts):
            rows = []
            for rep in range(5):
                offset = (rep + i) % len(ARMS)
                order = ARMS[offset:] + ARMS[:offset]
                if i % 2:
                    order = order[::-1]
                sample = {"order": order}
                for arm in order:
                    family = arm.split("_")[0]
                    sample[arm] = request(models[family], tokenizers[family], original, family, device, decoder.get(arm))
                if rep:
                    rows.append(sample)
            result["requests"].append({
                **{k: original[k] for k in ("locale", "document", "sha256")},
                "prompt_tokens": {k: len(seq) for k, seq in original["ids"].items()}, "pairs": rows,
            })
            print(original["locale"], [round(statistics.median(row[a]["decode_wall_ms_per_step"] for row in rows), 3) for a in ARMS],
                  all(row["student_native"]["ids"] == row["student_graph"]["ids"] for row in rows), flush=True)
            dump(output, result)
        for original in prompts:
            for name in ("teacher", "student"):
                result["profiles"][original["locale"] + "_" + name] = profile_native(models[name], original, name, device)
    result.update(summarize(result))
    result["final_gpu"] = gpu_snapshot(device)
    dump(output, result)
    if not result["student_greedy_ids_exact"]:
        raise ValueError("The optimized arm did not always reproduce greedy native output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.device, args.output)
