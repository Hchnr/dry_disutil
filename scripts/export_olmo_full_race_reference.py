"""Export and check the matched-budget OLMo 3 RACE attention adaptation."""

import argparse
import gc
import json
import math
import shutil
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import DynamicCache
from transformers.models.olmo3.modeling_olmo3 import ALL_ATTENTION_FUNCTIONS, eager_attention_forward, rotate_half

from compression_nll import load_checkpoint
from query_pair_reference import calibration_inputs
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import interval, paired_ppl, read_run
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights


ROOT = Path("reports/query_compact/olmo3_native_race_rap_audit")
LOCK = ROOT / "full_race_protocol.json"
RECEIPT = ROOT / "full_race_construction.json"
SOURCE = Path("data/models/olmo-base")
ARTIFACT = Path("/tmp/dry_disutil_20261218/olmo3_native_race_reference/race8p1")
OLD_RESULTS = Path("results/query_compact_qk_reference6")
DATA = {"wiki_pg19_validation": Path("data/pg19"), "wiki_c4_validation": Path("data/compression_cross_domain")}
OLD_PINS = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/race_rap_reference/protocol.json")
SETTINGS = {"context": 2048, "batch": 16384, "chunk": 4096, "fused": True}
BASE, TARGET, EXPECTED = 7_298_011_136, 6_849_500_672, 6_849_482_752
HEADS, HEAD_DIM, HIDDEN, RANK = 32, 128, 4096, 9
SEED = 2026121906


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Fingerprint changed for {path}")


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    ids, provenance = calibration_inputs(SOURCE, Path("data/eval"))
    provenance["fisher_backwards"] = 0
    paths = [Path(__file__), Path("scripts/query_pair_reference.py"), Path("scripts/compression_nll.py"),
             OLD_PINS, SOURCE / "source.json", SOURCE / "model.safetensors.index.json", SOURCE / "config.json",
             SOURCE / "tokenizer.json", Path("data/eval/manifest.json"), Path("data/eval/wiki_train.jsonl"),
             *(Path("src/drydistill") / f for f in ("query_compact.py", "value_compact.py", "width_search.py",
                                                   "eval_score.py", "eval_run.py", "eval_report.py", "olmo_rope.py"))]
    for task, folder in DATA.items():
        paths.extend((folder / "manifest.json", folder / f"{task}.jsonl"))
        for role in ("teacher", "race6", "rap6"):
            paths.extend((OLD_RESULTS / task / role / "collected.json", OLD_RESULTS / task / role / f"{task}.jsonl"))
    sources = {entry["path"]: entry["lfs"]["oid"] for entry in read(SOURCE / "source.json")["entries"]
               if entry["path"].endswith(".safetensors")}
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = {"pins": {str(p): sha256(p) for p in paths}, "teacher_shards_sha256": sources,
            "target": TARGET, "teacher_parameters": BASE, "expected_parameters": EXPECTED,
            "retained_widths": {"100": 23, "104": 9}, "rank": RANK, "seed": SEED,
            "allocation": "Every head in a layer has the same width for Q/K and V/O; allocate width 104 to the "
                          "nine layers with largest summed Q/K energy of the two planes beyond width 100. "
                          "Other layers use 100. Stable tie breaking by the original coordinates and layer order.",
            "qk": "Shared two-coordinate selections from the per-head post-RoPE joint energies; OLMo3 native "
                  "4096-coordinate RMS denominator and repository variance approximation (8 linear plus 1 diagonal) "
                  "retained for the runtime adapter. Keep original gain values on active coordinates.",
            "vo": "Uncentered per-head FP32 activation Gram eigendecomposition; fold leading vectors into V and O; BF16 save.",
            "calibration": provenance, "token_ids": ids, "settings": SETTINGS,
            "scope": "2048 training input tokens, no optimizer or recovery, no changes to vocabulary IDs, embeddings or FFN.",
            "scoring": "Frozen PG-19 and C4 development only, stock compatible and compact-cache runtime reported separately."
    }
    save(LOCK, plan)
    return plan


@torch.inference_mode()
def calibrate(plan, device):
    teacher = load_checkpoint(SOURCE, device)
    joint = torch.zeros((32, HEADS, HEAD_DIM // 2), dtype=torch.float64, device=device)
    gram = torch.zeros((32, HEADS, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
    hooks = []

    def energy(layer, scale, _module, _args, output):
        qk = output.reshape(-1, HEADS, 2, HEAD_DIM // 2).float()
        joint[layer].add_(qk.square().sum((0, 2)).double() * scale**2)

    def value(layer, _module, _args, output):
        v = output.reshape(-1, HEADS, HEAD_DIM).transpose(0, 1).float().contiguous()
        gram[layer].add_(v.mT @ v)

    for i, layer in enumerate(teacher.model.layers):
        attn = layer.self_attn
        config = teacher.config
        scale = config.rope_parameters["attention_factor"] if attn.attention_type == "full_attention" else 1.
        hooks.extend(m.register_forward_hook(partial(energy, i, scale)) for m in (attn.q_norm, attn.k_norm))
        hooks.append(attn.v_proj.register_forward_hook(partial(value, i)))
    try:
        with olmo_layer_rope(teacher):
            for step, ids in enumerate(plan["token_ids"], 1):
                teacher.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
                print("calibration", step, len(ids), flush=True)
    finally:
        for h in hooks:
            h.remove()
    del teacher, attn, layer
    gc.collect()
    torch.cuda.empty_cache()
    # LAPACK on CPU uses no GPU-dependent singular-space sign/tie choices.
    # Fix the sign from each vector's largest absolute loading for reproducible output.
    order = joint.cpu().argsort(dim=-1, descending=True, stable=True)
    margin = joint.cpu().gather(-1, order)[:, :, 50:52].sum((1, 2))
    wide = set(margin.argsort(descending=True, stable=True)[:9].tolist())
    return order, gram.cpu(), [104 if i in wide else 100 for i in range(32)], margin


@torch.inference_mode()
def export(plan, device):
    if ARTIFACT.exists() or RECEIPT.exists():
        raise FileExistsError(ARTIFACT)
    for filename, digest in plan["teacher_shards_sha256"].items():
        verify(SOURCE / filename, digest)
    order, gram, widths, margin = calibrate(plan, device)
    state = read_weights(SOURCE)
    config = read(SOURCE / "config.json")
    records = []
    for field in PROJECTION_CONFIGS.values():
        config[field] = []
    for i, width in enumerate(widths):
        prefix = f"model.layers.{i}.self_attn."
        selected = order[i, :, :width // 2].sort(dim=-1).values
        local = torch.cat((selected, selected + HEAD_DIM // 2), dim=-1)
        keep = (local + torch.arange(HEADS)[:, None] * HEAD_DIM).flatten()
        remove = torch.ones(HIDDEN, dtype=torch.bool)
        remove[keep] = False
        for name, field in PROJECTION_CONFIGS.items():
            key, norm = prefix + name + "_proj.weight", prefix + name + "_norm.weight"
            weight, gain, found = query_weights(state[key].to(device), state[norm].to(device), remove.to(device),
                                                 RANK, SEED + i, diagonal=True)
            if not torch.equal(found.cpu(), keep) or not gain[found].cpu().equal(state[norm][keep]):
                raise ValueError("RACE active rows or original RMS gains changed")
            state[key], state[norm] = weight.cpu().contiguous(), gain.cpu().contiguous()
            config[field].append({"keep": keep.tolist(), "rank": RANK, "diagonal": True})
        pca = torch.linalg.eigh(gram[i]).eigenvectors[..., -width:]
        anchors = pca.abs().argmax(dim=-2, keepdim=True)
        pca = (pca * pca.gather(-2, anchors).sign()).to(device)
        v, o = (prefix + x + "_proj.weight" for x in ("v", "o"))
        v_weight = state[v].to(device, torch.float32).reshape(HEADS, HEAD_DIM, HIDDEN)
        o_weight = state[o].to(device, torch.float32).reshape(HIDDEN, HEADS, HEAD_DIM).transpose(0, 1)
        state[v] = (pca.mT @ v_weight).flatten(0, 1).to(torch.bfloat16).cpu().contiguous()
        state[o] = (o_weight @ pca).transpose(0, 1).flatten(1).to(torch.bfloat16).cpu().contiguous()
        records.append({"layer": i, "width": width, "allocation_marginal_qk_energy": float(margin[i])})
        if (i + 1) % 8 == 0:
            print("projected", i + 1, flush=True)
    config["compact_value"] = [[w] * HEADS for w in widths]
    params = sum(x.numel() for x in state.values())
    if params != plan["expected_parameters"] or any(t.dtype != torch.bfloat16 for t in state.values()):
        raise ValueError(f"Export differs from the frozen physical budget or BF16: {params}")
    ARTIFACT.mkdir(parents=True, exist_ok=False)
    save(ARTIFACT / "config.json", config)
    for name in ("generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json",
                 "chat_template.jinja", "special_tokens_map.json"):
        if (SOURCE / name).exists():
            shutil.copyfile(SOURCE / name, ARTIFACT / name)
    path = ARTIFACT / "model.safetensors"
    partial_path = path.with_suffix(".part")
    save_file(state, partial_path, metadata={"format": "pt"})
    partial_path.replace(path)
    receipt = {"protocol_sha256": sha256(LOCK), "path": str(ARTIFACT), "parameters": params,
               "calibration_tokens": plan["calibration"]["input_tokens"], "forward_passes": 4,
               "backward_passes": 0, "optimizer_steps": 0, "layers": records,
               "sha256": {n: sha256(ARTIFACT / n) for n in ("config.json", "tokenizer.json", path.name)}}
    save(ARTIFACT / "mapping.json", receipt)
    save(RECEIPT, receipt)
    print("physical model ready", params, receipt["sha256"], flush=True)


def attention(attn, coordinate, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    b, t, _ = hidden_states.shape
    shape = (b, t, HEADS, coordinate.shape[-1])
    q = attn.q_norm(attn.q_proj(hidden_states)).index_select(-1, attn.q_proj.keep).view(shape).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden_states)).index_select(-1, attn.k_proj.keep).view(shape).transpose(1, 2)
    v = F.linear(hidden_states, attn.v_proj.weight).view(shape).transpose(1, 2)
    cos, sin = [table[:, None].expand(b, HEADS, -1, -1).gather(-1, coordinate[None, :, None].expand(b, -1, t, -1))
                for table in position_embeddings]
    q, k = (x * cos + rotate_half(x) * sin for x in (q, k))
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, attn.layer_idx)
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, eager_attention_forward)
    out, weights = interface(attn, q, k, v, attention_mask, dropout=0., scaling=attn.scaling,
                             sliding_window=attn.sliding_window, **kwargs)
    return F.linear(out.reshape(b, t, -1), attn.o_proj.weight), weights


@contextmanager
def native_attention(model):
    patches = []
    try:
        for layer in model.model.layers:
            attn = layer.self_attn
            if not torch.equal(attn.q_proj.keep, attn.k_proj.keep):
                raise ValueError("Native compact attention requires one identical Q/K index set")
            width = attn.v_proj.weight.shape[0] // HEADS
            coordinates = attn.q_proj.keep.view(HEADS, width) % HEAD_DIM
            if not torch.equal(coordinates[:, :width // 2] + HEAD_DIM // 2, coordinates[:, width // 2:]):
                raise ValueError("Each head requires complete, ordered rotary pairs")
            patches.append((attn, attn.forward))
            attn.forward = partial(attention, attn, coordinates)
        yield
    finally:
        for attn, old in patches:
            attn.forward = old


@torch.inference_mode()
def smoke(model, tokenizer, device):
    prompts = []
    for task, folder in DATA.items():
        row = next(read_jsonl(folder / f"{task}.jsonl"))
        prompts.append(tokenizer.encode(row["text"], add_special_tokens=False).ids[:80])
    tokens = torch.tensor(prompts, device=device)

    def trace():
        cache = DynamicCache(config=model.config)
        result = model(input_ids=tokens[:, :64], past_key_values=cache, use_cache=True)
        logits = [result.logits]
        for i in range(64, 72):
            result = model(input_ids=tokens[:, i:i + 1], past_key_values=cache, use_cache=True)
            logits.append(result.logits)
        return torch.cat(logits, dim=1), [(list(x.keys.shape), list(x.values.shape)) for x in cache.layers]

    dense, dense_shapes = trace()
    with native_attention(model):
        narrow, narrow_shapes = trace()
    for i, (k, v) in enumerate(narrow_shapes):
        if k != v or k != [2, HEADS, 72, model.config.compact_value[i][0]]:
            raise ValueError(f"Unexpected native cache shape for layer {i}: {k}, {v}")
    d, n = dense.float(), narrow.float()
    return {"stock_shapes": dense_shapes, "native_shapes": narrow_shapes, "tokens": prompts,
            "all_positions": d.shape[0] * d.shape[1], "exact_logits_positions": int(
                (dense.view(torch.int16) == narrow.view(torch.int16)).all(-1).sum()),
            "same_argmax_positions": int((d.argmax(-1) == n.argmax(-1)).sum()),
            "maximum_absolute_logit_difference": float((d - n).abs().max()),
            "relative_frobenius_logit_difference": float((d - n).norm() / d.norm())}


def compare(candidate, reference):
    if [(x["id"], x["tokens"]) for x in candidate] != [(x["id"], x["tokens"]) for x in reference]:
        raise ValueError("The full RACE comparison is not paired by document and target count")
    tokens = sum(r["tokens"] for r in candidate)
    ratio = math.exp(sum(x["nll"] - y["nll"] for x, y in zip(candidate, reference, strict=True)) / tokens)
    ci = interval(paired_ppl(candidate, reference, 10_000, np.random.default_rng(SEED)))
    return {"documents": len(candidate), "target_tokens": tokens,
            "candidate_ppl": math.exp(sum(r["nll"] for r in candidate) / tokens),
            "difference_percent": (ratio - 1) * 100, "ci95_percent": [(x - 1) * 100 for x in ci]}


@torch.inference_mode()
def evaluate(plan, device):
    receipt = read(RECEIPT)
    verify(LOCK, receipt["protocol_sha256"])
    for name, mark in receipt["sha256"].items():
        verify(ARTIFACT / name, mark)
    model = load_checkpoint(ARTIFACT, device)
    if sum(t.numel() for t in model.parameters()) != EXPECTED:
        raise ValueError("The loaded model differs from the physical RACE budget")
    tokenizer = Tokenizer.from_file(str(ARTIFACT / "tokenizer.json"))
    records = {}
    with olmo_layer_rope(model):
        smoke_result = smoke(model, tokenizer, device)
        save(ROOT / "native_smoke.json", {"protocol_sha256": sha256(LOCK), "checkpoint_sha256": sha256(RECEIPT),
                                         **smoke_result})
        print("native smoke", smoke_result["exact_logits_positions"], smoke_result["same_argmax_positions"], flush=True)
        for task, folder in DATA.items():
            inputs = list(batches(sequences(folder, task, tokenizer, SETTINGS["context"]), SETTINGS["batch"]))
            for mode in ("stock", "native"):
                if mode == "native":
                    with native_attention(model):
                        rows = score_task(model, inputs, SETTINGS["chunk"], SETTINGS["fused"])
                else:
                    rows = score_task(model, inputs, SETTINGS["chunk"], SETTINGS["fused"])
                save(ROOT / f"{task}_{mode}.jsonl", rows, lines=True)
                key = f"{task}_{mode}"
                records[key] = {}
                for role in ("teacher", "race6", "rap6"):
                    meta, old = read_run(OLD_RESULTS / task / role)
                    cfg = meta["protocol"]
                    if (cfg["context_length"], cfg["tokens_per_batch"], cfg["logits_chunk"], cfg["fused_cross_entropy"],
                        meta["tokenizer_sha256"]) != (SETTINGS["context"], SETTINGS["batch"], SETTINGS["chunk"],
                                                      SETTINGS["fused"], sha256(ARTIFACT / "tokenizer.json")):
                        raise ValueError(f"Archived scoring configuration differs for {task}/{role}")
                    if (cfg["scorer"] != sha256("src/drydistill/eval_score.py") or
                        cfg["olmo_layer_rope"] != sha256("src/drydistill/olmo_rope.py") or
                        meta["data"][task]["sha256"] != sha256(folder / f"{task}.jsonl")):
                        raise ValueError(f"Archived evaluation source identity differs for {task}/{role}")
                    records[key][role] = compare(rows, old[task])
                print(key, records[key]["teacher"], flush=True)
                save(ROOT / "full_race_quality.json", {"protocol_sha256": sha256(LOCK),
                                                       "checkpoint_sha256": sha256(RECEIPT), "comparisons": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "build", "evaluate", "all"))
    cli.add_argument("--device", choices=("cuda:3", "cuda:6"), default="cuda:6")
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action != "freeze":
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(4)
        if args.action in ("build", "all"):
            export(plan, device)
        if args.action in ("evaluate", "all"):
            evaluate(plan, device)
