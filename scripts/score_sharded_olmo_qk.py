"""Run strict two-device BF16 scoring for a pinned, sharded OLMo Q/K export."""

import argparse
import gc
import hashlib
import json
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import transformers
from accelerate import dispatch_model, init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_ppl
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import install_compact_projections, query_weights, validate_compact_gains
from drydistill.single_probe import dump


REPO = "allenai/Olmo-3-1125-32B"
REVISION = "c2b61dae89a1ad10e4ad5653d0e46b590902607b"
GAIN_CUTOFF = 1e-6
RANK = 16
SEED = 20261218
TASKS = {
    "wiki_pg19_validation": Path("data/pg19"),
    "wiki_c4_validation": Path("data/compression_cross_domain"),
}
PROTOCOL = {"context_length": 2048, "tokens_per_batch": 8192, "logits_chunk": 2048, "dtype": "bfloat16",
            "attn_implementation": "sdpa", "fused_cross_entropy": True}
GENERATION = {"task": "wiki_pg19_validation", "prompts": 2, "prefix_tokens": 64, "max_new_tokens": 24,
              "use_cache": True, "do_sample": False}


class TensorShards:
    def __init__(self, root, index):
        self.root = root
        self.index = index
        self.handles = {}

    def __enter__(self):
        self.contexts = ExitStack()
        return self

    def __exit__(self, *exc):
        return self.contexts.__exit__(*exc)

    def handle(self, shard):
        if shard not in self.handles:
            handle = self.contexts.enter_context(safe_open(self.root / shard, framework="pt", device="cpu"))
            expected = {name for name, file in self.index.items() if file == shard}
            if set(handle.keys()) != expected:
                raise ValueError(f"Shard keys differ from the index in {self.root / shard}")
            self.handles[shard] = handle
        return self.handles[shard]

    def weight(self, name):
        return self.handle(self.index[name]).get_tensor(name)


def source_index(source):
    return json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]


def freeze(source, rope_policy):
    manifest = json.loads((source / "source.json").read_text())
    if (manifest["repo"], manifest["revision"]) != (REPO, REVISION):
        raise ValueError("The source must be the pinned OLMo 3 32B checkpoint")
    weights = {
        row["path"]: {"sha256": row["lfs"]["oid"], "bytes": row["size"]}
        for row in manifest["entries"] if row["path"].endswith(".safetensors")
    }
    if set(source_index(source).values()) != set(weights):
        raise ValueError("The shard index and pinned LFS entries disagree")
    tasks = {}
    for task, folder in TASKS.items():
        manifest = json.loads((folder / "manifest.json").read_text())[task]
        if sha256(folder / f"{task}.jsonl") != manifest["sha256"]:
            raise ValueError(f"Changed corpus {task}")
        tasks[task] = manifest
    files = ("scripts/score_sharded_olmo_qk.py", "src/drydistill/query_compact.py", "src/drydistill/olmo_rope.py",
             "src/drydistill/eval_score.py", "src/drydistill/eval_run.py", "src/drydistill/eval_report.py")
    return {
        "repository": REPO, "revision": REVISION, "weights": weights,
        "source_files": {name: sha256(source / name) for name in (
            "config.json", "source.json", "tokenizer.json", "model.safetensors.index.json", "generation_config.json",
        )},
        "candidate": {"projections": ["q", "k"], "gain_cutoff": GAIN_CUTOFF, "rms_rank": RANK,
                      "seed": SEED, "calibration_tokens": 0, "training_steps": 0},
        "protocol": PROTOCOL, "generation": GENERATION, "corpora": tasks,
        "runtime": {"rope_policy": rope_policy, "transformers": transformers.__version__},
        "code_sha256": {name: sha256(name) for name in files},
    }


def verify_payload(source, weights):
    for name, expected in weights.items():
        path = source / name
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Incomplete source shard {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"Incorrect source SHA-256 {path}")
        print("Verified", name, digest, flush=True)


@torch.inference_mode()
def export(source, output, device):
    """Write replacement tensors only. Unchanged weights remain in the pinned source shards."""
    output.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    index = source_index(source)
    plans = {"q": [], "k": []}
    replacements, hashes, records = {}, {}, []
    with TensorShards(source, index) as tensors:
        for layer in range(cfg.num_hidden_layers):
            new = {}
            for role in plans:
                stem = f"model.layers.{layer}.self_attn.{role}"
                gain_key, weight_key = stem + "_norm.weight", stem + "_proj.weight"
                gain = tensors.weight(gain_key)
                remove = gain.float().abs() < GAIN_CUTOFF
                count = int(remove.sum())
                if not count:
                    plans[role].append(None)
                    continue
                weight = tensors.weight(weight_key)
                rank = min(RANK, count - 1, weight.shape[1])
                transformed, gains, keep = query_weights(weight.to(device), gain.to(device), remove.to(device),
                                                         rank=rank, seed=SEED + layer)
                plans[role].append({"keep": keep.tolist(), "rank": rank})
                new[weight_key], new[gain_key] = transformed.cpu().contiguous(), gains.cpu().contiguous()
                records.append({"layer": layer + 1, "projection": role, "removed": count, "rank": rank,
                                "saved_parameters": weight.numel() - transformed.numel()})
            if new:
                shard = f"layer-{layer + 1:02d}.safetensors"
                temporary = output / f"{shard}.partial"
                save_file(new, temporary, metadata={"format": "pt"})
                temporary.replace(output / shard)
                replacements.update({name: shard for name in new})
                hashes[shard] = sha256(output / shard)
            print("Exported layer", layer + 1, flush=True)
    result = {"source_sha256": sha256(source / "source.json"), "projections": plans, "records": records,
              "replacement_index": replacements, "sha256": hashes,
              "saved_parameters": sum(row["saved_parameters"] for row in records)}
    dump(output / "overlay.json", result)
    return result


def load_sharded(source, devices, split_at, overlay=None):
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    if cfg.model_type != "olmo3" or cfg.tie_word_embeddings or not 0 < split_at < cfg.num_hidden_layers:
        raise ValueError("Expected untied OLMo 3 with layers on both devices")
    descriptor = json.loads((overlay / "overlay.json").read_text()) if overlay else None
    index = source_index(source)
    replacements = descriptor["replacement_index"] if descriptor else {}
    if not replacements.keys() <= index.keys():
        raise ValueError("Overlay has unknown tensor names")
    if descriptor and descriptor["source_sha256"] != sha256(source / "source.json"):
        raise ValueError("Overlay belongs to a different teacher")
    if descriptor:
        for shard, digest in descriptor["sha256"].items():
            if sha256(overlay / shard) != digest:
                raise ValueError(f"Overlay shard hash mismatch: {shard}")

    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        if descriptor:
            install_compact_projections(model, descriptor["projections"])
    expected = dict(model.named_parameters())
    if expected.keys() != index.keys():
        raise ValueError(f"Parameters and checkpoint differ: {expected.keys() ^ index.keys()}")
    primary, secondary = devices
    device_map = {"model.embed_tokens": primary, "model.norm": primary,
                  "model.rotary_emb": primary, "lm_head": primary}
    for i in range(cfg.num_hidden_layers):
        device_map[f"model.layers.{i}"] = primary if i < split_at else secondary

    def parameter_device(name):
        parts = name.split(".")
        return device_map[".".join(parts[:3] if parts[:2] == ["model", "layers"] else parts[:-1])]

    with TensorShards(source, index) as teacher, TensorShards(overlay, replacements) as student:
        by_shard = defaultdict(list)
        for key, shard in index.items():
            by_shard[shard].append(key)
        for shard, names in sorted(by_shard.items()):
            teacher.handle(shard)
            for name in names:
                tensor = (student if name in replacements else teacher).weight(name)
                if tensor.dtype != torch.bfloat16 or tensor.shape != expected[name].shape:
                    raise ValueError(f"Unexpected checkpoint tensor {name} {tensor.shape} {tensor.dtype}")
                set_module_tensor_to_device(model, name, parameter_device(name), value=tensor)
            print("Loaded shard", shard, flush=True)
    rotary = model.model.rotary_emb.to(primary)
    frequencies = [buf for name, buf in rotary.named_buffers(recurse=False) if name.endswith("inv_freq")]
    if not frequencies or any(buf.dtype != torch.float32 for buf in frequencies):
        raise ValueError("RoPE frequencies must remain FP32")
    if descriptor:
        validate_compact_gains(model, descriptor["projections"])
    if (source / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(source, local_files_only=True)
    return dispatch_model(model.eval(), device_map, main_device=primary, skip_keys=["past_key_values"])


@torch.inference_mode()
def generate(model, tokenizer):
    config = GENERATION
    folder = TASKS[config["task"]]
    docs = [json.loads(line) for line in (folder / f"{config['task']}.jsonl").read_text().splitlines()[:config["prompts"]]]
    rows = []
    for doc in docs:
        ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids[:config["prefix_tokens"]]
        tokens = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
        output = model.generate(tokens, attention_mask=torch.ones_like(tokens), do_sample=config["do_sample"],
                                max_new_tokens=config["max_new_tokens"], use_cache=config["use_cache"])
        generated = output[0, len(ids):].tolist()
        rows.append({"id": doc["id"], "prefix_token_ids": ids, "generated_token_ids": generated,
                     "generated_text": tokenizer.decode(generated)})
    return rows


def completed(path):
    marker = path.with_suffix(".sha256")
    if not marker.exists():
        return False
    if not path.exists() or sha256(path) != json.loads(marker.read_text())["sha256"]:
        raise ValueError(f"Changed evaluation artifact: {path}")
    return True


def compare(results, task):
    paths = [results / alias / f"{task}.jsonl" for alias in ("teacher", "qk")]
    if not all(completed(path) for path in paths):
        return
    teacher, student = [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]
    if [(r["id"], r["tokens"]) for r in teacher] != [(r["id"], r["tokens"]) for r in student]:
        raise ValueError("Unpaired test inputs")
    tokens = sum(r["tokens"] for r in teacher)
    teacher_ppl = math.exp(sum(r["nll"] for r in teacher) / tokens)
    student_ppl = math.exp(sum(r["nll"] for r in student) / tokens)
    ci = interval(paired_ppl(student, teacher, 10_000, np.random.default_rng(SEED)))
    row = {"teacher_ppl": teacher_ppl, "qk_ppl": student_ppl, "ppl_ratio": student_ppl / teacher_ppl,
           "paired_ratio_95ci": [float(x) for x in ci], "documents": len(teacher), "tokens": tokens}
    dump(results / f"{task}_summary.json", row)
    print(task, row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", nargs=2, default=("cuda:0", "cuda:1"))
    parser.add_argument("--split-at", type=int, default=31)
    parser.add_argument("--rope-policy", choices=("per-layer", "shared-yarn"), default="per-layer")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / "freeze.json"
    current = {**freeze(args.source, args.rope_policy), "devices": list(args.devices), "split_at": args.split_at}
    if lock.exists() and json.loads(lock.read_text()) != current:
        raise ValueError("Changed candidate, inputs, or scorer after freezing")
    if not lock.exists():
        dump(lock, current)
    if args.freeze_only:
        return
    verify_payload(args.source, current["weights"])
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    overlay = args.output / "overlay"
    if not (overlay / "overlay.json").exists():
        export(args.source, overlay, args.devices[0])

    for alias in ("teacher", "qk"):
        result = args.output / alias
        result.mkdir(parents=True, exist_ok=True)
        prepared = {}
        for task, folder in TASKS.items():
            if not completed(result / f"{task}.jsonl"):
                prepared[task] = task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None)
        generation = result / "generation.json"
        if not prepared and generation.exists():
            continue
        model = load_sharded(args.source, args.devices, args.split_at, overlay if alias == "qk" else None)
        with olmo_layer_rope(model, enabled=args.rope_policy == "per-layer"):
            for task, batches in prepared.items():
                rows = score_task(model, batches, PROTOCOL["logits_chunk"], PROTOCOL["fused_cross_entropy"])
                if len(rows) != current["corpora"][task]["items"]:
                    raise ValueError(f"Incomplete scoring for {task}")
                raw = result / f"{task}.jsonl"
                save(raw, rows, lines=True)
                dump(raw.with_suffix(".sha256"), {"sha256": sha256(raw)})
                print("Scored", alias, task, len(rows), flush=True)
                if alias == "qk":
                    compare(args.output, task)
            if not generation.exists():
                dump(generation, generate(model, tokenizer))
        dump(result / "parameters.json", {"parameters": sum(p.numel() for p in model.parameters())})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for task in TASKS:
        if not (args.output / f"{task}_summary.json").exists():
            compare(args.output, task)


if __name__ == "__main__":
    main()
