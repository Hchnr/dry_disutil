"""Build matched OLMo Q/K references from RACE and RAP v4 ranking criteria."""

import argparse
import gc
import hashlib
import json
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer

from compression_nll import load_checkpoint
from query_plane_frontier import BASE_GAIN, projection_names
from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

TRAIN_TASK = "wiki_train"
CALIBRATION_TEXTS = 4
CALIBRATION_LENGTH = 512
PAIR_FLOOR = 8


def calibration_inputs(source, data):
    tokenizer_path = source / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    path = data / f"{TRAIN_TASK}.jsonl"
    record = json.loads((data / "manifest.json").read_text())[TRAIN_TASK]
    if sha256(path) != record["sha256"]:
        raise ValueError("Calibration corpus changed")
    rows = [json.loads(line) for line in path.read_text().splitlines()[:CALIBRATION_TEXTS]]
    if len(rows) != CALIBRATION_TEXTS:
        raise ValueError("Calibration corpus has fewer than four training documents")
    inputs = []
    for row in rows:
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:CALIBRATION_LENGTH]
        if len(ids) != CALIBRATION_LENGTH:
            raise ValueError("Calibration document is shorter than the fixed prefix")
        inputs.append(ids)
    return inputs, {
        "task": TRAIN_TASK,
        "corpus_sha256": record["sha256"],
        "tokenizer_sha256": sha256(tokenizer_path),
        "selection": "first four published training documents; first 512 tokens of each; no padding",
        "documents": [
            {"id": row["id"], "tokens": len(ids),
             "token_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()}
            for row, ids in zip(rows, inputs, strict=True)
        ],
        "input_tokens": sum(map(len, inputs)),
        "next_token_targets": sum(len(ids) - 1 for ids in inputs),
        "teacher_forwards": len(inputs),
        "fisher_backwards": len(inputs),
        "optimizer_steps": 0,
        "rope_policy": "plain sliding, checkpoint YaRN full",
    }


def calibration_scores(source, data, device):
    tokens, evidence = calibration_inputs(source, data)
    model = load_checkpoint(source, device)
    model.requires_grad_(False)
    cfg = model.config
    layers, heads = cfg.num_hidden_layers, cfg.num_attention_heads
    if cfg.num_key_value_heads != heads:
        raise ValueError("This exact-budget reference is for OLMo 3 7B MHA")
    head_dim = cfg.hidden_size // heads
    shape = (layers, 2, heads, 2, head_dim // 2)
    activation = torch.zeros(shape, dtype=torch.float64)
    keys = [layer.self_attn.k_proj.weight.requires_grad_(True) for layer in model.model.layers]
    fisher = [torch.zeros_like(weight, dtype=torch.float32) for weight in keys]
    hooks = []
    yarn_scale = cfg.rope_parameters["attention_factor"]

    def collect(layer, role):
        scale = yarn_scale if cfg.layer_types[layer] == "full_attention" else 1.0

        def add_energy(_module, _args, output):
            # The norms yield the pre-RoPE coordinates. Within a complete plane,
            # rotation preserves energy while YaRN scales its full-layer energy.
            energy = output.detach().reshape(-1, heads, 2, head_dim // 2).float().square().sum(0)
            activation[layer, role].add_(energy.cpu().double() * (scale * scale))

        return add_energy

    try:
        for i, layer in enumerate(model.model.layers):
            for j, name in enumerate(PROJECTION_CONFIGS):
                hooks.append(getattr(layer.self_attn, f"{name}_norm").register_forward_hook(collect(i, j)))
        with torch.enable_grad(), olmo_layer_rope(model):
            for index, ids in enumerate(tokens):
                inputs = torch.tensor([ids], device=device)
                logits = model(inputs, use_cache=False).logits[:, :-1].float()
                loss = F.cross_entropy(logits.flatten(0, 1), inputs[:, 1:].flatten())
                gradients = torch.autograd.grad(loss, keys)
                with torch.no_grad():
                    for total, grad in zip(fisher, gradients, strict=True):
                        gradient = grad.float()
                        total.addcmul_(gradient, gradient)
                print("CALIBRATION", index + 1, len(ids), "CE", float(loss.detach()), flush=True)
                del gradients, logits, loss
    finally:
        for handle in hooks:
            handle.remove()
    # RAP v4 Eq. 6. Sum the root-diagonal empirical Fisher over input dimensions.
    root_fisher = torch.stack([
        (total / len(tokens)).sqrt().sum(dim=1).cpu() for total in fisher
    ]).reshape(layers, heads, 2, head_dim // 2)
    del keys, fisher, model
    gc.collect()
    torch.cuda.empty_cache()
    return {"race": activation.sum(dim=(1, 3)).contiguous(),
            "rap": root_fisher.sum(dim=2).contiguous()}, evidence


def select_planes(scores, base, net_rows, rank):
    """Rank extra complete planes under the frozen baseline's physical constraints."""
    layers, _, heads, halves, pairs = base.shape
    if halves != 2 or scores.shape != (layers, heads, pairs):
        raise ValueError("Scores do not match real rotary planes")
    if not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Non-finite or negative plane scores")
    remaining = ~base
    costs = remaining.sum(dim=(1, 3))
    target = net_rows + 2 * layers * rank - int(base.sum())
    if target < 0 or (base.sum(dim=(2, 3, 4)) <= rank).any():
        raise ValueError("Incompatible minimum deletion or RMS rank")
    active = remaining.any(dim=3).all(dim=1)
    active_left = active.sum(dim=-1).tolist()
    chosen = torch.zeros_like(costs, dtype=torch.bool)
    flat_costs = costs.flatten().tolist()
    order = (scores / costs.clamp_min(1)).flatten().argsort(stable=True).tolist()

    def position(flat):
        layer, local = divmod(flat, heads * pairs)
        head, pair = divmod(local, pairs)
        return layer, head, pair

    def admissible(entry, refund=None):
        layer, head, pair = entry
        if not active[entry]:
            return True
        return active_left[layer][head] + int(refund is not None and refund[:2] == entry[:2] and active[refund]) > PAIR_FLOOR

    visited = []
    for flat in order:
        if not target:
            break
        cost = flat_costs[flat]
        entry = position(flat)
        if 0 < cost <= target and admissible(entry):
            chosen[entry] = True
            active_left[entry[0]][entry[1]] -= int(active[entry])
            visited.append(entry)
            target -= cost
    if target:
        candidates = [position(flat) for flat in order if flat_costs[flat] and not chosen[position(flat)]]
        for previous in reversed(visited):
            required = target + int(costs[previous])
            replacement = next((entry for entry in candidates if int(costs[entry]) == required
                                and admissible(entry, refund=previous)), None)
            if replacement is not None:
                chosen[previous] = False
                chosen[replacement] = True
                target = 0
                break
    if target:
        raise ValueError(f"Could not reach exactly the frozen budget; remaining rows: {target}")
    effective = base | chosen[:, None, :, None, :]
    if int(effective.sum()) - 2 * layers * rank != net_rows:
        raise ValueError("Selected masks violate exact physical row count")
    if (active.sum(-1).clamp_max(PAIR_FLOOR) > (~effective).any(dim=3).all(dim=1).sum(-1)).any():
        raise ValueError("Selected masks violate the per-head floor")
    return effective, chosen


def export_reference(args, method, scores, evidence, specification):
    config = json.loads((args.source / "config.json").read_text())
    names = projection_names(config["num_hidden_layers"])
    heads = config["num_attention_heads"]
    half_dim = config["hidden_size"] // heads // 2
    rank, net_rows, seed = (specification[key] for key in ("rms_rank", "net_removed_qk_rows", "seed"))
    checkpoint = args.output / method
    checkpoint.mkdir(parents=True, exist_ok=True)
    state = read_weights(args.source)
    original = sum(tensor.numel() for tensor in state.values())
    gains = torch.stack([torch.stack([state[stem+"_norm.weight"].float() for stem in layer]) for layer in names])
    base = gains.reshape(len(names), 2, heads, 2, half_dim).abs() < BASE_GAIN
    mask, additional = select_planes(scores, base, net_rows, rank)
    stats = []
    for name in PROJECTION_CONFIGS:
        config[PROJECTION_CONFIGS[name]] = []
    with torch.inference_mode():
        for layer, stems in enumerate(names):
            record = {"layer": layer + 1}
            for j, (name, stem) in enumerate(zip(PROJECTION_CONFIGS, stems, strict=True)):
                weight_key, gain_key = stem + "_proj.weight", stem + "_norm.weight"
                remove = mask[layer, j].flatten().to(args.device)
                weight, gain, keep = query_weights(state[weight_key].to(args.device), state[gain_key].to(args.device),
                                                   remove, rank, seed + layer, diagonal=True)
                state[weight_key], state[gain_key] = weight.cpu().contiguous(), gain.cpu().contiguous()
                config[PROJECTION_CONFIGS[name]].append({"keep": keep.tolist(), "rank": rank, "diagonal": True})
                record[f"{name}_rows_removed"] = int(remove.sum())
            stats.append(record)
    count = sum(tensor.numel() for tensor in state.values())
    if (original, count) != (specification["original_parameters"], specification["parameters"]):
        raise ValueError(f"Teacher/student parameters differ from the frozen comparison: {original}, {count}")
    dump(checkpoint / "config.json", config)
    for name in ("generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt",
                 "vocab.json", "chat_template.jinja", "special_tokens_map.json"):
        if (args.source / name).is_file():
            shutil.copyfile(args.source / name, checkpoint / name)
    path = checkpoint / "model.safetensors"
    temporary = path.with_suffix(".part")
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path)
    dump(checkpoint / "mapping.json", {
        "reference": f"{method.upper()} ranking adapted to the frozen OLMo Q/K budget",
        "parameters": count, "source": str(args.source), "original_parameters": original,
        "model_sha256": file_hash(path), "frozen_mapping_sha256": sha256(args.frozen / "mapping.json"),
        "net_removed_qk_rows": net_rows, "rms_rank": rank, "rms_diagonal": True, "seed": seed,
        "baseline_gain_cutoff": BASE_GAIN, "head_pair_floor": PAIR_FLOOR, "new_planes": int(additional.sum()),
        "calibration": evidence, "calibration_tokens": evidence["input_tokens"],
        "forward_passes": evidence["teacher_forwards"],
        "fisher_backwards": evidence["fisher_backwards"] if method == "rap" else 0,
        "optimizer_steps": 0, "layers": stats,
    })
    print("EXPORTED", method, count, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    specification = json.loads((args.frozen / "mapping.json").read_text())
    if specification["baseline_gain_cutoff"] != BASE_GAIN or specification["rms_rank"] != 9:
        raise ValueError("Expected the frozen global 5.0116% candidate")
    if specification["source_hashes"]["source.json"] != sha256(args.source / "source.json"):
        raise ValueError("Reference teacher differs from the frozen checkpoint source")
    args.output.mkdir(parents=True, exist_ok=True)
    scores, evidence = calibration_scores(args.source, args.calibration, args.device)
    save_file(scores, args.output / "pair_scores.safetensors")
    dump(args.output / "calibration.json", evidence)
    for method, score in scores.items():
        export_reference(args, method, score, evidence, specification)


if __name__ == "__main__":
    main()
