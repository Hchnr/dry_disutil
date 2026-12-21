"""Change only FFN indices in a fixed Fisher512 Q/K checkpoint and physical budget."""

import argparse
import gc
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from compression_nll import load_checkpoint
from query_pair_reference import calibration_inputs
from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump


def direction_scores(activation, down, weight, gain, eps):
    """Mean squared per-channel output perturbation after the local RMS Jacobian."""
    h = activation.flatten(0, -2).float()
    y = down.flatten(0, -2).float()
    w = weight.float()
    gain_sq = gain.float().square()
    denominator = y.square().sum(dim=1, keepdim=True) + y.shape[-1] * eps
    unit = y * denominator.rsqrt()
    scale_sq = y.shape[-1] / denominator
    weighted_unit = unit * gain_sq
    radial = unit @ w
    weighted_radial = weighted_unit @ w
    base = gain_sq @ w.square()
    norm_sq = (base - 2 * radial * weighted_radial + radial.square() * (unit * weighted_unit).sum(1, keepdim=True))
    norm_sq = norm_sq.clamp_min(0) * scale_sq
    activation_sq = h.square()
    jacobian = (activation_sq * norm_sq).mean(0)
    magnitude = activation_sq.mean(0) * w.square().sum(0)
    return {"jacobian": jacobian.cpu(), "magnitude": magnitude.cpu()}


@torch.inference_mode()
def collect(teacher, data, device):
    docs, evidence = calibration_inputs(teacher, data)
    ids, doc = docs[0], evidence["documents"][0]
    if doc["id"] != "train-0000" or len(ids) != 512:
        raise ValueError("Expected the exact Fisher512 calibration sequence")
    net = load_checkpoint(teacher, device)
    scores = {}

    def hook(layer_id, norm):
        def collect_layer(module, args, output):
            scores[layer_id] = direction_scores(args[0], output, module.weight, norm.weight, norm.variance_epsilon)
        return collect_layer

    hooks = [
        layer.mlp.down_proj.register_forward_hook(hook(i, layer.post_feedforward_layernorm))
        for i, layer in enumerate(net.model.layers)
    ]
    try:
        with olmo_layer_rope(net):
            net.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        for registered in hooks:
            registered.remove()
    if set(scores) != set(range(net.config.num_hidden_layers)):
        raise ValueError("Did not capture all teacher FFNs")
    results = {name: torch.stack([scores[i][name] for i in range(len(scores))]) for name in ("jacobian", "magnitude")}
    if any(not torch.isfinite(value).all() for value in results.values()):
        raise ValueError("Non-finite FFN ranking scores")
    record = {"task": evidence["task"], "corpus_sha256": evidence["corpus_sha256"],
              "tokenizer_sha256": evidence["tokenizer_sha256"], "document": doc,
              "unique_calibration_tokens": len(ids), "new_teacher_backbone_forwards": 1,
              "new_teacher_backward_passes": 0, "optimizer_steps": 0,
              "rope_adapter_sha256": sha256("src/drydistill/olmo_rope.py"),
              "transform": "raw BF16 h and raw down output from teacher; FP32 RMS Jacobian and per-column energy"}
    del net
    gc.collect()
    torch.cuda.empty_cache()
    return results, record


def export(args, scores, evidence):
    reference = load_file(args.template / "model.safetensors")
    source = read_weights(args.teacher)
    meta = json.loads((args.template / "mapping.json").read_text())
    config_path = args.template / "config.json"
    config = json.loads(config_path.read_text())
    widths = config["intermediate_sizes"]
    if widths != meta["ffn_widths"] or any(len(scores[name]) != len(widths) for name in scores):
        raise ValueError("Inconsistent FFN widths")
    if meta["teacher"] != str(args.teacher) or meta["parameters"] != 6860128256 or meta["rms_rank"] != 9:
        raise ValueError("Use the fixed Fisher512 6% comparison")
    if sum(t.numel() for t in reference.values()) != meta["parameters"]:
        raise ValueError("Reference does not have the exact physical budget")
    full_width, hidden = config["intermediate_size"], config["hidden_size"]
    records = {}
    for label, score in scores.items():
        state = reference.copy()
        selected = []
        for layer, width in enumerate(widths):
            if width == full_width:
                selected.append(None)
                continue
            keep = score[layer].argsort(descending=True, stable=True)[:width].sort().values
            stem = f"model.layers.{layer}.mlp."
            for role in ("gate", "up", "down"):
                name = stem + f"{role}_proj.weight"
                if role == "down":
                    state[name] = source[name].index_select(1, keep).contiguous()
                    expected = (hidden, width)
                else:
                    state[name] = source[name].index_select(0, keep).contiguous()
                    expected = (width, hidden)
                if state[name].shape != expected or state[name].shape != reference[name].shape:
                    raise ValueError(f"FFN dimensions changed at {name}")
            selected.append(keep.tolist())
        if sum(value.numel() for value in state.values()) != meta["parameters"]:
            raise ValueError("New FFN mask changes the exact physical budget")
        for name in reference:
            if ".mlp." not in name and reference[name] is not state[name]:
                raise ValueError(f"Non-FFN tensor changed: {name}")
        out = args.output / label
        out.mkdir(parents=True, exist_ok=True)
        for file in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt",
                     "vocab.json", "chat_template.jinja", "special_tokens_map.json"):
            if (args.template / file).exists():
                shutil.copyfile(args.template / file, out / file)
        temporary = out / "model.safetensors.part"
        final = out / "model.safetensors"
        save_file(state, temporary, metadata={"format":"pt"})
        temporary.replace(final)
        keep_file = out / "ffn_keep.json"
        dump(keep_file, selected)
        dump(out / "mapping.json", {
            "parameters": meta["parameters"], "original_parameters": meta["original_parameters"],
            "template_model_sha256": meta["model_sha256"], "template_mapping_sha256": sha256(args.template / "mapping.json"),
            "model_sha256": sha256(final), "config_sha256": sha256(out / "config.json"),
            "ffn_keep_sha256": sha256(keep_file), "calibration": evidence,
            "inherited_qk_calibration_forward": meta["teacher_forward_passes"],
            "total_unique_calibration_tokens": 512, "total_teacher_forwards": 2,
            "construction": label, "ffn_widths": widths,
        })
        records[label] = {"mapping_sha256": sha256(out / "mapping.json"), "keep": str(keep_file)}
        print("READY", label, meta["parameters"], flush=True)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/eval"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:1")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scores, evidence = collect(args.teacher, args.data, args.device)
    path = args.output / "ffn_scores.safetensors"
    save_file(scores, path)
    evidence["score_sha256"] = sha256(path)
    dump(args.output / "calibration.json", evidence)
    export(args, scores, evidence)


if __name__ == "__main__":
    main()
