"""Transfer a frozen OLMo Q/K plane mask and recompute target RMS compensation."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from drydistill.eval_data import sha256
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.single_probe import dump

STRUCTURE = ("model_type", "num_hidden_layers", "hidden_size", "intermediate_size",
             "num_attention_heads", "num_key_value_heads", "vocab_size", "head_dim",
             "attention_bias", "layer_types", "sliding_window", "rms_norm_eps",
             "rope_theta", "rope_scaling", "tie_word_embeddings")


@torch.inference_mode()
def export(args):
    if args.output.resolve() in {args.source.resolve(), args.frozen.resolve()}:
        raise ValueError("Keep both the teacher and the frozen checkpoint intact")
    known = json.loads(args.lock.read_text())
    frozen_config = args.frozen / "config.json"
    frozen_mapping = args.frozen / "mapping.json"
    if sha256(frozen_config) != known["config_sha256"] or sha256(frozen_mapping) != known["mapping_sha256"]:
        raise ValueError("The full-width mask differs from the frozen 5.0116% candidate")
    descriptor = json.loads(frozen_mapping.read_text())
    mask_config = json.loads(frozen_config.read_text())
    source_path = args.source / "config.json"
    config = json.loads(source_path.read_text())
    if any(config.get(key) != mask_config.get(key) for key in STRUCTURE):
        raise ValueError(f"Target architecture is incompatible: {[key for key in STRUCTURE if config.get(key) != mask_config.get(key)]}")
    if "intermediate_sizes" in mask_config or "compact_value" in mask_config:
        raise ValueError("The frozen candidate is expected to change Q/K only")
    if any(key in config for key in PROJECTION_CONFIGS.values()):
        raise ValueError("Expected an uncompressed target checkpoint")

    state = read_weights(args.source)
    count_before = sum(weight.numel() for weight in state.values())
    if count_before != known["teacher_parameters"]:
        raise ValueError(f"Unexpected target teacher parameter count {count_before}")
    counts = []
    for role, key in PROJECTION_CONFIGS.items():
        plans = mask_config[key]
        if len(plans) != config["num_hidden_layers"]:
            raise ValueError(f"Invalid number of frozen {role} masks")
        config[key] = plans
        for layer, plan in enumerate(plans):
            stem = f"model.layers.{layer}.self_attn.{role}"
            weight_key, gain_key = stem + "_proj.weight", stem + "_norm.weight"
            source_weight, source_gain = state[weight_key].to(args.device), state[gain_key].to(args.device)
            remove = torch.ones(source_weight.shape[0], dtype=torch.bool, device=args.device)
            remove[plan["keep"]] = False
            weight, gain, keep = query_weights(
                source_weight, source_gain, remove, plan["rank"], descriptor["seed"] + layer, plan["diagonal"],
            )
            if keep.tolist() != plan["keep"]:
                raise ValueError(f"Physical mask changed at {role} layer {layer + 1}")
            state[weight_key], state[gain_key] = weight.cpu().contiguous(), gain.cpu().contiguous()
            counts.append({"projection": role, "layer": layer + 1, "kept_rows": keep.numel(), "rms_rows": plan["rank"],
                           "removed_rows": int(remove.sum()),
                           "target_removed_weight_energy_fraction": float(
                               source_weight[remove].float().square().sum() / source_weight.float().square().sum())})
        print("Prepared", role, len(plans), "layers", flush=True)

    count = sum(tensor.numel() for tensor in state.values())
    if count != known["parameters"]:
        raise ValueError(f"Transferred checkpoint violates the frozen physical parameter budget: {count}")
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output / "config.json", config)
    for name in ("generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt",
                 "vocab.json", "chat_template.jinja", "special_tokens_map.json"):
        if (args.source / name).is_file():
            shutil.copyfile(args.source / name, args.output / name)
    path = args.output / "model.safetensors"
    temporary = path.with_suffix(".part")
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path)
    dump(args.output / "mapping.json", {
        "source": str(args.source), "source_config_sha256": sha256(source_path),
        "source_revision": json.loads((args.source / "source.json").read_text())["revision"],
        "source_manifest_sha256": sha256(args.source / "source.json"),
        "source_tokenizer_sha256": sha256(args.source / "tokenizer.json"),
        "frozen_mapping_sha256": sha256(frozen_mapping), "frozen_config_sha256": sha256(frozen_config),
        "frozen_model_sha256": known["model_sha256"], "parameters": count, "original_parameters": count_before,
        "rms_rank": descriptor["rms_rank"], "rms_recomputed_from_target": True, "seed": descriptor["seed"],
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "model_sha256": sha256(path), "layers": counts,
    })
    print("READY", args.output, count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/query_compact_frontier/plane_moment_qk_only_5_r9"))
    parser.add_argument("--lock", type=Path, default=Path("reports/query_compact/frontier_confirmation_freeze.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    export(parser.parse_args())
