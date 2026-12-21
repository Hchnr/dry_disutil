"""Combine frozen FFN masks with calibrated Q/K scores at a fixed joint budget."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from query_layered_frontier import write_student
from query_pair_reference import select_planes
from query_plane_frontier import BASE_GAIN, projection_names
from safetensors import safe_open
from safetensors.torch import load_file

from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


@torch.inference_mode()
def run(args):
    teacher = read_weights(args.teacher)
    cfg = json.loads((args.teacher / "config.json").read_text())
    calibration = json.loads((args.reference / "mapping.json").read_text())
    score_sha = file_hash(args.scores)
    variant = calibration["variant"]
    if score_sha != calibration["score_sha256"] or variant not in ("fisher512", "rankfisher512", "tailrankfisher512"):
        raise ValueError("Use an original 512-token score cache and its corresponding checkpoint mapping")
    evidence = load_file(args.scores)
    if variant == "rankfisher512":
        original_score = calibration["calibration"]["fisher_projection_sha256"]
        if args.base_scores is None or original_score != file_hash(args.base_scores):
            raise ValueError("Supply the original Fisher cache that defined the low-gain support")
        evidence["base"] = load_file(args.base_scores)["base"]
    if "base" not in evidence:
        gains = torch.stack([torch.stack([teacher[path + "_norm.weight"] for path in layer])
                             for layer in projection_names(cfg["num_hidden_layers"])])
        heads = cfg["num_attention_heads"]
        evidence["base"] = gains.abs().reshape(cfg["num_hidden_layers"], 2, heads, 2, -1) < BASE_GAIN
    hidden, original_width = cfg["hidden_size"], cfg["intermediate_size"]
    rank = calibration["rms_rank"]
    count = sum(value.numel() for value in teacher.values())
    specs = dict(item.split("=", 1) for item in args.templates)
    if len(specs) != len(args.templates):
        raise ValueError("Use distinct labels for the frozen FFN templates")
    for name, path in specs.items():
        template = Path(path)
        meta = json.loads((template / "config.json").read_text())
        widths = meta["intermediate_sizes"]
        if len(widths) != cfg["num_hidden_layers"] or any(width < 1 or width > original_width for width in widths):
            raise ValueError("Unexpected frozen FFN widths")
        net_ffn = 3 * sum(original_width - width for width in widths)
        net_qk = args.total_rows - net_ffn
        if net_qk < 1:
            raise ValueError("No room left for Q/K in the target budget")
        removed, _ = select_planes(evidence[variant], evidence["base"], net_qk, rank)
        student = teacher.copy()
        with safe_open(template / "model.safetensors", framework="pt", device="cpu") as ckpt:
            for layer, width in enumerate(widths):
                if width == original_width:
                    continue
                for projection in ("gate", "up", "down"):
                    key = f"model.layers.{layer}.mlp.{projection}_proj.weight"
                    student[key] = ckpt.get_tensor(key)
                    shape = (hidden, width) if projection == "down" else (width, hidden)
                    if student[key].shape != shape:
                        raise ValueError(f"Invalid frozen FFN tensor {key}")
        config = deepcopy(cfg)
        config["intermediate_sizes"] = widths
        for field in PROJECTION_CONFIGS.values():
            config[field] = []
        for i, projections in enumerate(projection_names(cfg["num_hidden_layers"])):
            for j, (role, layer) in enumerate(zip(PROJECTION_CONFIGS, projections, strict=True)):
                w, g = layer + "_proj.weight", layer + "_norm.weight"
                compact, gain, keep = query_weights(teacher[w].to(args.device), teacher[g].to(args.device),
                                                    removed[i, j].flatten().to(args.device), rank,
                                                    calibration["seed"]+i, diagonal=True)
                student[w], student[g] = compact.cpu().contiguous(), gain.cpu().contiguous()
                config[PROJECTION_CONFIGS[role]].append({"keep": keep.tolist(), "rank": rank, "diagonal": True})
        final_count = sum(value.numel() for value in student.values())
        if final_count != count - hidden * args.total_rows:
            raise ValueError("Joint model does not match its exact budget")
        folder = args.output / name
        digest = write_student(student, config, args.teacher, folder)
        dump(folder / "mapping.json", {
            "teacher": str(args.teacher), "parameters": final_count, "original_parameters": count,
            "model_sha256": digest, "template": str(template),
            "template_mapping_sha256": file_hash(template / "mapping.json"),
            "calibration_tokens": 512, "teacher_forward_passes": calibration["forward_passes"], "new_forward_passes": 0,
            "backward_steps": 0, "score_variant": variant, "score_sha256": score_sha, "net_qk_rows": net_qk,
            "net_ffn_equivalent_rows": net_ffn, "ffn_widths": widths, "rms_rank": rank,
        })
        print(name, final_count, net_qk, net_ffn, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--base-scores", type=Path)
    parser.add_argument("--templates", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--total-rows", type=int, default=106905)
    run(parser.parse_args())
