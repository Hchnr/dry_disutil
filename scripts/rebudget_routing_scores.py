"""Apply an already frozen Q/K priority tensor to a different exact row budget."""

import argparse
import json
from pathlib import Path

import torch
from query_body_fisher import export, load_masks
from query_plane_frontier import BASE_GAIN, projection_names
from safetensors.torch import load_file

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump


@torch.inference_mode()
def run(args):
    calibration_model = json.loads((args.scored_model / "mapping.json").read_text())
    target = json.loads((args.budget_model / "mapping.json").read_text())
    name = calibration_model["variant"]
    if calibration_model["score_sha256"] != sha256(args.scores) or not name.endswith("512"):
        raise ValueError("Use a matching frozen score file built from exactly 512 calibration tokens")
    args.net_rows = target["net_qk_rows"]
    args.seed = calibration_model["seed"]
    if (args.output / name).resolve() == args.scored_model.resolve():
        raise ValueError("Keep the scored reference checkpoint intact")
    state = read_weights(args.teacher)
    cfg = json.loads((args.teacher / "config.json").read_text())
    gains = torch.stack([torch.stack([state[path + "_norm.weight"] for path in names])
                         for names in projection_names(cfg["num_hidden_layers"])])
    base = gains.abs().reshape(cfg["num_hidden_layers"], 2, cfg["num_attention_heads"], 2, -1) < BASE_GAIN
    cross = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "plane_scores.safetensors"
    if not destination.exists():
        destination.symlink_to(args.scores.resolve())
    if sha256(destination) != calibration_model["score_sha256"]:
        raise ValueError("Existing score cache does not match the requested source")
    export(args, name, load_file(args.scores)[name], cfg, state, base, cross, calibration_model["calibration"])
    mapping = args.output / name / "mapping.json"
    info = json.loads(mapping.read_text())
    if target["parameters"] != info["parameters"]:
        raise ValueError("Actual re-exported checkpoint does not match the reference's physical size")
    info.update(new_teacher_forward_passes=0, forward_passes=calibration_model["forward_passes"],
                reused_score_source=str(args.scored_model), matched_budget_source=str(args.budget_model))
    dump(mapping, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scored-model", type=Path, required=True)
    parser.add_argument("--budget-model", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    run(parser.parse_args())
