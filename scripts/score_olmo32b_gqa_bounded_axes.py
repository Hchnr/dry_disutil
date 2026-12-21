"""Export and score the fixed capped 32B GQA axis candidate at the original RMS rank."""

import argparse
import fcntl
import json
from pathlib import Path

import torch
from olmo32b_gqa_bounded_axes import CAP, RANK, ROLES
from safetensors.torch import load_file, save_file
from score_olmo32b_gqa_frontier import plan as parent_plan
from score_olmo32b_gqa_frontier import scores
from score_sharded_olmo_qk import PROTOCOL, SEED, TASKS, TensorShards, source_index, verify_payload
from score_sharded_olmo_qk_holdout import prepare
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.query_compact import query_weights

PROJECT = Path(__file__).resolve().parents[1]
MODE = "bounded_axes"


def freeze(args):
    protocol = parent_plan(args)
    static = json.loads(args.static.read_text())
    if (
        sha256(args.base_overlay) != static["base_overlay_sha256"]
        or sha256(args.mask) != static["mask_sha256"]
        or protocol["source_files"]["source.json"] != static["source_sha256"]
        or static["source_parameters"] != protocol["source_parameters"]
    ):
        raise ValueError("The certified mask is for a different original 32B source or product student")
    if static["fixed_rms_direct_score_cap"] != CAP or static["largest_certified_increment"] > CAP:
        raise ValueError("The fixed analytic cap was not respected")
    if static["additional_parameters"] <= 0 or static["native_projection_rank"] != RANK:
        raise ValueError("The new mask must save additional physical rows at the verified RMS rank")
    protocol["static_sha256"] = sha256(args.static)
    protocol["product_overlay_sha256"] = sha256(args.base_overlay)
    protocol["modes"] = {
        MODE: {
            "mask_sha256": static["mask_sha256"],
            "incremental_fixed_rms_cap": CAP,
            "unchanged_projection_sketches": "reuse the product weight payload",
            "changed_projection_sketches": "16 BF16 PCA rows, original per-layer seed",
            "expected_parameters": static["new_parameters_at_fixed_rank"],
        }
    }
    protocol["code_sha256"].update(
        {
            name: sha256(PROJECT / name)
            for name in (
                "scripts/olmo2_bounded_axes.py",
                "scripts/olmo32b_gqa_bounded_axes.py",
                "scripts/score_olmo32b_gqa_bounded_axes.py",
            )
        }
    )
    protocol["decision"] = (
        "The fixed physical axis candidate must pass both original development cohorts before the three "
        "original 2K/8K holdout cohorts. Upper 95% paired PPL ratio at most 1.02 on every scored cohort."
    )
    return protocol


@torch.inference_mode()
def build(args, protocol, output):
    output.mkdir(parents=True, exist_ok=True)
    masks = load_file(args.mask)
    base = json.loads(args.base_overlay.read_text())
    root = args.base_overlay.parent
    index = source_index(args.source)
    projections = {side: [] for side in ROLES}
    masks_sha = sha256(args.mask)
    if masks_sha != protocol["modes"][MODE]["mask_sha256"]:
        raise ValueError("Physical export does not match the frozen mask")
    replacements, hashes, records = {}, {}, []
    with (
        TensorShards(args.source, index) as tensors,
        TensorShards(root, base["replacement_index"]) as original,
    ):
        for layer in range(len(masks["q"])):
            new = {}
            prior_name = f"layer-{layer + 1:02d}.safetensors"
            if sha256(root / prior_name) != base["sha256"][prior_name]:
                raise ValueError(f"The fixed product overlay was modified at {prior_name}")
            for side in ROLES:
                stem = f"model.layers.{layer}.self_attn.{side}"
                weight_key, gain_key = stem + "_proj.weight", stem + "_norm.weight"
                weight = tensors.weight(weight_key)
                gain = tensors.weight(gain_key)
                previous = base["projections"][side][layer]
                remove = masks[side][layer]
                prev_removed = torch.ones_like(remove)
                prev_removed[previous["keep"]] = False
                if (prev_removed & ~remove).any() or previous["rank"] != RANK or previous["diagonal"]:
                    raise ValueError(
                        "The bounded extension must preserve the original product removals and rank"
                    )
                additional = remove & ~prev_removed
                reused = not bool(additional.any())
                if reused:
                    transformed = original.weight(weight_key)
                    adjusted = original.weight(gain_key)
                    projections[side].append(previous)
                    incremental_energy = 0.0
                else:
                    device = protocol["devices"][0]
                    transformed, adjusted, keep = query_weights(
                        weight.to(device),
                        gain.to(device),
                        remove.to(device),
                        RANK,
                        SEED + layer,
                    )
                    transformed, adjusted = transformed.cpu().contiguous(), adjusted.cpu().contiguous()
                    projections[side].append({"keep": keep.tolist(), "rank": RANK, "diagonal": False})
                    energy = weight.float().square().sum(-1)
                    incremental_energy = float(energy[additional].sum() / energy.sum())
                new[weight_key], new[gain_key] = transformed, adjusted
                records.append(
                    {
                        "layer": layer + 1,
                        "projection": side,
                        "added_rows": int(additional.sum()),
                        "saved_parameters": weight.numel() - transformed.numel(),
                        "rank": RANK,
                        "extra_weight_energy_share": incremental_energy,
                        "reused_product_sketch": reused,
                    }
                )
            temporary = output / f"{prior_name}.partial"
            save_file(new, temporary, metadata={"format": "pt"})
            temporary.replace(output / prior_name)
            replacements.update({name: prior_name for name in new})
            hashes[prior_name] = sha256(output / prior_name)
            print("Exported fixed 32B GQA axis mask", layer + 1, flush=True)
    saved = sum(p["saved_parameters"] for p in records)
    if protocol["source_parameters"] - saved != protocol["modes"][MODE]["expected_parameters"]:
        raise ValueError("Actual projection rows differ from the certified budget")
    save(
        output / "overlay.json",
        {
            "source_sha256": sha256(args.source / "source.json"),
            "projections": projections,
            "records": records,
            "replacement_index": replacements,
            "sha256": hashes,
            "saved_parameters": saved,
            "base_overlay_sha256": sha256(args.base_overlay),
            "mask_sha256": masks_sha,
            "calibration_tokens": 0,
            "training_steps": 0,
            "model_forwards": 0,
        },
    )


@torch.inference_mode()
def run(args, protocol):
    overlay = args.output / MODE / "overlay"
    verify_payload(args.source, protocol["source_weights"])
    if not (overlay / "overlay.json").exists():
        build(args, protocol, overlay)
    else:
        stored = json.loads((overlay / "overlay.json").read_text())
        if stored["mask_sha256"] != sha256(args.mask) or stored["base_overlay_sha256"] != sha256(
            args.base_overlay
        ):
            raise ValueError("Existing entity was exported from a different frozen mask or source")
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    development = {
        task: (task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
        for task, folder in TASKS.items()
    }
    dev = scores(args, protocol, MODE, "development", development)
    save(
        args.output / "admission.json", {"eligible_for_holdout": dev["all_cohorts_pass"], "development": dev}
    )
    final = None
    if dev["all_cohorts_pass"]:
        cohorts = {label: (prepare(spec, tokenizer), spec) for label, spec in protocol["holdout"].items()}
        final = scores(args, protocol, MODE, "holdout", cohorts)
    save(args.output / "summary.json", {"development": dev, "holdout": final})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--static", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "freeze.json"
    with (args.output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = freeze(args)
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("Certified weights, mask, or scoring protocol changed after freezing")
        if not path.exists():
            save(path, protocol)
        if not args.freeze_only:
            run(args, protocol)
