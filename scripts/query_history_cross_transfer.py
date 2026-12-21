"""Test long-history Fisher correlations with the unchanged short-history diagonal."""

import argparse
import json
from pathlib import Path

import torch
from query_body_fisher import export, load_masks
from query_history_correlated import chosen_score, normalized_gram
from query_layered_frontier import write_student
from query_pair_reference import select_planes
from query_plane_frontier import BASE_GAIN, projection_names
from safetensors.torch import load_file, safe_open, save_file

from drydistill.eval_data import sha256
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.single_probe import dump


def load_reference(folder, name):
    file = folder / "plane_scores.safetensors"
    receipt = json.loads((folder / name / "mapping.json").read_text())
    if receipt["score_sha256"] != sha256(file):
        raise ValueError(f"Stored calibration scores changed: {name}")
    return receipt, load_file(file), sha256(file)


def export_with_frozen_ffn(args, name, base, chosen, record, template_record, original):
    template = args.frozen_ffn
    student = read_weights(template)
    cfg = json.loads((template / "config.json").read_text())
    mask = base | chosen[:, None, :, None, :]
    modified = set()
    for i, roles in enumerate(projection_names(cfg["num_hidden_layers"])):
        for j, (role, prefix) in enumerate(zip(PROJECTION_CONFIGS, roles, strict=True)):
            w, g = prefix + "_proj.weight", prefix + "_norm.weight"
            weights, gains, keep = query_weights(original[w].to(args.device), original[g].to(args.device),
                                                 mask[i, j].flatten().to(args.device), template_record["rms_rank"],
                                                 args.seed + i, diagonal=True)
            student[w], student[g] = weights.cpu().contiguous(), gains.cpu().contiguous()
            cfg[PROJECTION_CONFIGS[role]][i] = {"keep": keep.tolist(), "rank": template_record["rms_rank"],
                                                "diagonal": True}
            modified.update((w, g))
    final_parameters = sum(value.numel() for value in student.values())
    if final_parameters != template_record["parameters"] or final_parameters != 6_860_128_256:
        raise ValueError("Frozen FFN transfer changed the physical parameter budget")
    checkpoint = args.output / name
    model_hash = write_student(student, cfg, args.teacher, checkpoint)
    del original, student
    with safe_open(template / "model.safetensors", framework="pt", device="cpu") as old, safe_open(
        checkpoint / "model.safetensors", framework="pt", device="cpu"
    ) as new:
        fixed = set(old.keys()) - modified
        if set(old.keys()) != set(new.keys()) or not all(
            torch.equal(old.get_tensor(key).view(torch.uint8), new.get_tensor(key).view(torch.uint8)) for key in fixed
        ):
            raise ValueError("Non-Q/K tensors differ from the frozen FFN checkpoint")
    extras = {"template_mapping_sha256": sha256(template / "mapping.json"),
              "template_model_sha256": template_record["model_sha256"], "model_sha256": model_hash,
              "parameters": final_parameters, "net_qk_rows": args.net_rows,
              "ffn_widths": cfg["intermediate_sizes"], "unchanged_non_qk_tensors_verified": len(fixed),
              "variant": name, "rms_rank": template_record["rms_rank"],
              "score_sha256": sha256(args.output / "plane_scores.safetensors")}
    dump(checkpoint / "mapping.json", {**record, **extras})


@torch.inference_mode()
def run(args):
    tail_record, tail, tail_hash = load_reference(args.tail_reference, "tailrankfisher512")
    long_record, history, history_hash = load_reference(args.gram_reference, "historycorr2048")
    args.net_rows, args.seed = tail_record["net_qk_rows"], tail_record["seed"]
    if (args.net_rows, args.seed) != (long_record["net_qk_rows"], long_record["seed"]):
        raise ValueError("The diagonal and cross terms must use the same physical budget")
    base = load_file(args.prior_scores)["base"]
    prior = tail["tailrankfisher512"]
    covariance = history["covariance"]
    affected_gain_rows = 0
    affected_planes = 0
    template_record = None
    if args.frozen_ffn:
        original = read_weights(args.teacher)
        template_cfg = json.loads((args.frozen_ffn / "config.json").read_text())
        template_record = json.loads((args.frozen_ffn / "mapping.json").read_text())
        args.net_rows = template_record["net_qk_rows"]
        rows = args.net_rows + 3*sum(template_cfg["intermediate_size"] - n for n in template_cfg["intermediate_sizes"])
        gains = torch.stack([torch.stack([original[prefix + "_norm.weight"] for prefix in roles])
                             for roles in projection_names(template_cfg["num_hidden_layers"])])
        template_base = gains.abs().reshape_as(base) < BASE_GAIN
        affected = template_base != base
        changed_planes = affected.any(dim=(1, 3))
        affected_gain_rows = int(affected.sum())
        affected_planes = int(changed_planes.sum())
        covariance = covariance.masked_fill(changed_planes[..., :, None] | changed_planes[..., None, :], 0)
        base = template_base
        mask, _ = select_planes(prior, base, args.net_rows, template_record["rms_rank"])
        if rows != long_record["net_qk_rows"] or not torch.equal(mask, load_masks(template_cfg, base)):
            raise ValueError("The frozen FFN anchor did not retain the original short-history Q/K selection")
    long_record = long_record["calibration"]
    short_ids = tail_record["calibration"]["docs"]
    if (len(short_ids) != 1 or short_ids[0]["id"] != long_record["doc_id"] or short_ids[0]["start_token"] != 0
            or short_ids[0]["sha256"] != long_record["token_ids_sha256"]["512"]):
        raise ValueError("The two stored scores must use the same first 512 tokens")
    args.output.mkdir(parents=True, exist_ok=False)
    gram = normalized_gram(covariance, prior)
    score, anchor, selected = chosen_score(gram, prior, base, args.net_rows)

    def objective(mask):
        mask = mask.to(dtype=gram.dtype)
        return float(torch.einsum("lhp,lhpq,lhq->", mask, gram, mask))

    record = {"history_covariance_sha256": history_hash, "short_diagonal_sha256": tail_hash,
              "short_query_positions": [384, 511], "long_query_positions": [1920, 2047], "correlation_weight": 0.5,
              "combined_objective_anchor": objective(anchor), "combined_objective_candidate": objective(selected),
              "anchor_mask_jaccard": float((selected & anchor).sum() / (selected | anchor).sum()),
              "different_threshold_rows_from_covariance_source": affected_gain_rows,
              "planes_kept_diagonal_due_to_threshold_difference": affected_planes,
              "teacher_forward_tokens_unique": 2048, "new_teacher_forwards": 0}
    dump(args.output / "calibration.json", record)
    name = "historycorrffn2048" if template_record else "historycorrtail2048"
    save_file({name: score.contiguous()}, args.output / "plane_scores.safetensors")
    if template_record:
        export_with_frozen_ffn(args, name, base, selected, record, template_record, original)
        return
    source = json.loads((args.teacher / "config.json").read_text())
    cross = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    export(args, name, score, source, read_weights(args.teacher), base, cross, record,
           {"calibration_tokens": 2048, "forward_passes": 2, "reused_forward_passes": 2})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--tail-reference", type=Path, required=True)
    parser.add_argument("--gram-reference", type=Path, required=True)
    parser.add_argument("--prior-scores", type=Path, required=True)
    parser.add_argument("--frozen-ffn", type=Path,
                        help="Fix every non-Q/K tensor in a same-budget FFN-compressed checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    run(parser.parse_args())
