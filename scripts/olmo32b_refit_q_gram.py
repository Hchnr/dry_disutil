"""Refit the existing Q RMS tail of the matched 32B checkpoint from weights."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_sharded_olmo_qk import TensorShards, source_index, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save

PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/query_compact"
PARAMETERS = 30_929_622_016
LAYERS = 64
RANK = 16
PASSES = 4
SEED = 1_240_901


def read(path):
    return json.loads(path.read_text())


def gram_error(rows, gram_square, diagonal, tail):
    linear = tail[:-1].float()
    diagonal_tail = tail[-1].double().square()
    linear_diagonal = linear.double().square().sum(dim=0)
    linear_square = (linear @ linear.T).double().square().sum()
    cross = (rows @ linear.T).double().square().sum()
    error_square = gram_square + linear_square - 2 * cross
    error_square += (diagonal_tail.square() - 2 * (diagonal - linear_diagonal) * diagonal_tail).sum()
    trace_error = ((linear_diagonal + diagonal_tail).sum() / diagonal.sum() - 1).abs()
    return float((error_square.clamp_min(0) / gram_square).sqrt()), float(trace_error)


def quantized_tail(linear, diagonal):
    energy = linear.double().square().sum(dim=0)
    linear = linear * (diagonal / energy.clamp_min(1e-30)).sqrt().clamp_max(1).float()
    linear = linear.bfloat16()
    residual = diagonal - linear.double().square().sum(dim=0)
    return torch.cat((linear, residual.clamp_min(0).sqrt()[None].bfloat16()))


def fit(rows, previous, seed):
    """One rank-16 initialization and one correction for the fitted diagonal."""
    diagonal = rows.double().square().sum(dim=0)
    gram_square = (rows @ rows.T).double().square().sum()
    devices = [rows.device.index] if rows.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(seed)
        _, values, vectors = torch.pca_lowrank(rows, q=2 * RANK, center=False, niter=PASSES)
        initial = quantized_tail(values[:RANK, None] * vectors[:, :RANK].T, diagonal)
        remainder = initial[-1].float().square()
        shift = remainder.max()

        def without_diagonal(basis):
            return rows.T @ (rows @ basis) - remainder[:, None] * basis

        extra = torch.randn((rows.shape[1], RANK), device=rows.device)
        basis = torch.linalg.qr(torch.cat((vectors[:, :RANK], extra), dim=1)).Q
        for _ in range(PASSES):
            basis = torch.linalg.qr(without_diagonal(basis) + shift * basis).Q
        projected = basis.T @ without_diagonal(basis)
        eigvalues, eigvectors = torch.linalg.eigh((projected + projected.T) * 0.5)
        directions = (basis @ eigvectors[:, -RANK:]).T
        refined = quantized_tail(eigvalues[-RANK:, None].clamp_min(0).sqrt() * directions, diagonal)

    tails = {"old": previous, "initial": initial, "refined": refined}
    errors = {name: gram_error(rows, gram_square, diagonal, tail) for name, tail in tails.items()}
    best = min(tails, key=lambda name: errors[name][0])
    diagnostics = {f"{name}_relative_gram_residual": values[0] for name, values in errors.items()}
    diagnostics.update({"chosen": best, "chosen_relative_gram_residual": errors[best][0],
                        "old_relative_trace_error": errors["old"][1], "chosen_relative_trace_error": errors[best][1]})
    return tails[best], diagnostics


def freeze(args):
    reference = read(args.reference)
    previous_result = read(args.previous / "summary.json")
    previous_profile = read(args.previous / "profile.json")
    previous_model = args.previous / "overlay/overlay.json"
    previous_public = REPORT / "32b_q_ffn_diagonal_exchange_results.json"
    previous_overlay = read(previous_model)
    base = read(args.base_result)["holdout"]
    mask_hash, q_hash = (sha256(args.previous / name) for name in ("mask.safetensors", "q_added.safetensors"))
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or previous_result != read(previous_public)["result"]
        or previous_result["parameters"] != PARAMETERS
        or previous_result["overlay_sha256"] != sha256(previous_model)
        or previous_profile["overlay_sha256"] != previous_result["overlay_sha256"]
        or not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay)
        or base["overlay_sha256"] != previous_overlay["base_overlay_sha256"]
        or mask_hash != previous_profile["mask_sha256"] or mask_hash != previous_overlay["mask_sha256"]
        or q_hash != previous_profile["q_mask_sha256"] or q_hash != previous_overlay["exchange"]["q_mask_sha256"]
        or sha256(args.source / "source.json") != reference["source_files"]["source.json"]
    ):
        raise ValueError("The pinned source or the exact 4.045168% comparison changed")
    code = (f"scripts/{Path(__file__).name}", "scripts/score_olmo32b_ffn.py",
            "scripts/score_sharded_olmo_qk.py", "src/drydistill/query_compact.py")
    plan = {
        "method": "one fixed weight-only fit for the full omitted Q Gram in the existing 16 linear plus one diagonal rows",
        "target": "relative Frobenius error of D.T @ D for every omitted raw Q row of the pinned dense teacher",
        "initialize": {"rank": RANK, "subspace": 2 * RANK, "pca_power_iterations": PASSES, "seed_plus_layer_index": SEED},
        "refine": "subtract the initialized BF16 diagonal, perform four shifted PSD subspace iterations, then take the leading positive rank-16 Ritz approximation",
        "diagonal": "fill each remaining column energy after linear quantization with the BF16 square root of the nonnegative residual",
        "objective_selection": "one local fit with initialization and refinement. Keep the lowest physical BF16 Gram residual of the original, initialized and refined tails, tie in that order",
        "invariants": "all keep indices, Q gain, K, FFN channels, row counts, energy slots and non-Q tensors match the preceding physical checkpoint",
        "calibration_tokens": 0, "model_forward_passes": 0, "model_backward_passes": 0,
        "expected_parameters": PARAMETERS, "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result), "source_sha256": reference["source_files"]["source.json"],
        "original_32b_freeze_sha256": reference["original_development_freeze_sha256"],
        "reference_sha256": sha256(args.reference), "previous_overlay_sha256": sha256(previous_model),
        "previous_result_sha256": sha256(previous_public), "mask_sha256": mask_hash, "q_mask_sha256": q_hash,
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "one same-parameter physical checkpoint; both original development PPL upper ratio bounds <=1.02 before the same three language holdouts and cached general quality",
    }
    return reference, plan, previous_overlay


def replace_layer(args, source, index, desc, device):
    shard = f"layer-{index + 1:02d}.safetensors"
    input_file = args.previous / "overlay" / shard
    output_file = args.output / "overlay" / shard
    if sha256(input_file) != desc["sha256"][shard]:
        raise ValueError(f"Changed pinned comparison shard: {shard}")
    key = f"model.layers.{index}.self_attn.q_proj.weight"
    gain_key = f"model.layers.{index}.self_attn.q_norm.weight"
    q = desc["projections"]["q"][index]
    if q["rank"] != RANK + 1 or not q["diagonal"]:
        raise ValueError("The exact linear plus diagonal Q slots are required")
    dense = source.weight(key)
    keep = torch.tensor(q["keep"])
    omitted = torch.ones(dense.shape[0], dtype=torch.bool)
    omitted[keep] = False
    rows = dense[omitted].to(device, dtype=torch.float32)
    with safe_open(input_file, framework="pt") as old:
        tensors = {name: old.get_tensor(name) for name in old.keys()}
        original = tensors[key]
        if original.dtype != torch.bfloat16 or original.shape[0] != len(keep) + RANK + 1:
            raise ValueError("The original Q storage does not match its BF16 manifest")
        if not original[:-RANK - 1].equal(dense[keep]) or bool(tensors[gain_key][omitted].any()):
            raise ValueError("Live teacher Q rows or the zero-gain energy injection slot changed")
        tail, stats = fit(rows, original[-RANK - 1:].to(device), SEED + index)
        tensors[key] = torch.cat((original[:-RANK - 1], tail.cpu()))
        temp = output_file.with_suffix(".partial")
        save_file(tensors, temp, metadata={"format": "pt"})
        temp.replace(output_file)
        with safe_open(output_file, framework="pt") as new:
            if set(new.keys()) != set(tensors) or new.get_tensor(key).shape != original.shape:
                raise ValueError("Refitting changed overlay tensor dimensions or keys")
            if not new.get_tensor(key).equal(tensors[key]):
                raise ValueError("Exported Q storage differs from the fitted data")
            for name in tensors:
                if name != key and not new.get_tensor(name).equal(tensors[name]):
                    raise ValueError(f"Unexpected change in {name}")
    desc["sha256"][shard] = sha256(output_file)
    return {"layer": index + 1, "omitted_q_rows": len(rows), "width": desc["ffn_widths"][index],
            "verified_unchanged_non_q_tensors": len(tensors) - 1, **stats}


@torch.inference_mode()
def run(args):
    reference, plan, desc = freeze(args)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "construction.json"
    if protocol.exists() and read(protocol) != plan:
        raise ValueError("The frozen Gram construction changed")
    if not protocol.exists():
        save(protocol, plan)
    if args.freeze_only:
        return
    for name in ("mask.safetensors", "q_added.safetensors"):
        shutil.copyfile(args.previous / name, args.output / name)
    mask = load_file(args.output / "mask.safetensors")["remove"]
    widths = (~mask).sum(dim=1).tolist()
    if widths != desc["ffn_widths"] or len(widths) != LAYERS:
        raise ValueError("The matched FFN physical selectors have changed")
    for name, digest in reference["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed source metadata: {name}")
    verify_payload(args.source, reference["source_weights"])

    torch.set_float32_matmul_precision("highest")
    output = args.output / "overlay"
    output.mkdir(exist_ok=True)
    records = []
    with TensorShards(args.source, source_index(args.source)) as source:
        for index in range(LAYERS):
            device = reference["devices"][int(index >= reference["split_at"])]
            row = replace_layer(args, source, index, desc, device)
            records.append(row)
            print("Q Gram", row["layer"], row["chosen"], row["old_relative_gram_residual"],
                  row["chosen_relative_gram_residual"], flush=True)
    audit = {"identical_q_projection_plans": LAYERS, "identical_k_projection_plans": LAYERS,
             "identical_ffn_widths": LAYERS, "verified_original_live_q_layers": LAYERS,
             "verified_unchanged_non_q_tensors": sum(row["verified_unchanged_non_q_tensors"] for row in records),
             "refitted_q_layers": sum(row["chosen"] != "old" for row in records)}
    desc["gram_refit"] = {"construction_sha256": sha256(protocol), "previous_overlay_sha256": plan["previous_overlay_sha256"],
                          "physical_audit": audit}
    save(output / "overlay.json", desc)
    save(args.output / "profile.json", {**plan, "construction_sha256": sha256(protocol),
                                       "overlay_sha256": sha256(output / "overlay.json"),
                                       "layers": records, "physical_audit": audit})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
