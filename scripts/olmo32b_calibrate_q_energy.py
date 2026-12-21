"""Fit the existing Q RMS tail against a pinned 4,096-token training sample."""

import argparse
import gc
import os
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from olmo32b_ffn_residual_fold import FIT_DOCS, LENGTH, PROBE_DOCS, SELECTION, TRAIN_MANIFEST, snippets
from olmo32b_refit_q_gram import LAYERS, PARAMETERS, PROJECT, RANK, REPORT, read
from safetensors import safe_open
from safetensors.torch import save_file
from score_sharded_olmo_qk import load_sharded, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

RIDGE = 0.05
MIN_FACTOR = 0.75
MAX_FACTOR = 1.25
WORKSPACE = ":4096:8"


def energy(hidden, tail):
    linear = F.linear(hidden, tail[:-1]).float().square().sum(dim=-1)
    diagonal = hidden.float().square() @ tail[-1].float().square()
    return linear + diagonal


def fit_layer(hidden, raw_q, omitted, previous, fit_tokens):
    # Relative error uses the whole dense Q denominator, including its live rows.
    raw_square = raw_q.float().square()
    teacher_total = raw_square.sum(dim=-1).clamp_min(1e-12).double()
    target = raw_square[:, omitted].sum(dim=-1).double() / teacher_total
    features = F.linear(hidden, previous[:-1]).double()
    dia = hidden.float().square() @ previous[-1].float().square()
    row, col = torch.triu_indices(RANK, RANK, device=hidden.device)
    offdiag_scale = torch.where(row == col, 1.0, 2**0.5).double()
    before = (features.square().sum(dim=-1) + dia) / teacher_total
    sample = slice(0, fit_tokens)
    quadratic = features[sample, row] * features[sample, col] * offdiag_scale
    design = torch.cat((quadratic, dia[sample, None]), dim=1) / teacher_total[sample, None]
    normal = design.T @ design
    normal.diagonal().add_(RIDGE * normal.diagonal().mean().clamp_min(1e-30))
    correction = torch.linalg.solve(normal, design.T @ (target - before)[sample])
    metric = torch.eye(RANK, dtype=torch.float64, device=hidden.device)
    metric[row, col] += correction[:-1] / offdiag_scale
    metric[col, row] = metric[row, col]
    values, directions = torch.linalg.eigh(metric)
    root = (directions * values.clamp(MIN_FACTOR, MAX_FACTOR).sqrt()) @ directions.T
    diagonal_factor = (1 + correction[-1]).clamp(MIN_FACTOR, MAX_FACTOR)
    fitted = torch.cat((root @ previous[:-1].double(), previous[-1:].double() * diagonal_factor.sqrt())).bfloat16()
    after = energy(hidden, fitted).double() / teacher_total
    if not fitted.isfinite().all() or not after.isfinite().all():
        raise ValueError("Nonfinite physical Q-energy correction")
    metrics = {"omitted_q_rows": int(omitted.sum()), "diag_energy_factor": float(diagonal_factor),
               "min_linear_energy_factor": float(values.min().clamp(MIN_FACTOR, MAX_FACTOR)),
               "max_linear_energy_factor": float(values.max().clamp(MIN_FACTOR, MAX_FACTOR)),
               "clipped_linear_factors": int(((values < MIN_FACTOR) | (values > MAX_FACTOR)).sum())}
    for name, group in (("fit", sample), ("training_probe", slice(fit_tokens, None))):
        metrics[f"{name}_relative_energy_rms_before"] = float((target - before)[group].square().mean().sqrt())
        metrics[f"{name}_relative_energy_rms_after"] = float((target - after)[group].square().mean().sqrt())
        metrics[f"{name}_relative_signed_mean_before"] = float((before - target)[group].mean())
        metrics[f"{name}_relative_signed_mean_after"] = float((after - target)[group].mean())
    return fitted.cpu(), metrics


def freeze(args):
    original = read(args.reference)
    prior_path = args.previous / "overlay/overlay.json"
    comparator = REPORT / "32b_q_ffn_gram_results.json"
    prior = read(args.previous / "summary.json")
    overlay = read(prior_path)
    base = read(args.base_result)["holdout"]
    mask, q_mask = (sha256(args.previous / name) for name in ("mask.safetensors", "q_added.safetensors"))
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or prior != read(comparator)["result"] or prior["parameters"] != PARAMETERS
        or prior["overlay_sha256"] != sha256(prior_path) or overlay["mask_sha256"] != mask
        or overlay["exchange"]["q_mask_sha256"] != q_mask
        or not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay)
        or overlay["base_overlay_sha256"] != base["overlay_sha256"]
        or sha256(args.source / "source.json") != original["source_files"]["source.json"]
    ):
        raise ValueError("The pinned official model or exact 4.045168% Gram comparator changed")
    selected, provenance = snippets(args.source)
    fit_docs = [{**{key: val for key, val in item.items() if key != "ids"},
                 "role": "fit" if i < FIT_DOCS else "training_partition_probe"} for i, item in enumerate(selected)]
    previous_training = REPORT / "32b_ffn_residual_fold_freeze.json"
    if read(previous_training)["snippets"] != fit_docs:
        raise ValueError("Expected the independently selected, previously frozen eight training snippets")
    code = (f"scripts/{Path(__file__).name}", "scripts/olmo32b_ffn_residual_fold.py",
            "scripts/olmo32b_refit_q_gram.py", "scripts/score_olmo32b_ffn.py", "scripts/score_sharded_olmo_qk.py",
            "src/drydistill/query_compact.py", "src/drydistill/olmo_rope.py")
    plan = {
        "method": "one ridge fit of omitted Q energy in the existing rank-16 subspace plus one diagonal factor",
        "target": "sum squared relative omitted Q energy error, each row divided by the native dense whole Q energy",
        "features": "all 136 unique products of old native BF16 sketch outputs, off-diagonal features scaled sqrt(2), and one old diagonal energy",
        "ridge_from_identity": RIDGE, "ridge_scale": "mean diagonal of the normal matrix",
        "positive_energy_factor_interval": [MIN_FACTOR, MAX_FACTOR],
        "fold": "clip eigenvalues of the learned 16x16 PSD energy metric and the diagonal factor to the fixed interval. Fold the positive square root into the old weights, round once to BF16",
        "cublas_workspace_config": WORKSPACE, "deterministic_algorithms": True,
        "training": provenance, "training_manifest_sha256": sha256(TRAIN_MANIFEST), "training_namespace": SELECTION,
        "training_receipt_sha256": sha256(previous_training), "snippets": fit_docs,
        "calibration_tokens": FIT_DOCS * LENGTH, "training_probe_tokens": PROBE_DOCS * LENGTH,
        "unique_input_tokens": (FIT_DOCS + PROBE_DOCS) * LENGTH,
        "teacher_decoder_forward_batches": 1, "model_backward_passes": 0, "training_probe_used_for_selection": False,
        "expected_parameters": PARAMETERS, "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result), "source_sha256": original["source_files"]["source.json"],
        "original_32b_freeze_sha256": original["original_development_freeze_sha256"],
        "reference_sha256": sha256(args.reference), "previous_overlay_sha256": sha256(prior_path),
        "previous_result_sha256": sha256(comparator), "mask_sha256": mask, "q_mask_sha256": q_mask,
        "code_sha256": {path: sha256(PROJECT / path) for path in code},
        "decision": "one exact matched physical model; both original upper PPL development ratio bounds <=1.02 before three original holdouts and cached general quality",
    }
    return original, plan, overlay, selected


def capture(model, args, overlay, ids):
    replacements = {}

    def attach(index):
        q = overlay["projections"]["q"][index]
        if q["rank"] != RANK + 1 or not q["diagonal"]:
            raise ValueError("The original 16+1 Q storage has changed")
        label = f"model.layers.{index}.self_attn.q_proj.weight"
        shard = overlay["replacement_index"][label]

        def observe(module, inputs, output):
            device = output.device
            omitted = torch.ones(module.out_features, device=device, dtype=torch.bool)
            omitted[q["keep"]] = False
            with safe_open(args.previous / "overlay" / shard, framework="pt") as tensors:
                sketch = tensors.get_slice(label)[-RANK - 1:].to(device)
            tail, metrics = fit_layer(inputs[0].flatten(0, 1), output.flatten(0, 1), omitted, sketch, FIT_DOCS * LENGTH)
            replacements[index] = (tail, {"layer": index + 1, "width": overlay["ffn_widths"][index], **metrics})
            print("Q calibration", index + 1, metrics["training_probe_relative_energy_rms_before"],
                  metrics["training_probe_relative_energy_rms_after"], flush=True)

        return model.model.layers[index].self_attn.q_proj.register_forward_hook(observe)

    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(model))
        for index in range(LAYERS):
            stack.callback(attach(index).remove)
        model.model(input_ids=ids, use_cache=False)
    if set(replacements) != set(range(LAYERS)):
        raise ValueError("Teacher calibration must observe every Q projection")
    return replacements


def export(args, overlay, replacements, plan):
    output = args.output / "overlay"
    output.mkdir(exist_ok=True)
    unchanged, changed = 0, 0
    for index, (tail, _) in replacements.items():
        key = f"model.layers.{index}.self_attn.q_proj.weight"
        name = overlay["replacement_index"][key]
        old_path, new_path = args.previous / "overlay" / name, output / name
        with safe_open(old_path, framework="pt") as old:
            buffers = {label: old.get_tensor(label) for label in old.keys()}
            original = buffers[key]
            buffers[key] = torch.cat((original[:-RANK - 1], tail))
            temp = new_path.with_suffix(".partial")
            save_file(buffers, temp, metadata={"format": "pt"})
            temp.replace(new_path)
            with safe_open(new_path, framework="pt") as new:
                if set(new.keys()) != set(old.keys()) or new.get_tensor(key).shape != original.shape:
                    raise ValueError(f"Export changed the physical layout at layer {index + 1}")
                for label, tensor in buffers.items():
                    if not new.get_tensor(label).equal(tensor):
                        raise ValueError(f"Export changed an unintended weight: {label}")
                unchanged += len(buffers) - 1
                changed += int(not tail.equal(original[-RANK - 1:]))
        overlay["sha256"][name] = sha256(new_path)
        print("Q calibration exported", index + 1, flush=True)
    audit = {"unchanged_non_q_tensors": unchanged, "changed_q_tails": changed,
             "identical_qk_projection_plans": LAYERS, "identical_ffn_widths": LAYERS}
    digest = sha256(args.output / "construction.json")
    overlay["q_energy_calibration"] = {"previous_overlay_sha256": plan["previous_overlay_sha256"],
                                       "construction_sha256": digest, "physical_audit": audit}
    save(output / "overlay.json", overlay)
    save(args.output / "profile.json", {**plan, "construction_sha256": digest, "physical_audit": audit,
                                       "overlay_sha256": sha256(output / "overlay.json"),
                                       "layers": [row for _, row in replacements.values()]})


@torch.inference_mode()
def run(args):
    original, plan, overlay, docs = freeze(args)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "construction.json"
    if path.exists() and read(path) != plan:
        raise ValueError("The frozen functional Q-energy rule or inputs changed")
    if not path.exists():
        save(path, plan)
    if args.freeze_only:
        return
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", WORKSPACE) != WORKSPACE:
        raise ValueError("Use the frozen deterministic CUDA workspace setting")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    for name in ("mask.safetensors", "q_added.safetensors"):
        shutil.copyfile(args.previous / name, args.output / name)
    for name, digest in original["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed official source file: {name}")
    verify_payload(args.source, original["source_weights"])
    for name, digest in overlay["sha256"].items():
        if sha256(args.previous / "overlay" / name) != digest:
            raise ValueError(f"Changed frozen prior physical tensor shard: {name}")
    model = load_sharded(args.source, original["devices"], original["split_at"])
    if sum(parameter.numel() for parameter in model.parameters()) != original["source_parameters"]:
        raise ValueError("Expected the official dense BF16 teacher")
    batch = torch.tensor([item["ids"] for item in docs], device=original["devices"][0])
    replacements = capture(model, args, overlay, batch)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    export(args, overlay, replacements, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "base-overlay", "base-result", "reference", "previous", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
