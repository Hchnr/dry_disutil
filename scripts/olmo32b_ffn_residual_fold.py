"""Fold a small calibrated FFN residual into the fixed-shape OLMo 3 32B student."""

import argparse
import gc
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from olmo32b_ffn_diagonal_pressure import PARAMETERS
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn import load_variable_sharded
from score_sharded_olmo_qk import TensorShards, source_index, verify_payload
from tokenizers import Tokenizer

from drydistill import olmo_rope
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save

PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/query_compact"
TRAINING = PROJECT / "data/eval/wiki_train.jsonl"
TRAIN_MANIFEST = PROJECT / "data/eval/manifest.json"
SELECTION = "drydistill/olmo32b/ffn-newly-removed-ridge/v1/"
FIT_DOCS, PROBE_DOCS, LENGTH = 6, 2, 512
DONORS, RIDGE, STRENGTH, DONOR_CAP = 4, 0.10, 0.50, 0.10


def load_json(path):
    return json.loads(path.read_text())


def hash_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def snippets(source):
    provenance = load_json(TRAIN_MANIFEST)["wiki_train"]
    if sha256(TRAINING) != provenance["sha256"] or "/wikitext-2-raw-v1/train-" not in provenance["source"]:
        raise ValueError("Expected the pinned WikiText-2 training partition")
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    rows = list(read_jsonl(TRAINING))
    if len(rows) != provenance["items"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The pinned training partition contains missing or repeated IDs")
    ordered = sorted(rows, key=lambda r: (hashlib.sha256((SELECTION + r["id"]).encode()).digest(), r["id"]))
    selected, seen = [], set()
    for row in ordered:
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if len(ids) < LENGTH:
            continue
        digest = hashlib.sha256((SELECTION + "offset/" + row["id"]).encode()).digest()
        at = int.from_bytes(digest[:8], "big") % (len(ids) - LENGTH + 1)
        block = ids[at:at + LENGTH]
        token_hash = hash_ids(block)
        if token_hash in seen:
            continue
        seen.add(token_hash)
        selected.append({"id": row["id"], "offset": at, "sha256": token_hash, "ids": block})
        if len(selected) == FIT_DOCS + PROBE_DOCS:
            break
    if len(selected) != FIT_DOCS + PROBE_DOCS:
        raise ValueError("Insufficient disjoint training snippets for the predeclared budget")
    return selected, provenance


def freeze(args):
    original = load_json(args.reference)
    if sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json"):
        raise ValueError("The original official 32B evaluation reference changed")
    base = load_json(args.base_result)["holdout"]
    prior = load_json(args.previous / "summary.json")
    anchor = load_json(args.anchor / "dual_old_widths/summary.json")
    prior_public = REPORT / "32b_ffn_conditional_group_results.json"
    anchor_public = REPORT / "32b_ffn_diagonal_controls_holdout.json"
    overlay_path = args.previous / "overlay/overlay.json"
    overlay = load_json(overlay_path)
    prior_mask = args.previous / "mask.safetensors"
    anchor_mask = args.anchor / "dual_old_widths_mask.safetensors"
    old_mask_sha = load_json(args.anchor / "dual_old_widths/overlay/overlay.json")["mask_sha256"]
    if (
        not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay)
        or prior != load_json(prior_public)["result"] or prior["parameters"] != PARAMETERS
        or not anchor["holdout"]["all_cohorts_pass"]
        or anchor != load_json(anchor_public)["variants"]["dual_old_widths"]
        or prior["overlay_sha256"] != sha256(overlay_path)
        or overlay["base_overlay_sha256"] != base["overlay_sha256"]
        or overlay["mask_sha256"] != sha256(prior_mask) or sha256(anchor_mask) != old_mask_sha
    ):
        raise ValueError("Expected the independently confirmed anchor and the exact fixed 4.045168% conditional mask")
    selected, provenance = snippets(args.source)
    code = (
        f"scripts/{Path(__file__).name}", "scripts/score_olmo32b_ffn.py", "scripts/score_sharded_olmo_qk.py",
        "src/drydistill/olmo_rope.py", "scripts/olmo32b_ffn_diagonal_pressure.py",
    )
    design = {
        "method": "closed-form donor ridge fold for only the extra deleted channels on one unmodified student forward",
        "training": provenance, "training_manifest_sha256": sha256(TRAIN_MANIFEST),
        "training_namespace": SELECTION, "training_uses_eval_or_holdout": False,
        "snippets": [{**{key: value for key, value in item.items() if key != "ids"},
                      "role": "fit" if i < FIT_DOCS else "training_partition_probe"} for i, item in enumerate(selected)],
        "tokens_per_snippet": LENGTH, "calibration_tokens": FIT_DOCS * LENGTH,
        "training_partition_probe_tokens": PROBE_DOCS * LENGTH,
        "maximum_unique_input_tokens": (FIT_DOCS + PROBE_DOCS) * LENGTH,
        "student_native_forward_passes": 1, "model_backward_passes": 0,
        "donors_per_deleted_channel": DONORS, "selection": "fit-only highest absolute uncentered activation cosine",
        "ridge": RIDGE, "fold_strength": STRENGTH, "maximum_relative_donor_weight_update": DONOR_CAP,
        "expected_parameters": PARAMETERS, "widths": overlay["ffn_widths"],
        "base_overlay_sha256": sha256(args.base_overlay), "base_result_sha256": sha256(args.base_result),
        "source_sha256": sha256(args.source / "source.json"),
        "original_32b_freeze_sha256": original["original_development_freeze_sha256"],
        "previous_physical_overlay_sha256": sha256(overlay_path), "previous_mask_sha256": sha256(prior_mask),
        "anchor_mask_sha256": sha256(anchor_mask), "previous_scores_sha256": sha256(prior_public),
        "anchor_scores_sha256": sha256(anchor_public),
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "one fixed BF16 fold; both original development paired PPL ratio upper bounds <=1.02 before holdout",
    }
    return original, design, selected, prior_mask, anchor_mask


def fit_donors(retained, removed, fit_tokens):
    x, y = retained[:fit_tokens].float(), removed[:fit_tokens].float()
    x_norm = x.norm(dim=0).clamp_min(1e-12)
    y_norm = y.norm(dim=0).clamp_min(1e-12)
    cosine = (x.T @ y) / (x_norm[:, None] * y_norm)
    donors = cosine.abs().T.argsort(dim=1, descending=True, stable=True)[:, :DONORS]
    features = (x[:, donors] / x_norm[donors]).permute(1, 0, 2).contiguous()
    targets = (y / y_norm).T.unsqueeze(-1)
    gram = features.transpose(1, 2) @ features
    gram.diagonal(dim1=1, dim2=2).add_(RIDGE)
    direction = torch.linalg.solve(gram, features.transpose(1, 2) @ targets).squeeze(-1)
    coefficients = direction * y_norm[:, None] / x_norm[donors]
    columns, inverse = donors.flatten().unique(sorted=True, return_inverse=True)
    matrix = coefficients.new_zeros((donors.shape[0], len(columns)))
    matrix.scatter_(1, inverse.reshape_as(donors), coefficients)
    if not torch.isfinite(matrix).all():
        raise ValueError("Nonfinite fixed ridge projection against retained activations")
    return columns, matrix


def measured_rms(kept_output, missing_output, prediction, norm):
    wanted = norm(kept_output + missing_output)
    return (wanted - norm(kept_output)).square(), (wanted - norm(kept_output + prediction)).square()


def fit_layer(mlp, norm, retained, omitted, original_output, down, fit_tokens):
    columns, mapping = fit_donors(retained, omitted, fit_tokens)
    original = mlp.down_proj.weight[:, columns].float()
    adjustment = (down @ mapping) * STRENGTH
    maximum = DONOR_CAP * original.norm(dim=0)
    scale = (maximum / adjustment.norm(dim=0).clamp_min(1e-30)).clamp_max(1)
    folded = (original + adjustment * scale).to(torch.bfloat16)
    changed = (folded.float() != original).any(0)
    columns, folded = columns[changed], folded[:, changed]
    effective = folded.float() - original[:, changed]
    residual = omitted.float() @ down.T
    prediction = retained[:, columns].float() @ effective.T
    base = original_output.flatten(0, 1).float()
    before_rms, after_rms = measured_rms(base, residual, prediction, norm)
    before, after = residual.square(), (residual - prediction).square()
    metrics = {}
    for pos, indices in (("fit", slice(0, fit_tokens)), ("probe", slice(fit_tokens, None))):
        metrics[pos] = {
            "pre_rms_before": float(before[indices].sum()), "pre_rms_after": float(after[indices].sum()),
            "post_rms_before": float(before_rms[indices].sum()), "post_rms_after": float(after_rms[indices].sum()),
        }
    return columns.cpu(), folded.cpu(), {
        "newly_deleted": omitted.shape[1], "donor_columns": len(columns),
        "relative_update": float(effective.norm() / torch.linalg.vector_norm(mlp.down_proj.weight, dtype=torch.float32)),
        "clipped_donor_candidates": int((scale < 1).sum()), "metrics": metrics,
    }


def capture(model, source, ids, new_only):
    storage, diagnostics = {}, {}
    reference_inputs = {}
    fit_tokens = FIT_DOCS * LENGTH

    def attach_handles(i, block, weights, stack):
        mlp = block.mlp
        donor_target = torch.where(new_only[i])[0]
        if not len(donor_target):
            raise ValueError(f"The fixed nested budget unexpectedly adds no deletion at layer {i + 1}")

        def take_input(_module, arguments):
            reference_inputs[i] = arguments[0]

        def observe(_module, arguments, output):
            device = mlp.down_proj.weight.device
            hidden = reference_inputs.pop(i).to(device)
            names = {side: f"model.layers.{i}.mlp.{side}_proj.weight" for side in ("gate", "up", "down")}
            gate, up = (weights.weight(names[side])[donor_target].to(device) for side in ("gate", "up"))
            down = weights.weight(names["down"])[:, donor_target].to(device).float()
            omitted = (mlp.act_fn(F.linear(hidden, gate)) * F.linear(hidden, up)).flatten(0, 1)
            retained = arguments[0].flatten(0, 1)
            indices, folded, summary = fit_layer(
                mlp, block.post_feedforward_layernorm, retained, omitted, output, down, fit_tokens
            )
            storage[i] = (indices, folded)
            diagnostics[i] = {"layer": i + 1, "width": mlp.down_proj.in_features, **summary}
            print("Calibrated retained FFN columns", i + 1, summary["newly_deleted"], summary["donor_columns"], flush=True)

        stack.callback(mlp.register_forward_pre_hook(take_input).remove)
        stack.callback(mlp.down_proj.register_forward_hook(observe).remove)

    with ExitStack() as stack:
        weights = stack.enter_context(TensorShards(source, source_index(source)))
        stack.enter_context(olmo_rope.olmo_layer_rope(model, enabled=True))
        for i, block in enumerate(model.model.layers):
            attach_handles(i, block, weights, stack)
        model.model(input_ids=ids, use_cache=False)
    if reference_inputs or set(storage) != set(range(model.config.num_hidden_layers)):
        raise ValueError("The single native calibration forward did not observe all FFN layers")
    return storage, list(diagnostics.values())


def export(args, repairs, diagnostics, design):
    old = args.previous / "overlay"
    current = args.output / "overlay"
    current.mkdir(parents=True, exist_ok=True)
    desc = load_json(old / "overlay.json")
    physical = {"identical_qk_bf16": 0, "identical_gate_up_bf16": 0, "folded_down_bf16": 0}
    for i, (indices, converted) in repairs.items():
        name = f"layer-{i + 1:02d}.safetensors"
        if sha256(old / name) != desc["sha256"][name]:
            raise ValueError(f"Starting artifact changed after the native forward at layer {i + 1}")
        with safe_open(old / name, framework="pt") as src:
            keys = tuple(src.keys())
            members = {key: src.get_tensor(key) for key in keys}
            down_key = f"model.layers.{i}.mlp.down_proj.weight"
            original = members[down_key]
            updated = original.clone()
            updated[:, indices] = converted
            members[down_key] = updated
            temp = current / f"{name}.partial"
            save_file(members, temp, metadata={"format": "pt"})
            temp.replace(current / name)
            with safe_open(current / name, framework="pt") as saved:
                for key in keys:
                    before, after = src.get_tensor(key), saved.get_tensor(key)
                    if before.shape != after.shape or before.dtype != torch.bfloat16 or after.dtype != torch.bfloat16:
                        raise ValueError(f"A physical FFN/Q/K tensor changed shape or dtype: {key}")
                    if key == down_key:
                        changed = torch.where((before != after).any(0))[0]
                        if not changed.equal(indices):
                            raise ValueError(f"Unexpected changed down columns: {key}")
                        physical["folded_down_bf16"] += int(len(changed) > 0)
                    else:
                        if not before.equal(after):
                            raise ValueError(f"Unexpected change in a frozen BF16 weight: {key}")
                        kind = "identical_gate_up_bf16" if ".mlp." in key else "identical_qk_bf16"
                        physical[kind] += 1
        desc["sha256"][name] = sha256(current / name)
    desc["residual_fold"] = {
        "construction_sha256": sha256(args.output / "construction.json"),
        "previous_overlay_sha256": design["previous_physical_overlay_sha256"],
        "physical_audit": physical,
    }
    save(current / "overlay.json", desc)
    save(args.output / "fit_diagnostics.json", {"physical_audit": physical, "layers": diagnostics})


@torch.inference_mode()
def run(args):
    original, design, selected, prior_mask, anchor_mask = freeze(args)
    for name, digest in original["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed official source file {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "construction.json"
    if protocol.exists() and load_json(protocol) != design:
        raise ValueError("The predeclared calibration or physical comparator changed")
    if not protocol.exists():
        save(protocol, design)
    if args.freeze_only:
        return
    verify_payload(args.source, original["source_weights"])
    model = load_variable_sharded(args.source, original["devices"], original["split_at"], args.previous / "overlay")
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("The starting BF16 checkpoint has a different parameter count")
    old, fixed = (load_file(path)["remove"] for path in (prior_mask, anchor_mask))
    new_only = old & ~fixed
    if bool((fixed & ~old).any()) or int(new_only.sum()) != 15_360:
        raise ValueError("The calibration can target only the fixed 15,360 newly removed channels")
    ids = torch.tensor([item["ids"] for item in selected], device=original["devices"][0])
    repairs, diagnostics = capture(model, args.source, ids, new_only)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    export(args, repairs, diagnostics, design)
    path = args.output / "mask.safetensors"
    path.unlink(missing_ok=True)
    path.hardlink_to(prior_mask)
    save(args.output / "profile.json", {**design, "mask_sha256": sha256(path),
         "layers": diagnostics, "construction_sha256": sha256(protocol),
         "fit_diagnostics_sha256": sha256(args.output / "fit_diagnostics.json"),
         "folded_overlay_sha256": sha256(args.output / "overlay/overlay.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "anchor", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
