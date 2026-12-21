"""Allocate a frozen 32B Q/FFN budget by training-only output sensitivity."""

import argparse
import gc
import hashlib
import math
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from olmo32b_ffn_balanced_pressure import MAX_ADDED, MAX_TOTAL
from olmo32b_ffn_residual_fold import FIT_DOCS, PROBE_DOCS, SELECTION, TRAIN_MANIFEST, hash_ids, snippets
from olmo32b_q_replay_swaps import mask as projection_mask
from olmo32b_refit_q_gram import LAYERS, PARAMETERS, PROJECT, RANK, REPORT, SEED, fit, read
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn import load_variable_sharded
from score_sharded_olmo_qk import TensorShards, source_index, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import CompactProjection

ANCHOR_PARAMS = 31_165_551_616
HIDDEN = 5120
TARGET_FFN_EQUIVALENTS = (ANCHOR_PARAMS - PARAMETERS) // (3 * HIDDEN)
TILE, Q_TILE, Q_OVERHEAD = 16, 48, 64
DOC_TOKENS, PROBES = 256, 2
SIGN_SEED = "drydistill/olmo32b/output-budget-rademacher/v1/"
WORKSPACE = ":4096:8"


def differentiable_projection(projection, hidden):
    weight = projection.weight
    thin = F.linear(hidden, weight[:-1] if projection.diagonal else weight)
    retained = projection.keep.numel()
    projected = thin.new_zeros((*thin.shape[:-1], projection.out_features))
    projected.index_copy_(-1, projection.keep, thin[..., :retained])
    if projection.rank:
        energy = thin[..., retained:].float().square().sum(dim=-1)
        if projection.diagonal:
            energy = energy + hidden.float().square() @ weight[-1].float().square()
        # A zero sketch has a valid zero forward value. Use the norm's zero
        # subgradient there so a masked coordinate cannot produce 0 * infinity.
        zero = energy == 0
        root = energy.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)
        projected[..., projection.energy_slot] = root.to(projected.dtype)
    return projected


def signed_loss(logits, ids, snippet, probe):
    loss = F.cross_entropy(logits.flatten(0, 1).float(), ids.flatten(), reduction="none")
    key = hashlib.sha256(f"{SIGN_SEED}{snippet}/{probe}".encode()).digest()
    generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(key[:8], "big"))
    signs = torch.randint(0, 2, loss.shape, generator=generator).to(loss.device).mul(2).sub(1)
    return (loss * signs).sum() / math.sqrt(len(loss))


def measure(model, ids, docs, ffn_anchor):
    # Each backward measures the derivative of the signed whole-model loss with
    # respect to jointly gating a channel at every position of the document.
    risks = {"q": torch.zeros((3, LAYERS, HIDDEN), dtype=torch.float64),
             "ffn": torch.zeros((3, *ffn_anchor.shape), dtype=torch.float64)}
    embedding = {}
    current = 0

    def embed(_module, _args, output):
        embedding["value"] = output.requires_grad_(True)
        return embedding["value"]

    def watcher(index, role, columns):
        def watch(value):
            saved = value.detach()

            def observe(gradient):
                effect = (saved.float() * gradient.float()).sum(dim=(0, 1)).cpu().double()
                risks[role][current, index, columns] += effect.square()

            value.register_hook(observe)

        return watch

    def attach(index, layer, stack):
        q = watcher(index, "q", slice(None))
        ffn = watcher(index, "ffn", (~ffn_anchor[index]).nonzero().flatten())

        def query(_module, _args, output):
            q(output)

        def intermediate(_module, args):
            ffn(args[0])

        stack.callback(layer.self_attn.q_norm.register_forward_hook(query).remove)
        stack.callback(layer.mlp.down_proj.register_forward_pre_hook(intermediate).remove)

    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(model))
        stack.callback(model.get_input_embeddings().register_forward_hook(embed).remove)
        for index, layer in enumerate(model.model.layers):
            for projection in (layer.self_attn.q_proj, layer.self_attn.k_proj):
                if isinstance(projection, CompactProjection):
                    stack.callback(setattr, projection, "forward", projection.forward)
                    projection.forward = partial(differentiable_projection, projection)
            attach(index, layer, stack)
        for index, (tokens, doc) in enumerate(zip(ids, docs, strict=True)):
            current = min(index // 3, 2)
            logits = model(input_ids=tokens[None, :-1], use_cache=False).logits
            anchor = embedding.pop("value")
            for rep in range(PROBES):
                scalar = signed_loss(logits, tokens[1:], doc["id"], rep)
                grad = torch.autograd.grad(scalar, anchor, retain_graph=rep + 1 < PROBES)[0]
                if not grad.isfinite().all():
                    raise ValueError(f"Nonfinite end-to-end sensitivity for {doc['id']}")
                print("End-to-end VJP", index + 1, rep + 1, doc["id"], float(scalar.detach()), flush=True)
            del grad, anchor, logits, scalar
    divisors = torch.tensor([3, 3, 2], dtype=torch.float64)[:, None, None] * PROBES
    normalized = {role: data / divisors for role, data in risks.items()}
    for role, data in normalized.items():
        if not torch.isfinite(data).all() or bool((data.sum(dim=-1) <= 0).any()):
            raise ValueError(f"Expected finite nonzero {role} sensitivity at every layer and in every group")
    return normalized


def allocate(risks, anchor_ffn, old_q, target_units=TARGET_FFN_EQUIVALENTS // TILE):
    risk = {role: values[:2].amax(dim=0) for role, values in risks.items()}
    ffn_candidates, tile_costs, tile_layers = [], [], []
    for layer, (row, already) in enumerate(zip(risk["ffn"], anchor_ffn, strict=True)):
        cap = min(MAX_ADDED, MAX_TOTAL - int(already.sum())) // TILE * TILE
        candidates = row.masked_fill(already, torch.inf).argsort(stable=True)[:cap].reshape(-1, TILE)
        ffn_candidates.append(candidates)
        tile_costs.append(row[candidates].sum(dim=-1))
        tile_layers.extend([layer] * len(candidates))
    all_ffn = torch.cat(ffn_candidates)
    tile_layers = torch.tensor(tile_layers)
    ffn_cost = torch.cat(tile_costs)
    ffn_order = ffn_cost.argsort(stable=True)
    ffn_prefix = F.pad(ffn_cost[ffn_order].cumsum(dim=0), (1, 0))

    q_idx = old_q.flatten().nonzero().flatten()
    q_values = risk["q"].flatten()[q_idx]
    q_order = q_values.argsort(stable=True)
    q_prefix = F.pad(q_values[q_order].cumsum(dim=0), (1, 0))
    q_options = torch.arange(min(target_units, (len(q_idx) - Q_OVERHEAD) // Q_TILE) + 1)
    ffn_options = target_units - q_options
    admissible = ffn_options <= len(all_ffn)
    if not bool(admissible.any()):
        raise ValueError("No fixed Q/FFN allocation meets the exact physical budget")
    q_options, ffn_options = q_options[admissible], ffn_options[admissible]
    q_counts = Q_OVERHEAD + q_options * Q_TILE
    objective = ffn_prefix[ffn_options] + q_prefix[q_counts]
    choice = int(objective.argmin())

    ffn_winners = ffn_order[:ffn_options[choice]]
    ffn = anchor_ffn.clone()
    ffn[tile_layers[ffn_winners, None], all_ffn[ffn_winners]] = True
    q = torch.zeros_like(old_q)
    q.flatten()[q_idx[q_order[:q_counts[choice]]]] = True
    if (int(q.sum()) - Q_OVERHEAD + 3 * int((ffn & ~anchor_ffn).sum()) != 3 * target_units * TILE
            or bool((q & ~old_q).any()) or bool((anchor_ffn & ~ffn).any())):
        raise ValueError("The computed allocation changed the required nested masks or budget")
    return ffn, q, {"optimization_q_group_count": int(q_options[choice]),
                    "optimization_ffn_group_count": int(ffn_options[choice]),
                    "fitted_group_maximum_objective": float(objective[choice])}


def freeze(args):
    reference = read(args.reference)
    anchor_run = args.anchor / "dual_old_widths"
    anchor_path = anchor_run / "overlay/overlay.json"
    anchor = read(anchor_path)
    old_path = args.previous / "overlay/overlay.json"
    old = read(old_path)
    anchor_result = read(anchor_run / "summary.json")
    old_result = read(args.previous / "summary.json")
    anchor_public = REPORT / "32b_ffn_diagonal_controls_holdout.json"
    old_public = REPORT / "32b_q_ffn_gram_results.json"
    base = read(args.base_result)["holdout"]
    anchor_mask = args.anchor / "dual_old_widths_mask.safetensors"
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or anchor_result != read(anchor_public)["variants"]["dual_old_widths"]
        or not anchor_result["holdout"]["all_cohorts_pass"] or anchor_result["parameters"] != ANCHOR_PARAMS
        or sha256(anchor_path) != anchor_result["overlay_sha256"] or sha256(anchor_mask) != anchor["mask_sha256"]
        or old_result != read(old_public)["result"] or old_result["parameters"] != PARAMETERS
        or old_result["overlay_sha256"] != sha256(old_path)
        or old["mask_sha256"] != sha256(args.previous / "mask.safetensors")
        or old["exchange"]["q_mask_sha256"] != sha256(args.previous / "q_added.safetensors")
        or not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay)
        or old["base_overlay_sha256"] != base["overlay_sha256"] or anchor["base_overlay_sha256"] != base["overlay_sha256"]
        or anchor["projections"] != read(args.base_overlay)["projections"]
    ):
        raise ValueError("The locked accepted anchor or exact same-budget Gram comparator changed")
    selected, provenance = snippets(args.source)
    training = REPORT / "32b_ffn_residual_fold_freeze.json"
    full = [{**{k: v for k, v in row.items() if k != "ids"},
             "role": "fit" if i < FIT_DOCS else "training_partition_probe"} for i, row in enumerate(selected)]
    if read(training)["snippets"] != full:
        raise ValueError("Expected the earlier independently selected eight training snippets")
    docs = [{**row, "prefix_sha256": hash_ids(item["ids"][:DOC_TOKENS])}
            for row, item in zip(full, selected, strict=True)]
    code = (f"scripts/{Path(__file__).name}", "scripts/olmo32b_refit_q_gram.py", "scripts/olmo32b_q_replay_swaps.py",
            "scripts/olmo32b_ffn_balanced_pressure.py", "scripts/olmo32b_ffn_residual_fold.py",
            "scripts/score_olmo32b_ffn.py", "scripts/score_sharded_olmo_qk.py",
            "src/drydistill/query_compact.py", "src/drydistill/olmo_rope.py")
    design = {
        "method": "equal-budget Q/FFN allocation by signed end-to-end empirical output sensitivities on verified 3.313229% anchor",
        "sensitivity": "each candidate channel's signed gate derivative through the actual BF16 anchor and full vocabulary next-token cross entropy, summed over positions before squaring",
        "compact_zero_subgradient": "use the exact deployed compact forward and a zero subgradient at zero sketch energy during the VJP",
        "sign_namespace": SIGN_SEED, "probes_per_document": PROBES, "tokens_per_document": DOC_TOKENS,
        "fit_document_groups": [[0, 1, 2], [3, 4, 5]], "training_probe_document_group": [6, 7],
        "calibration_tokens": FIT_DOCS * DOC_TOKENS, "training_probe_tokens": PROBE_DOCS * DOC_TOKENS,
        "labeled_predictions_per_document": DOC_TOKENS - 1, "native_forwards": FIT_DOCS + PROBE_DOCS,
        "loss_vector_backwards": (FIT_DOCS + PROBE_DOCS) * PROBES, "optimizer_steps": 0,
        "training_probe_used_for_selection": False, "training": provenance, "training_namespace": SELECTION,
        "training_manifest_sha256": sha256(TRAIN_MANIFEST), "training_receipt_sha256": sha256(training), "snippets": docs,
        "criterion": "max of two document groups' mean squared channel-wide output derivatives; minimize additive physical tile sum once",
        "ffn_tile": TILE, "q_budget_tile": Q_TILE, "q_rank_delta_cost_rows": Q_OVERHEAD,
        "q_removed_axis_guard": "any subset of the existing 18,976 Gram extra Q deletions. Keep all mandatory base omissions and K/cache.",
        "ffn_guard": "nested valid 3.313229% FFN mask. Inherit 480 maximum new and 1152 total FFN channel loss per layer.",
        "expected_parameters": PARAMETERS, "maximum_ffn_added_per_layer": MAX_ADDED,
        "maximum_ffn_total_per_layer": MAX_TOTAL, "anchor_parameters": ANCHOR_PARAMS,
        "base_overlay_sha256": sha256(args.base_overlay), "base_result_sha256": sha256(args.base_result),
        "source_sha256": reference["source_files"]["source.json"],
        "original_32b_freeze_sha256": reference["original_development_freeze_sha256"],
        "reference_sha256": sha256(args.reference), "anchor_overlay_sha256": sha256(anchor_path),
        "anchor_ffn_mask_sha256": sha256(anchor_mask), "anchor_result_sha256": sha256(anchor_public),
        "previous_overlay_sha256": sha256(old_path), "previous_result_sha256": sha256(old_public),
        "previous_ffn_mask_sha256": old["mask_sha256"], "previous_q_mask_sha256": old["exchange"]["q_mask_sha256"],
        "deterministic_algorithms": True, "cublas_workspace_config": WORKSPACE,
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "one physical candidate at 4.045168%; both original upper PPL development ratio bounds <=1.02 before the three original holdouts and cached general quality",
    }
    return reference, design, anchor, old, selected


def metrics(risks, anchor, old_ffn, old_q, ffn, q):
    layers = []
    for index in range(LAYERS):
        removed, prior = ffn[index] & ~anchor[index], old_ffn[index] & ~anchor[index]
        row = {"layer": index + 1, "width": int((~ffn[index]).sum()), "new_q_rows": int(q[index].sum()),
               "previous_q_rows": int(old_q[index].sum()), "new_ffn_channels": int(removed.sum()),
               "previous_ffn_channels": int(prior.sum()), "same_added_ffn_channels": int((removed & prior).sum())}
        for g, label in enumerate(("fit_a", "fit_b", "probe")):
            for role, old_mask, new_mask in (("q", old_q[index], q[index]), ("ffn", prior, removed)):
                row[f"{label}_old_{role}_risk"] = float(risks[role][g, index, old_mask].sum())
                row[f"{label}_new_{role}_risk"] = float(risks[role][g, index, new_mask].sum())
        layers.append(row)
    return layers


def export(args, reference, old, base_live, ffn, q, rows):
    overlay = args.output / "overlay"
    overlay.mkdir(exist_ok=True)
    old_dir = args.previous / "overlay"
    with TensorShards(args.source, source_index(args.source)) as source:
        for index in range(LAYERS):
            shard = f"layer-{index + 1:02d}.safetensors"
            device = reference["devices"][int(index >= reference["split_at"])]
            stem = f"model.layers.{index}."
            q_name, q_gain = (stem + "self_attn." + name for name in ("q_proj.weight", "q_norm.weight"))
            k_names = tuple(stem + "self_attn." + name for name in ("k_proj.weight", "k_norm.weight"))
            live = base_live[index] & ~q[index]
            with safe_open(old_dir / shard, framework="pt") as previous:
                dense = source.weight(q_name)
                tail, _ = fit(dense[~live].to(device, dtype=torch.float32),
                              previous.get_slice(q_name)[-RANK - 1:].to(device), SEED + index)
                values = {k: previous.get_tensor(k) for k in k_names}
                values[q_name] = torch.cat((dense[live], tail.cpu()))
                values[q_gain] = source.weight(q_gain).masked_fill(~live, 0)
                for side in ("gate", "up", "down"):
                    name = stem + f"mlp.{side}_proj.weight"
                    full = source.weight(name)
                    values[name] = (full[:, ~ffn[index]] if side == "down" else full[~ffn[index]]).contiguous()
                temp = overlay / f"{shard}.partial"
                save_file(values, temp, metadata={"format": "pt"})
                temp.replace(overlay / shard)
                with safe_open(overlay / shard, framework="pt") as check:
                    if set(check.keys()) != set(previous.keys()) or any(not check.get_tensor(k).equal(v) for k, v in values.items()):
                        raise ValueError(f"Physical Q/FFN weights in {shard} differ from the selected source rows")
            old["sha256"][shard] = sha256(overlay / shard)
            old["projections"]["q"][index] = {"keep": live.nonzero().flatten().tolist(), "rank": RANK + 1, "diagonal": True}
            print("End-to-end exported", index + 1, rows[index]["new_q_rows"], rows[index]["new_ffn_channels"], flush=True)
    old["ffn_widths"] = [row["width"] for row in rows]
    old["added_ffn_parameters_removed"] = 3 * int(ffn.sum()) * HIDDEN
    old["mask_sha256"] = sha256(args.output / "mask.safetensors")
    old["end_to_end_budget"] = {"q_mask_sha256": sha256(args.output / "q_added.safetensors"),
                                "construction_sha256": sha256(args.output / "construction.json")}
    save(overlay / "overlay.json", old)


def run(args):
    reference, design, anchor, old, docs = freeze(args)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "construction.json"
    if protocol.exists() and read(protocol) != design:
        raise ValueError("The frozen end-to-end budget plan changed")
    if not protocol.exists():
        save(protocol, design)
    if args.freeze_only:
        return
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", WORKSPACE) != WORKSPACE:
        raise ValueError("Use the fixed deterministic CUDA workspace")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    anchor_ffn = load_file(args.anchor / "dual_old_widths_mask.safetensors")["remove"]
    old_ffn, old_q = (load_file(args.previous / filename)[name] for filename, name in
                      (("mask.safetensors", "remove"), ("q_added.safetensors", "q_added")))
    base_live = projection_mask(anchor["projections"], "q").flatten(1)
    old_live = projection_mask(old["projections"], "q").flatten(1)
    if (bool((anchor_ffn & ~old_ffn).any()) or not (base_live & ~old_live).equal(old_q)
            or [int(anchor_ffn.sum()), int(old_ffn.sum()), int(old_q.sum())] != [33792, 42848, 18976]):
        raise ValueError("Original Q and FFN masks are not the nested fixed construction")
    for name, digest in reference["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed pinned official source {name}")
    verify_payload(args.source, reference["source_weights"])
    for name, digest in old["sha256"].items():
        if sha256(args.previous / "overlay" / name) != digest:
            raise ValueError(f"Changed previous physical shard {name}")
    model = load_variable_sharded(args.source, reference["devices"], reference["split_at"], args.anchor / "dual_old_widths/overlay")
    if sum(parameter.numel() for parameter in model.parameters()) != ANCHOR_PARAMS:
        raise ValueError("The loaded BF16 gradient anchor has a different parameter count")
    model.requires_grad_(False)
    ids = torch.tensor([row["ids"][:DOC_TOKENS] for row in docs], device=reference["devices"][0])
    risks = measure(model, ids, docs, anchor_ffn)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    risk_path = args.output / "output_risks.safetensors"
    save_file(risks, risk_path)
    ffn, q, budgets = allocate(risks, anchor_ffn, old_q)
    rows = metrics(risks, anchor_ffn, old_ffn, old_q, ffn, q)
    print("End-to-end budget", budgets, flush=True)
    save_file({"remove": ffn}, args.output / "mask.safetensors")
    save_file({"q_added": q}, args.output / "q_added.safetensors")
    with torch.inference_mode(), TensorShards(args.source, source_index(args.source)) as official:
        export(args, reference, old, base_live, ffn, q, rows)
    save(args.output / "profile.json", {**design, **budgets, "layers": rows,
                                       "construction_sha256": sha256(protocol), "risks_sha256": sha256(risk_path),
                                       "overlay_sha256": sha256(args.output / "overlay/overlay.json"),
                                       "q_mask_sha256": sha256(args.output / "q_added.safetensors"),
                                       "mask_sha256": sha256(args.output / "mask.safetensors")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "anchor", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
