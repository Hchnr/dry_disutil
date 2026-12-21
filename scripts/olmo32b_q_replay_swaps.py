"""Exchange same-head Q axes using training-only native RoPE logit replay."""

import argparse
import gc
import os
import shutil
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from olmo32b_ffn_residual_fold import FIT_DOCS, LENGTH, PROBE_DOCS, SELECTION, TRAIN_MANIFEST, snippets
from olmo32b_q_ffn_diagonal_exchange import DIRECT_LIMIT
from olmo32b_refit_q_gram import LAYERS, PARAMETERS, PROJECT, RANK, REPORT, SEED, fit, read
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_sharded_olmo_qk import REPO, REVISION, TensorShards, load_sharded, source_index, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

LAGS = (0, 1, 8, 32, 128)
HEAD, N_Q, N_K = 128, 40, 8
GQA = N_Q // N_K
POS = np.arange(HEAD)
PARTNER = (POS + HEAD // 2) % HEAD
GROUPS = (slice(0, 3), slice(3, 6), slice(6, 8))
WORKSPACE = ":4096:8"


def mask(plans, side):
    out = torch.zeros((LAYERS, N_Q if side == "q" else N_K, HEAD), dtype=torch.bool)
    for row, plan in zip(out, plans[side], strict=True):
        row.flatten()[plan["keep"]] = True
    return out


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def replay(q, k, cosine, sine, k_keep, scale):
    """One covariance per head and group, over identical causal position pairs."""
    query = q.float().unflatten(-1, (N_Q, HEAD))
    keys = k.float().unflatten(-1, (N_K, HEAD)) * k_keep
    cosine, sine = cosine.float().unsqueeze(2), sine.float().unsqueeze(2)
    rotated_key = keys * cosine + rotate_half(keys) * sine
    turn_key = rotate_half(rotated_key)
    gram = torch.zeros((len(GROUPS), N_Q, HEAD, HEAD), dtype=torch.float32, device=query.device)
    for lag in LAGS:
        # R(query position)^T R(key position) is applied to the shared retained K.
        end = query.shape[1] - lag
        q_c, q_s = cosine[:, lag:], sine[:, lag:]
        paired_key = rotated_key[:, :end] * q_c - turn_key[:, :end] * q_s
        factors = query[:, lag:] * paired_key.repeat_interleave(GQA, dim=2) * scale
        for group, block in zip(gram, GROUPS, strict=True):
            matrix = factors[block].permute(2, 0, 1, 3).reshape(N_Q, -1, HEAD)
            group.add_(matrix.mT @ matrix)
    return gram.cpu().double().numpy()


def weight_scores(moments, base, keep_k):
    q, qg = [moments[key].double().reshape(LAYERS, N_Q, HEAD).numpy() for key in ("q", "q_gain")]
    k, kg = [moments[key].double().reshape(LAYERS, N_K, HEAD).numpy() for key in ("k", "k_gain")]
    k_plane = (k * kg**2 * keep_k.numpy()).reshape(LAYERS, N_K, 2, HEAD // 2).sum(axis=2)
    repeated = np.tile(np.repeat(k_plane, GQA, axis=1), (1, 1, 2))
    vo = moments["vo"].double().numpy().clip(0.25, 4)
    direct = q * qg**2 * repeated * vo[..., None]
    direct /= (direct * base.numpy()).sum((1, 2), keepdims=True)
    return q / q.sum((1, 2), keepdims=True), direct, vo


def select_layer(old, base, cov, raw, weighted):
    live = old.copy()
    mandatory = ~base
    slot = np.flatnonzero(mandatory)[0]
    old_extra = base & ~old
    current_direct = weighted[old_extra].sum()
    swaps = same_plane_swaps = 0
    diagonal = np.diagonal(cov[:2], axis1=-2, axis2=-1)
    for head in range(N_Q):
        restores = np.flatnonzero(old_extra[head])
        drops = np.flatnonzero(old[head] & (head * HEAD + POS > slot))
        if not len(restores) or not len(drops):
            continue
        r, d = restores[:, None], drops[None, :]
        local = live[head]
        g = cov[:2, head]
        diag = diagonal[:, head]
        c = g @ ~local
        scale = diag.sum(axis=-1).clip(1e-30)
        legal = (raw[head, d] <= raw[head, r]) & (diag[:, d] < diag[:, r]).all(axis=0)
        change_direct = weighted[head, d] - weighted[head, r]
        is_same = PARTNER[r] == d
        for same_first in (True, False):
            while True:
                signed_delta = 2 * (c[:, d] - c[:, r]) + diag[:, d] + diag[:, r] - 2 * g[:, r, d]
                allowed = (legal & (~local[r]) & local[d] & (is_same == same_first)
                           & (is_same | (local[PARTNER[r]] & local[PARTNER[d]]))
                           & (current_direct + change_direct <= DIRECT_LIMIT + 1e-15)
                           & (signed_delta < 0).all(axis=0))
                gain = np.where(allowed, (-signed_delta / scale[:, None, None]).min(axis=0), -1)
                i, j = np.unravel_index(gain.argmax(), gain.shape)
                if gain[i, j] < 0:
                    break
                ri, di = restores[i], drops[j]
                local[ri], local[di] = True, False
                current_direct += change_direct[i, j]
                c += g[:, :, di] - g[:, :, ri]
                swaps += 1
                same_plane_swaps += int(same_first)
    if (
        np.any(live & mandatory) or np.any(live.sum(axis=1) != old.sum(axis=1))
        or np.flatnonzero(~live)[0] != slot or np.any(live.reshape(N_Q, 2, -1).any(axis=1) != old.reshape(N_Q, 2, -1).any(axis=1))
        or raw[base & ~live].sum() > raw[old_extra].sum() + 1e-14
        or weighted[base & ~live].sum() > DIRECT_LIMIT + 1e-14
        or swaps != np.count_nonzero(live & ~old)
    ):
        raise ValueError("A replay swap changed a protected plane, budget, or moment bound")
    return live, swaps, same_plane_swaps


def measurement(cov, old, new, vo):
    pairs = sum(LENGTH - lag for lag in LAGS)
    out = {}
    for label, observations, group in zip(("fit_a", "fit_b", "probe"), (3, 3, 2), cov, strict=True):
        def error(live):
            dropped = (~live).astype(np.float64)
            lost = np.einsum("hi,hij,hj->h", dropped, group, dropped).clip(0)
            return float((lost * vo).sum() / (vo.sum() * observations * pairs))

        out[f"{label}_before_mean_square"] = error(old)
        out[f"{label}_after_mean_square"] = error(new)
    return out


def freeze(args):
    reference = read(args.reference)
    prior_path = args.previous / "overlay/overlay.json"
    prior = read(args.previous / "summary.json")
    published = REPORT / "32b_q_ffn_gram_results.json"
    overlay = read(prior_path)
    pin = read(args.base_result)["holdout"]
    q_mask = sha256(args.previous / "q_added.safetensors")
    with safe_open(args.moments, framework="pt") as store:
        moment_meta = store.metadata()
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or prior != read(published)["result"] or prior["parameters"] != PARAMETERS
        or prior["overlay_sha256"] != sha256(prior_path)
        or overlay["mask_sha256"] != sha256(args.previous / "mask.safetensors")
        or overlay["exchange"]["q_mask_sha256"] != q_mask
        or not pin["all_cohorts_pass"] or pin["overlay_sha256"] != sha256(args.base_overlay)
        or overlay["base_overlay_sha256"] != pin["overlay_sha256"]
        or (moment_meta["repo"], moment_meta["revision"]) != (REPO, REVISION)
        or moment_meta["original_freeze_sha256"] != reference["original_development_freeze_sha256"]
        or moment_meta["source_sha256"] != reference["source_files"]["source.json"]
        or moment_meta["calibration_tokens"] != "0"
    ):
        raise ValueError("The frozen 32B masks, weight moments, or comparator changed")
    selected, provenance = snippets(args.source)
    docs = [{**{k: v for k, v in item.items() if k != "ids"},
             "role": "fit" if i < FIT_DOCS else "training_partition_probe"} for i, item in enumerate(selected)]
    training = REPORT / "32b_ffn_residual_fold_freeze.json"
    if read(training)["snippets"] != docs:
        raise ValueError("Expected the same eight frozen training snippets")
    code = (f"scripts/{Path(__file__).name}", "scripts/olmo32b_refit_q_gram.py", "scripts/olmo32b_ffn_residual_fold.py",
            "scripts/olmo32b_q_ffn_diagonal_exchange.py", "scripts/score_olmo32b_ffn.py",
            "scripts/score_sharded_olmo_qk.py", "src/drydistill/query_compact.py", "src/drydistill/olmo_rope.py")
    design = {
        "method": "one deterministic same-head Q-axis exchange from phase-aware teacher logit replay",
        "training": provenance, "training_namespace": SELECTION, "training_manifest_sha256": sha256(TRAIN_MANIFEST),
        "training_receipt_sha256": sha256(training), "snippets": docs, "fit_document_groups": [[0, 1, 2], [3, 4, 5]],
        "training_probe_document_group": [6, 7], "token_lags": list(LAGS), "pairs": "all in-document causal pairs at each fixed lag",
        "calibration_tokens": FIT_DOCS * LENGTH, "training_probe_tokens": PROBE_DOCS * LENGTH,
        "teacher_decoder_forward_batches": 1, "model_backward_passes": 0, "training_probe_used_for_selection": False,
        "sensitivity": "signed sum of omitted Q raw-axis score terms with old masked shared K and native per-layer RoPE, plus each axis's squared contribution",
        "exchange": "same-plane first, then live-to-live cross-plane in the same head; improve axis risk and signed masked score MSE in both training groups; maximize worst group normalized signed gain at each swap",
        "guards": "retain every mandatory base Q omission, already-active Q plane, fixed Q energy slot, and head width. Weight Q second-moment loss cannot rise. Preserve original layer VO-weighted direct budget.",
        "direct_budget": DIRECT_LIMIT, "gram_sketch": "refit rank16 plus diagonal using the previous frozen method on changed layers",
        "deterministic_algorithms": True, "cublas_workspace_config": WORKSPACE, "expected_parameters": PARAMETERS,
        "base_overlay_sha256": sha256(args.base_overlay), "base_result_sha256": sha256(args.base_result),
        "source_sha256": reference["source_files"]["source.json"],
        "original_32b_freeze_sha256": reference["original_development_freeze_sha256"],
        "reference_sha256": sha256(args.reference), "previous_overlay_sha256": sha256(prior_path),
        "previous_result_sha256": sha256(published), "previous_q_mask_sha256": q_mask,
        "mask_sha256": overlay["mask_sha256"], "moments_sha256": sha256(args.moments),
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "one same-parameter physical candidate; both original upper PPL development ratio bounds <=1.02 before three original holdouts and cached general quality",
    }
    return reference, design, overlay, selected


def capture(net, ids, before, base, keep_k, scores):
    q_moment, weight_direct, vo = scores
    selections = {}

    def attach(index, stack):
        attn = net.model.layers[index].self_attn
        observed = {}

        def positions(_layer, _args, kwargs):
            observed["rope"] = kwargs["position_embeddings"]

        def query(_norm, _args, q):
            observed["q"] = q

        def key(_norm, _args, k):
            q = observed.pop("q")
            cos, sin = (value.to(k.device) for value in observed.pop("rope"))
            cov = replay(q, k, cos, sin, keep_k[index].to(k.device), attn.scaling)
            old = before[index].numpy()
            new, swaps, same = select_layer(old, base[index].numpy(), cov, q_moment[index], weight_direct[index])
            row = {"layer": index + 1, "swaps": swaps, "same_plane_swaps": same,
                   **measurement(cov, old, new, vo[index])}
            selections[index] = (torch.from_numpy(new).flatten(), row)
            print("Q replay", index + 1, swaps, same, row["probe_before_mean_square"],
                  row["probe_after_mean_square"], flush=True)

        stack.callback(attn.register_forward_pre_hook(positions, with_kwargs=True).remove)
        stack.callback(attn.q_norm.register_forward_hook(query).remove)
        stack.callback(attn.k_norm.register_forward_hook(key).remove)

    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(net))
        for index in range(LAYERS):
            attach(index, stack)
        net.model(input_ids=ids, use_cache=False)
    if len(selections) != LAYERS or not any(row["swaps"] for _, row in selections.values()):
        raise ValueError("The frozen replay found no feasible Q swaps or missing layers")
    return selections


def export(args, overlay, source, selections, design, reference):
    output = args.output / "overlay"
    output.mkdir(exist_ok=True)
    unchanged = 0
    for index, (keep, row) in selections.items():
        stem = f"model.layers.{index}.self_attn."
        key, gain = stem + "q_proj.weight", stem + "q_norm.weight"
        shard = overlay["replacement_index"][key]
        prior, target = args.previous / "overlay" / shard, output / shard
        row["width"] = overlay["ffn_widths"][index]
        if not row["swaps"]:
            if not target.exists():
                target.hardlink_to(prior)
            if sha256(target) != overlay["sha256"][shard]:
                raise ValueError(f"Changed frozen unmodified shard {target}")
            continue
        device = reference["devices"][int(index >= reference["split_at"])]
        dense = source.weight(key)
        with safe_open(prior, framework="pt") as old:
            values = {name: old.get_tensor(name) for name in old.keys()}
            tail, diagnostics = fit(dense[~keep].to(device, dtype=torch.float32),
                                    values[key][-RANK - 1:].to(device), SEED + index)
            original_shape = values[key].shape
            values[key] = torch.cat((dense[keep], tail.cpu()))
            values[gain] = source.weight(gain).masked_fill(~keep, 0)
            if values[key].shape != original_shape:
                raise ValueError("A same-budget Q switch changed physical projection dimensions")
            temp = target.with_suffix(".partial")
            save_file(values, temp, metadata={"format": "pt"})
            temp.replace(target)
            with safe_open(target, framework="pt") as new:
                if set(new.keys()) != set(old.keys()) or not new.get_tensor(key).equal(values[key]) or not new.get_tensor(gain).equal(values[gain]):
                    raise ValueError("Exported Q values or gain differ from the planned data")
                for label in set(values) - {key, gain}:
                    if not new.get_tensor(label).equal(old.get_tensor(label)):
                        raise ValueError(f"A non-Q tensor changed: {label}")
                    unchanged += 1
            row.update(diagnostics)
        overlay["sha256"][shard] = sha256(target)
        overlay["projections"]["q"][index]["keep"] = keep.nonzero().flatten().tolist()
        print("Q replay exported", index + 1, row["swaps"], flush=True)
    audit = {"verified_non_q_tensors_on_changed_layers": unchanged, "same_shape_and_active_planes": LAYERS,
             "unchanged_k_and_ffn_plans": LAYERS, "layers_with_swaps": sum(row["swaps"] > 0 for _, row in selections.values())}
    overlay["q_replay_swaps"] = {"previous_overlay_sha256": design["previous_overlay_sha256"],
                                 "q_mask_sha256": sha256(args.output / "q_added.safetensors"), "physical_audit": audit}
    save(output / "overlay.json", overlay)
    save(args.output / "profile.json", {**design, "construction_sha256": sha256(args.output / "construction.json"),
                                       "overlay_sha256": sha256(output / "overlay.json"), "physical_audit": audit,
                                       "q_mask_sha256": overlay["q_replay_swaps"]["q_mask_sha256"],
                                       "layers": [row for _, row in selections.values()]})


@torch.inference_mode()
def run(args):
    reference, design, overlay, docs = freeze(args)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "construction.json"
    if path.exists() and read(path) != design:
        raise ValueError("The frozen replay rule or inputs changed")
    if not path.exists():
        save(path, design)
    if args.freeze_only:
        return
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", WORKSPACE) != WORKSPACE:
        raise ValueError("Use the pinned deterministic CUDA workspace")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    anchor = read(args.base_overlay)["projections"]
    before, base, keep_k = mask(overlay["projections"], "q"), mask(anchor, "q"), mask(anchor, "k")
    prior_mask = load_file(args.previous / "q_added.safetensors")["q_added"]
    if not (base & ~before).flatten(1).equal(prior_mask) or overlay["projections"]["k"] != anchor["k"]:
        raise ValueError("The existing missing Q axes and physical K receipt disagree")
    for name, digest in reference["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed pinned official source {name}")
    verify_payload(args.source, reference["source_weights"])
    for name, digest in overlay["sha256"].items():
        if sha256(args.previous / "overlay" / name) != digest:
            raise ValueError(f"Changed previous physical shard {name}")
    net = load_sharded(args.source, reference["devices"], reference["split_at"])
    if sum(p.numel() for p in net.parameters()) != reference["source_parameters"]:
        raise ValueError("Expected the official dense teacher")
    ids = torch.tensor([doc["ids"] for doc in docs], device=reference["devices"][0])
    new = capture(net, ids, before, base, keep_k, weight_scores(load_file(args.moments), base, keep_k))
    del net
    gc.collect()
    torch.cuda.empty_cache()
    shutil.copyfile(args.previous / "mask.safetensors", args.output / "mask.safetensors")
    q_added = base.flatten(1) & ~torch.stack([new[i][0] for i in range(LAYERS)])
    if not q_added.sum(dim=1).equal(prior_mask.sum(dim=1)):
        raise ValueError("A Q swap changed a layer budget")
    save_file({"q_added": q_added}, args.output / "q_added.safetensors")
    with TensorShards(args.source, source_index(args.source)) as official:
        export(args, overlay, official, new, design, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "previous", "moments", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
