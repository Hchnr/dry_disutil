"""Gate fixed-width FFN swaps on new training-partition document probes."""

import argparse
import gc
import hashlib
import os
import shutil
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import torch
from olmo32b_end_to_end_budget import ANCHOR_PARAMS, DOC_TOKENS, PROBES, WORKSPACE, differentiable_projection, signed_loss
from olmo32b_ffn_residual_fold import TRAINING, TRAIN_MANIFEST, hash_ids, snippets
from olmo32b_refit_q_gram import LAYERS, PARAMETERS, PROJECT, REPORT, read
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn import load_variable_sharded
from score_sharded_olmo_qk import TensorShards, source_index, verify_payload
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import CompactProjection

FIT, PROBE = 8, 4
POOL, MAX_SWAP, SWAP_DIVISOR = 16, 8, 16
SELECTION = "drydistill/olmo32b/ffn-robust-prior/v1/"
BOOT_SEED, BOOT_DRAWS = 32_321, 256
IMPROVEMENT, FIT_SIGNS, FIT_PAIRED_SIGNS, PROBE_SIGNS = 0.01, 7, 6, 3


def choose_docs(source):
    previous, provenance = snippets(source)
    excluded = {row["id"] for row in previous}
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    rows = (row for row in read_jsonl(TRAINING) if row["id"] not in excluded)
    ordered = sorted(rows, key=lambda row: (hashlib.sha256((SELECTION + row["id"]).encode()).digest(), row["id"]))
    selected, used = [], {hash_ids(row["ids"][:DOC_TOKENS]) for row in previous}
    for row in ordered:
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if len(tokens) < DOC_TOKENS:
            continue
        digest = hashlib.sha256((SELECTION + "offset/" + row["id"]).encode()).digest()
        offset = int.from_bytes(digest[:8], "big") % (len(tokens) - DOC_TOKENS + 1)
        ids = tokens[offset:offset + DOC_TOKENS]
        fingerprint = hash_ids(ids)
        if fingerprint not in used:
            used.add(fingerprint)
            selected.append({"id": row["id"], "offset": offset, "sha256": fingerprint, "ids": ids})
        if len(selected) == FIT + PROBE:
            return selected, provenance, sorted(excluded)
    raise ValueError("The frozen independent training split does not have twelve eligible snippets")


def capture(model, anchor, docs, device):
    data = torch.zeros((FIT + PROBE, PROBES, *anchor.shape), dtype=torch.float32)
    current = probe = 0
    embedding = {}

    def embed(_layer, _args, output):
        embedding["value"] = output.requires_grad_(True)
        return embedding["value"]

    def attach(index):
        keep = (~anchor[index]).nonzero().flatten()

        def observe(_layer, inputs):
            value = inputs[0].detach()

            def gradient(g):
                data[current, probe, index, keep] = (value.float() * g.float()).sum((0, 1)).cpu()

            inputs[0].register_hook(gradient)

        return model.model.layers[index].mlp.down_proj.register_forward_pre_hook(observe)

    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(model))
        stack.callback(model.get_input_embeddings().register_forward_hook(embed).remove)
        for i, layer in enumerate(model.model.layers):
            for p in (layer.self_attn.q_proj, layer.self_attn.k_proj):
                if isinstance(p, CompactProjection):
                    stack.callback(setattr, p, "forward", p.forward)
                    p.forward = partial(differentiable_projection, p)
            stack.callback(attach(i).remove)
        for current, doc in enumerate(docs):
            ids = torch.tensor(doc["ids"], device=device)
            logits = model(input_ids=ids[None, :-1], use_cache=False).logits
            hidden = embedding.pop("value")
            for probe in range(PROBES):
                loss = signed_loss(logits, ids[1:], doc["id"], probe)
                value = torch.autograd.grad(loss, hidden, retain_graph=probe + 1 < PROBES)[0]
                if not value.isfinite().all():
                    raise ValueError("A native FFN sensitivity pass became nonfinite")
                print("Robust FFN VJP", current + 1, probe + 1, doc["id"], float(loss.detach()), flush=True)
            del value, loss, hidden, logits
    if not data.isfinite().all() or bool((data.square().sum((1, 3)) <= 0).any()):
        raise ValueError("Missing or nonfinite native FFN sensitivity")
    return data


def bootstrap():
    rng = np.random.default_rng(BOOT_SEED)
    indices = rng.integers(0, FIT, size=(BOOT_DRAWS, FIT))
    return np.eye(FIT)[indices].mean(axis=1)


def select_layer(effects, anchor, prior, weights):
    removable = prior & ~anchor
    cap = min(MAX_SWAP, np.count_nonzero(removable) // SWAP_DIVISOR)
    if cap == 0:
        return prior.copy(), []
    risk = np.square(effects).mean(axis=1)
    diag_normalizer = risk[:, removable].sum(axis=1).clip(1e-30)
    rank = np.median(risk / diag_normalizer[:, None], axis=0)
    old = np.flatnonzero(removable)
    live = np.flatnonzero(~prior)
    undo = old[np.argsort(-rank[old], kind="stable")[:POOL]]
    add = live[np.argsort(rank[live], kind="stable")[:POOL]]
    change = effects[:, :, add][:, :, None, :] - effects[:, :, undo][:, :, :, None]
    diag_gain = (risk[:, undo, None] - risk[:, None, add]) / diag_normalizer[:, None, None]
    base = effects[:, :, removable].sum(axis=-1)
    paired_normalizer = np.square(base).mean(axis=1).clip(diag_normalizer / len(old))
    result, swaps = prior.copy(), []
    for _ in range(cap):
        whole_gain = (np.square(base).mean(axis=1)[:, None, None]
                      - np.square(base[:, :, None, None] + change).mean(axis=1)) / paired_normalizer[:, None, None]
        good = ((diag_gain > 0).sum(axis=0) >= FIT_SIGNS) & ((whole_gain > 0).sum(axis=0) >= FIT_PAIRED_SIGNS)
        good &= result[undo, None] & ~result[None, add]
        left, right = np.where(good)
        if not len(left):
            break
        diag_low = np.quantile(weights @ diag_gain[:, left, right], 0.05, axis=0)
        whole_low = np.quantile(weights @ whole_gain[:, left, right], 0.05, axis=0)
        score = np.minimum(diag_low, whole_low)
        best = int(score.argmax())
        if score[best] <= 0:
            break
        i, j = left[best], right[best]
        r, d = undo[i], add[j]
        result[r], result[d] = False, True
        base += change[:, :, i, j]
        swaps.append({"restored": int(r), "removed": int(d), "diagonal_bootstrap_lower": float(diag_low[best]),
                      "coherent_bootstrap_lower": float(whole_low[best])})
    return result, swaps


def diagnose(effects, before, anchor):
    fit_weights = bootstrap()
    swaps = []
    chosen = []
    for index in range(LAYERS):
        data = effects[:FIT, :, index].numpy().astype(np.float64)
        new, changes = select_layer(data, anchor[index].numpy(), before[index].numpy(), fit_weights)
        swaps.append({"layer": index + 1, "swaps": changes})
        chosen.append(torch.from_numpy(new))
    picked = torch.stack(chosen)
    if not picked.sum(dim=-1).equal(before.sum(dim=-1)) or bool((anchor & ~picked).any()):
        raise ValueError("The prior-shaped swaps failed to preserve each physical width or the nested anchor")
    previous, current = before & ~anchor, picked & ~anchor
    old_diag = new_diag = old_pair = new_pair = None
    for index in range(LAYERS):
        block = effects[:, :, index].double()
        old, new = block[:, :, previous[index]], block[:, :, current[index]]
        metrics = [old.square().sum(-1).mean(-1), new.square().sum(-1).mean(-1),
                   old.sum(-1).square().mean(-1), new.sum(-1).square().mean(-1)]
        if index == 0:
            old_diag, new_diag, old_pair, new_pair = metrics
        else:
            old_diag += metrics[0]
            new_diag += metrics[1]
            old_pair += metrics[2]
            new_pair += metrics[3]
    rows = [{"diagonal_before": float(a), "diagonal_after": float(b), "coherent_before": float(c),
             "coherent_after": float(d), "role": "fit" if i < FIT else "independent_training_probe"}
            for i, (a, b, c, d) in enumerate(zip(old_diag, new_diag, old_pair, new_pair, strict=True))]
    check = {}
    for name, old, new in (("diagonal", old_diag[FIT:], new_diag[FIT:]), ("coherent", old_pair[FIT:], new_pair[FIT:])):
        reduction = float(1 - new.sum() / old.sum().clamp_min(1e-30))
        lower = int((new < old).sum())
        check[name] = {"aggregate_relative_reduction": reduction, "documents_improved": lower,
                       "passed": reduction >= IMPROVEMENT and lower >= PROBE_SIGNS}
    return picked, swaps, rows, check


def freeze(args):
    reference = read(args.reference)
    previous = read(args.previous / "summary.json")
    overlay = read(args.previous / "overlay/overlay.json")
    anchor_run = args.anchor / "dual_old_widths"
    anchor = read(anchor_run / "summary.json")
    anchor_mask = args.anchor / "dual_old_widths_mask.safetensors"
    record, control = REPORT / "32b_q_ffn_gram_results.json", REPORT / "32b_ffn_diagonal_controls_holdout.json"
    base = read(args.base_result)["holdout"]
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or previous != read(record)["result"] or previous["parameters"] != PARAMETERS
        or previous["overlay_sha256"] != sha256(args.previous / "overlay/overlay.json")
        or anchor != read(control)["variants"]["dual_old_widths"] or not anchor["holdout"]["all_cohorts_pass"]
        or anchor["overlay_sha256"] != sha256(anchor_run / "overlay/overlay.json")
        or sha256(anchor_mask) != read(anchor_run / "overlay/overlay.json")["mask_sha256"]
        or overlay["mask_sha256"] != sha256(args.previous / "mask.safetensors")
        or overlay["exchange"]["q_mask_sha256"] != sha256(args.previous / "q_added.safetensors")
        or base["overlay_sha256"] != sha256(args.base_overlay) or overlay["base_overlay_sha256"] != base["overlay_sha256"]
    ):
        raise ValueError("The official prior or independently qualified FFN anchor changed")
    docs, provenance, excluded = choose_docs(args.source)
    code = (f"scripts/{Path(__file__).name}", "scripts/olmo32b_end_to_end_budget.py", "scripts/olmo32b_ffn_residual_fold.py",
            "scripts/score_olmo32b_ffn.py", "scripts/score_sharded_olmo_qk.py", "src/drydistill/query_compact.py",
            "src/drydistill/olmo_rope.py")
    plan = {
        "method": "paired robust FFN swaps of exact prior widths, across fresh WikiText-2 training documents",
        "training": provenance, "training_namespace": SELECTION, "training_manifest_sha256": sha256(TRAIN_MANIFEST),
        "excluded_previous_fit_and_probe_ids": excluded, "snippets": [
            {**{k: v for k, v in doc.items() if k != "ids"}, "role": "fit" if i < FIT else "independent_training_probe"}
            for i, doc in enumerate(docs)],
        "fit_tokens": FIT * DOC_TOKENS, "probe_tokens": PROBE * DOC_TOKENS, "vjp_draws_per_document": PROBES,
        "prior_structure": "exact Gram Q/K weights, Q/K masks, rank, per-layer FFN widths and 3.313229% mandatory FFN deletions",
        "max_swaps_per_layer": MAX_SWAP, "max_swap_fraction_denominator": SWAP_DIVISOR, "pool_per_direction": POOL,
        "selection": "for each layer shortlist prior extra FFN deletions by highest median normalized channel risk and current live channels by lowest. Greedy maximize minimum paired document bootstrap lower bound for marginal and whole same-layer signed error",
        "minimum_doc_signs": {"diagonal": FIT_SIGNS, "coherent": FIT_PAIRED_SIGNS},
        "bootstrap_draws": BOOT_DRAWS, "bootstrap_seed": BOOT_SEED, "bootstrap_quantile": 0.05,
        "probe_admission": {"required_aggregate_reduction_each_metric": IMPROVEMENT,
                            "minimum_documents_improved_each_metric": PROBE_SIGNS, "probe_used_for_selection": False},
        "expected_parameters": PARAMETERS, "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result), "source_sha256": reference["source_files"]["source.json"],
        "original_32b_freeze_sha256": reference["original_development_freeze_sha256"],
        "previous_overlay_sha256": previous["overlay_sha256"], "previous_result_sha256": sha256(record),
        "previous_ffn_mask_sha256": overlay["mask_sha256"], "q_mask_sha256": overlay["exchange"]["q_mask_sha256"],
        "anchor_overlay_sha256": anchor["overlay_sha256"], "anchor_ffn_mask_sha256": sha256(anchor_mask),
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "export only after both fixed training probe gates. Then original dual development and independent quality stages apply.",
    }
    return reference, plan, overlay, docs


def export(args, overlay, prior, new):
    output = args.output / "overlay"
    output.mkdir(exist_ok=True)
    with TensorShards(args.source, source_index(args.source)) as teacher:
        for index in range(LAYERS):
            file = f"layer-{index + 1:02d}.safetensors"
            old, final = args.previous / "overlay" / file, output / file
            if prior[index].equal(new[index]):
                if not final.exists():
                    final.hardlink_to(old)
                if sha256(final) != overlay["sha256"][file]:
                    raise ValueError("A shared unchanged prior shard differs")
                continue
            with safe_open(old, framework="pt") as before:
                members = {k: before.get_tensor(k) for k in before.keys()}
                for side in ("gate", "up", "down"):
                    key = f"model.layers.{index}.mlp.{side}_proj.weight"
                    value = teacher.weight(key)
                    members[key] = (value[:, ~new[index]] if side == "down" else value[~new[index]]).contiguous()
                temp = final.with_suffix(".partial")
                save_file(members, temp, metadata={"format": "pt"})
                temp.replace(final)
                with safe_open(final, framework="pt") as check:
                    if any(check.get_tensor(k).shape != before.get_tensor(k).shape or not check.get_tensor(k).equal(members[k])
                           for k in before.keys()):
                        raise ValueError("Physical prior widths or Q/K values changed during a FFN swap")
            overlay["sha256"][file] = sha256(final)
    overlay["mask_sha256"] = sha256(args.output / "mask.safetensors")
    overlay["robust_ffn_swaps"] = {"previous_overlay_sha256": sha256(args.previous / "overlay/overlay.json"),
                                   "probe_sha256": sha256(args.output / "probe.json")}
    save(output / "overlay.json", overlay)


def run(args):
    reference, design, overlay, docs = freeze(args)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "construction.json"
    if protocol.exists() and read(protocol) != design:
        raise ValueError("The robust prior rule, documents or comparison changed")
    if not protocol.exists():
        save(protocol, design)
    if args.freeze_only:
        return
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", WORKSPACE) != WORKSPACE:
        raise ValueError("The deterministic CUDA workspace setting changed")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    for name, digest in reference["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed pinned source {name}")
    verify_payload(args.source, reference["source_weights"])
    anchor = load_file(args.anchor / "dual_old_widths_mask.safetensors")["remove"]
    prior = load_file(args.previous / "mask.safetensors")["remove"]
    if bool((anchor & ~prior).any()):
        raise ValueError("The retained FFN anchor nesting changed")
    model = load_variable_sharded(args.source, reference["devices"], reference["split_at"], args.anchor / "dual_old_widths/overlay")
    if sum(p.numel() for p in model.parameters()) != ANCHOR_PARAMS:
        raise ValueError("Unexpected sensitivity anchor parameter count")
    model.requires_grad_(False)
    effects = capture(model, anchor, docs, reference["devices"][0])
    del model
    gc.collect()
    torch.cuda.empty_cache()
    effect_file = args.output / "effects.safetensors"
    save_file({"ffn": effects}, effect_file)
    new, swaps, rows, gates = diagnose(effects, prior, anchor)
    count = sum(len(row["swaps"]) for row in swaps)
    admitted = count > 0 and all(row["passed"] for row in gates.values())
    save(args.output / "probe.json", {"eligible_for_export": admitted, "total_swaps": count,
                                     "gate": gates, "layers": swaps, "documents": rows,
                                     "effects_sha256": sha256(effect_file), "construction_sha256": sha256(protocol)})
    print("Robust FFN probe", count, gates, admitted, flush=True)
    if not admitted:
        return
    for name, digest in overlay["sha256"].items():
        if sha256(args.previous / "overlay" / name) != digest:
            raise ValueError(f"Changed previous physical shard {name}")
    save_file({"remove": new}, args.output / "mask.safetensors")
    shutil.copyfile(args.previous / "q_added.safetensors", args.output / "q_added.safetensors")
    export(args, overlay, prior, new)
    save(args.output / "profile.json", {**design, "construction_sha256": sha256(protocol),
                                       "overlay_sha256": sha256(args.output / "overlay/overlay.json"),
                                       "probe_sha256": sha256(args.output / "probe.json"),
                                       "mask_sha256": sha256(args.output / "mask.safetensors"),
                                       "q_mask_sha256": sha256(args.output / "q_added.safetensors"),
                                       "layers": [{"width": n} for n in overlay["ffn_widths"]]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "anchor", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
