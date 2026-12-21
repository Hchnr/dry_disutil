"""Allocate additional FFN slices by joint true-label risk and fold retained responses."""

import argparse
import gc
import shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import cross_entropy

import score_qwen15b_ffn_target_fold as prior

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = prior.REPORT.with_name("qwen15b_rank128_ffn_depth_extend")
OUT = REPORT / "fresh_capacity_screen"
WORK = prior.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_ffn264_joint_readout_fold"
ANCHOR, DEVICE, LAYERS = prior.ANCHOR, prior.DEVICE, prior.LAYERS
CUT, PAIR, MAX_CUT, CANDIDATES, SUPPORT = 132, 2, 12, 48, 48
DELTA = CUT * 3 * prior.capacity.HIDDEN
read = prior.read


def freeze():
    anchor, training, docs, counts = prior.calibration.inputs()
    old = read(prior.REPORT / "plan.json")
    source = read(prior.REPORT / "construction.json")
    proof = read(prior.REPORT / "qualification_receipt.json")
    if (docs != old["training_only_documents"] or counts != old["unique_training_body_positions"]
            or anchor != old["anchor"] or source["parameters"] != proof["parameters"]
            or proof["strict_panel_passes"] != 10 or not proof["original_utility_passes"]
            or source["parameters"] != anchor["parameters"] - DELTA):
        raise ValueError("Expected the sealed 3.041276% source and same isolated training documents")
    refs = (Path(__file__), Path(prior.__file__), Path(prior.readout.__file__),
            Path(prior.calibration.__file__), Path(prior.capacity.__file__), prior.RECEIPT,
            prior.REPORT / "plan.json", prior.REPORT / "construction.json",
            prior.REPORT / "fold_fit_decision.json", prior.REPORT / "qualification_receipt.json")
    return {"anchor": anchor, "start": source, "teacher": old["teacher"],
            "teacher_parameters": old["teacher_parameters"], "parameters": source["parameters"] - DELTA,
            "additional_parameters_removed": 2 * DELTA, "incremental_parameters_removed": DELTA,
            "source_sha256": {str(p): sha256(p) for p in refs}, "training_only_documents": docs,
            "unique_training_body_positions": counts,
            "construction": {
                "additional_channels": CUT, "eligible_one_indexed_layers": [i + 1 for i in LAYERS],
                "layer_minimum": PAIR, "layer_maximum": MAX_CUT, "shortlist_per_layer": CANDIDATES,
                "fit_supporters_per_layer": SUPPORT, "ridge": prior.RIDGE,
                "pre_bf16_update_cap": prior.LIMIT,
                "method": "Work on physical FFN indices in the qualified 3.041276% entity. Exclude its changed "
                          "fold support from additional deletion. Take 48 lowest worst-domain singleton risks "
                          "per layer using the true-mean-NLL VJP. Form joint Gram matrices from normalized "
                          "down-output residuals and tokenwise gradient-projected residuals separately. Domain "
                          "normalization is by the average singleton diagonal for each metric over all eligible "
                          "layers. Score a group by worst domain of sqrt(0.25 local + 0.75 readout) plus 0.25 "
                          "times absolute signed NLL derivative divided by mean domain singleton readout RMS. "
                          "Seed each layer with its optimal pair. Allocate remaining pairs one at a time by "
                          "smallest joint marginal worst-domain risk, with stable layer/channel order. Apply "
                          "one previous closed-form fold at 48 fixed kept features, retaining only layers "
                          "whose real BF16 local residual does not increase in any FIT domain. All inputs are "
                          "old registered FIT documents. Neither independent training probe nor natural scoring "
                          "alters any selection, fit, coefficient or layer.",
                "probe_gates_vs_qualified_3p041": old["construction"]["training_probe_gates"],
                "natural_gates": "Use the unchanged fresh qualification thresholds and original strict 800 "
                                 "plus original project utility. A failing stage rules out promotion.",
            }}, training


def previous_protected(originals):
    old = read(prior.REPORT / "plan.json")["frozen_mask"]
    fits = read(prior.REPORT / "fold_fit_decision.json")["fit_before_probe_by_layer"]
    protected = {}
    for layer, state in originals.items():
        key = str(layer + 1)
        fit = fits[key]
        survivors = np.delete(np.arange(state["down_proj"].shape[1] + prior.cut.CUT),
                              old[key]["removed_physical_swiglu_channels"])
        old_support = np.array(fit["fixed_predictor_physical_rows"] if fit["fit_only_acceptance"] else [], dtype=int)
        current = np.searchsorted(survivors, old_support)
        if not np.array_equal(survivors[current], old_support):
            raise ValueError("A protected previous fold support did not map onto its current physical row")
        protected[layer] = current
    return protected


def fit_traces(model, training):
    pending, captured, receipt = {}, {}, {}

    def attach(layer, stack):
        def input_hook(_module, args):
            pending[layer] = {"features": args[0][0, :-1].detach()}

        def gradient_hook(_module, _args, result):
            if not result.requires_grad:
                result = result.detach().requires_grad_(True)
            pending[layer]["down"] = result
            return result

        def layer_hook(_module, _inputs, result):
            state = result[0, :-1].detach().float()
            pending[layer]["normalizer"] = state.square().sum(-1).clamp_min(1e-12).rsqrt()

        item = model.model.layers[layer]
        stack.enter_context(item.mlp.down_proj.register_forward_pre_hook(input_hook))
        stack.enter_context(item.mlp.down_proj.register_forward_hook(gradient_hook))
        stack.enter_context(item.register_forward_hook(layer_hook))

    with torch.enable_grad(), ExitStack() as stack:
        for layer in LAYERS:
            attach(layer, stack)
        for domain, roles in training.items():
            for j, ids in enumerate(roles["fit"]):
                labels = torch.tensor(ids, device=DEVICE)
                hidden = model.model(input_ids=labels[None], use_cache=False).last_hidden_state[0, :-1]
                losses = []
                for h, y in zip(hidden.split(prior.readout.CHUNK),
                                labels[1:].split(prior.readout.CHUNK), strict=True):
                    logits = model.lm_head(h)
                    if logits.dtype != torch.bfloat16 or logits.shape != (len(y), prior.readout.VOCAB):
                        raise ValueError("Joint sensitivity requires all original BF16 logits")
                    losses.append(cross_entropy(logits.float(), y, reduction="sum"))
                nll = torch.stack(losses).sum() / len(hidden)
                gradients = torch.autograd.grad(nll, [pending[i]["down"] for i in LAYERS])
                for layer, derivative in zip(LAYERS, gradients, strict=True):
                    pending[layer].pop("down")
                    pending[layer]["gradient"] = derivative[0, :-1].detach().contiguous()
                captured[domain, j + 1] = pending.copy()
                pending.clear()
                receipt[f"{domain}:{j+1}"] = {"targets": len(hidden), "mean_nll": float(nll.detach())}
                print("FIT real readout VJP", domain, j + 1, len(hidden), flush=True)
    return captured, receipt


@torch.inference_mode()
def risk_matrices(fit, originals, protected):
    output = {}
    for layer, state in originals.items():
        groups = prior.by_domain(fit, layer)
        w = state["down_proj"].float()
        risks = []
        for clips in groups.values():
            docs = []
            for clip in clips:
                readout = clip["gradient"].float() @ w
                contribution = readout * clip["features"].float()
                docs.append(contribution.sum(0).abs() + contribution.square().sum(0).sqrt())
            risks.append(torch.stack(docs).mean(0))
        worst = torch.stack(risks).amax(0)
        worst[torch.as_tensor(protected[layer], device=DEVICE)] = float("inf")
        short = worst.argsort(stable=True)[:CANDIDATES].sort().values
        if not worst[short].isfinite().all():
            raise ValueError("Invalid or undersized physical candidate shortlist")
        local, readout, signed = [], [], []
        weights = w[:, short].contiguous()
        for clips in groups.values():
            h = torch.cat([clip["features"][:, short].float() * clip["normalizer"][:, None] for clip in clips])
            local.append((h.T @ h) * (weights.T @ weights) / len(h))
            z = [(clip["gradient"].float() @ weights) * clip["features"][:, short].float() for clip in clips]
            readout.append(sum(value.T @ value for value in z) / len(z))
            signed.append(sum(value.sum(0) for value in z) / len(z))
        output[layer] = (short.cpu().numpy(), *(torch.stack(x).double().cpu().numpy()
                                               for x in (local, readout, signed)))
        print("Joint Gram shortlist", layer + 1, len(protected[layer]), flush=True)
    return output


def normalized_risks(risks):
    local_scale = np.mean([np.diagonal(x[1], axis1=1, axis2=2).mean(1) for x in risks.values()], axis=0)
    readout_scale = np.mean([np.diagonal(x[2], axis1=1, axis2=2).mean(1) for x in risks.values()], axis=0)
    if np.any(local_scale <= 0) or np.any(readout_scale <= 0):
        raise ValueError("A FIT domain had no finite native sensitivity scale")
    return {layer: (.25 * local / local_scale[:, None, None] + .75 * readout / readout_scale[:, None, None],
                    .25 * signed / np.sqrt(readout_scale[:, None]))
            for layer, (_, local, readout, signed) in risks.items()}, local_scale, readout_scale


def next_pair(matrix, signed, chosen):
    n = len(chosen)
    base = matrix[:, chosen][:, :, chosen].sum((1, 2)) if n else np.zeros(len(matrix))
    accumulated = signed[:, chosen].sum(1)
    marginal = np.diagonal(matrix, axis1=1, axis2=2).copy()
    if n:
        marginal += 2 * matrix[:, :, chosen].sum(2)
    total = base[:, None, None] + marginal[:, :, None] + marginal[:, None, :] + 2 * matrix
    first = accumulated[:, None, None] + signed[:, :, None] + signed[:, None, :]
    score = (np.sqrt(np.maximum(total, 0)) + np.abs(first)).max(0)
    valid = np.triu(np.ones_like(score, dtype=bool), k=1)
    valid[chosen, :] = False
    valid[:, chosen] = False
    score[~valid] = np.inf
    pair = np.unravel_index(score.argmin(), score.shape)
    old = (np.sqrt(np.maximum(base, 0)) + np.abs(accumulated)).max()
    return float(score[pair] - old), tuple(map(int, pair))


def allocate(risks):
    normalized, local_scale, readout_scale = normalized_risks(risks)
    selections = {layer: [] for layer in LAYERS}
    trace = []
    for layer in LAYERS:
        delta, pair = next_pair(*normalized[layer], selections[layer])
        selections[layer].extend(pair)
        trace.append((layer + 1, delta, risks[layer][0][list(pair)].tolist()))
    for _ in range((CUT - PAIR * len(LAYERS)) // PAIR):
        options = [(delta, layer, pair) for layer in LAYERS if len(selections[layer]) < MAX_CUT
                   for delta, pair in [next_pair(*normalized[layer], selections[layer])]]
        delta, layer, pair = min(options)
        selections[layer].extend(pair)
        trace.append((layer + 1, delta, risks[layer][0][list(pair)].tolist()))
    removed = {layer: torch.tensor(sorted(risks[layer][0][chosen].tolist()), device=DEVICE)
               for layer, chosen in selections.items()}
    if sum(map(len, removed.values())) != CUT:
        raise ValueError("The fixed match in physically deleted channels was not respected")
    return removed, trace, [local_scale.tolist(), readout_scale.tolist()]


def persist(model, plan, width):
    start = plan["start"]
    source = Path(start["path"])
    state = load_file(source / "model.safetensors")
    changed = {}
    for layer in LAYERS:
        block = model.model.layers[layer].mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            key = f"model.layers.{layer}.mlp.{name}.weight"
            changed[key] = getattr(block, name).weight.detach().cpu().contiguous()
    if sum(state[k].numel() - v.numel() for k, v in changed.items()) != DELTA:
        raise ValueError("The new matrices do not deliver the physical saving")
    state.update(changed)
    count = sum(t.numel() for t in state.values()) + sum(
        t.numel() for t in load_file(source / "vocabulary.safetensors").values())
    if count != plan["parameters"] or 100 * (1 - count / plan["teacher_parameters"]) < 3.08:
        raise ValueError("Persisted tensor count misses the preregistered capacity")
    path = WORK / ARM
    path.mkdir(parents=True, exist_ok=True)
    for asset in (*prior.ASSETS, "vocabulary.safetensors"):
        shutil.copyfile(source / asset, path / asset)
    save(path / "config.json", {**read(source / "config.json"), "intermediate_sizes": width})
    save(path / "mapping.json", {**read(source / "mapping.json"), "parameters": count})
    temporary = path / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path / "model.safetensors")
    reloaded = load_file(path / "model.safetensors")
    if any(not reloaded[k].view(torch.int16).equal(v.view(torch.int16)) for k, v in state.items()):
        raise ValueError("A persisted BF16 matrix differs after exact readback")
    files = {name: sha256(path / name) for name in (*prior.FILES, "vocabulary.safetensors")}
    if any(files[k] != start["files"][k] for k in ("vocabulary.safetensors", "tokenizer.json")):
        raise ValueError("Qualified rank128 factors or tokenizer changed")
    save(REPORT / "construction.json", {**start, "path": str(path), "files": files, "parameters": count,
         "plan_sha256": sha256(REPORT / "plan.json"), "reloaded_all_body_tensors_bitwise_equal": len(state),
         "reloaded_actual_modified_BF16_tensors_bitwise_equal": len(changed)})
    print("Exported deeper physical FFN folded checkpoint", count, flush=True)


def construct(plan, training):
    with patch.object(prior.capacity, "REPORT", prior.REPORT):
        model = prior.capacity.load_native.__wrapped__(DEVICE)
    model.requires_grad_(False)
    originals = {i: {name: getattr(model.model.layers[i].mlp, name).weight.detach()
                     for name in ("down_proj", "gate_proj", "up_proj")} for i in LAYERS}
    protected = previous_protected(originals)
    fit, fit_receipt = fit_traces(model, training)
    risks = risk_matrices(fit, originals, protected)
    removed, allocation, scales = allocate(risks)
    widths, base, folded, checks = {}, {}, {}, {}
    with torch.inference_mode(), patch.object(prior, "SUPPORT", SUPPORT):
        for i in LAYERS:
            groups = prior.by_domain(fit, i)
            down = originals[i]["down_proj"]
            for clips in groups.values():
                for clip in clips:
                    clip["readout"] = clip.pop("gradient").float() @ down[:, removed[i]].float()
            widths[i], base[i], folded[i], checks[str(i + 1)] = prior.fit_layer(groups, down, removed[i])
            print("Fixed FIT comp", i + 1, len(removed[i]), checks[str(i + 1)]["fit_only_acceptance"],
                  checks[str(i + 1)]["regularized_condition_number"], flush=True)
    lock = REPORT / "fold_fit_decision.json"
    save(lock, {"plan_sha256": sha256(REPORT / "plan.json"), "fit_full_readout": fit_receipt,
                "local_and_readout_normalization_fit_domain_order": list(training),
                "local_and_readout_normalization": scales, "allocation_risk_sequence": allocation,
                "removed_current_physical_channels": {str(i + 1): v.tolist() for i, v in removed.items()},
                "protected_prior_fold_current_columns": {str(i + 1): v.tolist() for i, v in protected.items()},
                "fixed_shortlist_current_columns": {str(i + 1): v[0].tolist() for i, v in risks.items()},
                "fit_before_probe_by_layer": checks})
    del fit
    gc.collect()
    if not any(row["columns_actually_changed"] for row in checks.values()):
        raise ValueError("The preregistered closed form made no eligible BF16 writeback")
    sequences = {(domain, j + 1): ids for domain, roles in training.items() for j, ids in enumerate(roles["probe"])}
    with torch.inference_mode():
        reference = prior.readout.run_reference(model, sequences, DEVICE)
        prior.install(model, originals, widths, base)
        unfolded = prior.readout.measure(model, "joint_slice", DEVICE, sequences, reference)
        prior.install(model, originals, widths, folded)
        closed = prior.readout.measure(model, "joint_slice_fold", DEVICE, sequences, reference)
    stat = {}
    for domain in training:
        old, new = [prior.readout.describe([r for r in arm if r["domain"] == domain]) for arm in (unfolded, closed)]
        stat[domain] = {"slice_only": old, "fold": new, "fold_minus_slice_true_nll": new["mean_nll"] - old["mean_nll"]}
    del reference
    prior.csv_save(REPORT / "probe_per_position.csv", [*unfolded, *closed])
    del unfolded, closed
    nll = [v["fold"]["delta_nll_vs_qualified"] for v in stat.values()]
    macro = sum(nll) / len(nll)
    gates = {"domains_true_nll": max(nll) <= prior.cut.MAX_DOMAIN_PROBE_NLL,
             "equal_domain_macro_nll": macro <= prior.cut.MAX_MACRO_PROBE_NLL,
             "domains_full_softmax_KL": max(v["fold"]["anchor_softmax_kl_mean"] for v in stat.values())
             <= prior.cut.MAX_DOMAIN_PROBE_KL}
    width = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    save(REPORT / "static_rank_transfer.json", {"intermediate_sizes_after": width, "native_probe_each_domain": stat,
         "frozen_fit_decision_sha256": sha256(lock), "true_macro_nll_delta_nats_vs_qualified_3p041": macro,
         "frozen_independent_checks": gates, "admitted_for_export": all(gates.values()),
         "probe_raw_sha256": sha256(REPORT / "probe_per_position.csv")})
    print("Independent real-label depth gate", gates, macro,
          {d: v["fold"]["delta_nll_vs_qualified"] for d, v in stat.items()}, flush=True)
    if all(gates.values()):
        persist(model, plan, width)


def native(device):
    with patch.object(prior.capacity, "REPORT", REPORT):
        return prior.capacity.load_native(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "freeze", "run"))
    action = parser.parse_args().action
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if action == "export":
        plan, training = freeze()
        lock = REPORT / "plan.json"
        if lock.exists() and read(lock) != plan:
            raise ValueError("The registered sole-variant depth plan changed")
        if (REPORT / "construction.json").exists() or (REPORT / "static_rank_transfer.json").exists():
            raise ValueError("The frozen depth experiment already concluded")
        if not lock.exists():
            save(lock, plan)
        construct(plan, training)
    else:
        with patch.object(prior.capacity, "REPORT", REPORT):
            prior.capacity.locked_plan()
        with patch.multiple(prior.screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-joint-depth-readout-fold-v1",
                            HISTORY=[*prior.screen.HISTORY, prior.capacity.OLD_CAPACITY,
                                     *(module.OUT / "protocol.json" for module in
                                       (prior.capacity, prior.calibration, prior.replay, prior.q_planes,
                                        prior.q_fold, prior.allocated, prior.joint, prior))]):
            prior.screen.prepare() if action == "freeze" else prior.screen.run()


if __name__ == "__main__":
    main()
