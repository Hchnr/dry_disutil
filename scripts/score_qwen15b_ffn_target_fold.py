"""Close a fixed target-selected FFN slice by sparse, readout-aware ridge fitting."""

import argparse
import gc
import math
import shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.functional import cross_entropy, linear

import diagnose_qwen15b_a_native_readout as readout
from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
from report_query_frontier import save as csv_save
import score_qwen15b_ffn_target_slices as cut
import score_qwen15b_joint_query_ffn as joint
import score_qwen15b_q_plane_allocation as allocated
import score_qwen15b_q_plane_fold as q_fold
import score_qwen15b_q_planes as q_planes
import score_qwen15b_rank128_ffn_calibrated as calibration
import score_qwen15b_rank128_ffn_capacity as capacity
import score_qwen15b_rank128_ffn_layer_replay as replay
import score_qwen15b_rank96_weight_parent as screen
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, FILES, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = cut.REPORT.with_name("qwen15b_rank128_ffn_target_fold")
OUT = REPORT / "fresh_capacity_screen"
WORK = cut.WORK.with_name("qwen15b_rank128_ffn_target_fold")
ARM = "rank128_weight_parent_ffn132_readout_fold"
ANCHOR, LAYERS = cut.ANCHOR, cut.LAYERS
DEVICE = "cuda:0"
SUPPORT, RIDGE, LIMIT = 32, .08, .02


def freeze():
    anchor, training, docs, counts = calibration.inputs()
    old = read(cut.REPORT / "plan.json")
    mask = read(cut.REPORT / "fixed_readout_vjp_mask.json")
    if (docs != old["training_only_documents"] or counts != old["unique_existing_training_body_tokens"]
            or anchor != old["anchor"] or mask["plan_sha256"] != sha256(cut.REPORT / "plan.json")):
        raise ValueError("The 132 preexisting physical deletions and the registered training split must be fixed")
    refs = (Path(__file__), Path(cut.__file__), Path(readout.__file__), Path(calibration.__file__), Path(capacity.__file__),
            ANCHOR / "construction.json", RECEIPT, cut.REPORT / "fixed_readout_vjp_mask.json", cut.REPORT / "plan.json")
    return {"anchor": anchor, "teacher": old["teacher"], "teacher_parameters": old["teacher_parameters"],
            "parameters": old["parameters"], "additional_parameters_removed": old["additional_parameters_removed"],
            "source_sha256": {str(p): sha256(p) for p in refs}, "training_only_documents": docs,
            "unique_training_body_positions": counts, "frozen_mask": mask["physical_qualified_anchor_mask"],
            "construction": {"eligible_existing_down_columns_per_layer": SUPPORT, "ridge": RIDGE,
                             "pre_BF16_column_norm_update_cap": LIMIT,
                             "singleton_rule": "Use the old complete 132 physical removals and choose 32 retained "
                                               "predictors in each layer by maximum absolute normalized correlation "
                                               "with any of the six removed activations from fit-only positions. "
                                               "Scale each position by its original block state norm and each domain "
                                               "by its own position count. Use one VJP per original fit document of "
                                               "true native full-vocabulary NLL to the actual BF16 down output. "
                                               "Regress the removed activations simultaneously under the omitted down "
                                               "weight Gram and the VJP projected into those six down directions, "
                                               "matched by mean trace and equal contribution. Solve one FP64 ridge "
                                               "normal equation. Multiply through the original removed down columns, "
                                               "cap each kept column's update and round once to BF16. Only accept "
                                               "layers whose native local error is nonincreasing in each fit domain.",
                             "independent_training_probe": "No data in probe selects a layer or coefficient. Run both "
                                                           "fixed uncorrected and corrected physical arms. The new arm "
                                                           "must obey the unmodified preceding NLL and KL thresholds.",
                             "training_probe_gates": {"nll_each_domain_max_nats": cut.MAX_DOMAIN_PROBE_NLL,
                                                      "nll_macro_max_nats": cut.MAX_MACRO_PROBE_NLL,
                                                      "full_anchor_KL_each_domain_max_nats": cut.MAX_DOMAIN_PROBE_KL}}}, training


def get_traces(model, documents, train, removed, down):
    active, rows = None, {}
    pending = {}

    def attach(index, layer, stack):
        def before(_m, args):
            pending[index] = {"features": args[0][0, :-1].detach()}

        def after(_m, _args, result):
            if train and not result.requires_grad:
                result = result.detach().requires_grad_(True)
            if train:
                pending[index]["down"] = result
            return result

        def after_layer(_m, _args, result):
            pending[index]["normalizer"] = result[0, :-1].float().square().sum(-1).clamp_min(1e-12).rsqrt()

        stack.enter_context(layer.mlp.down_proj.register_forward_pre_hook(before))
        stack.enter_context(layer.mlp.down_proj.register_forward_hook(after))
        stack.enter_context(layer.register_forward_hook(after_layer))

    with ExitStack() as stack:
        for i in LAYERS:
            attach(i, model.model.layers[i], stack)
        key = "fit" if train else "probe"
        for domain, roles in documents.items():
            for j, ids in enumerate(roles[key]):
                active = domain, j + 1
                labels = torch.tensor(ids, device=DEVICE)
                final = model.model(input_ids=labels[None], use_cache=False).last_hidden_state[0, :-1]
                if sorted(pending) != list(LAYERS):
                    raise ValueError("The native model omitted a fitted FFN capture")
                if train:
                    losses = [cross_entropy(model.lm_head(h).float(), want, reduction="sum")
                              for h, want in zip(final.split(readout.CHUNK), labels[1:].split(readout.CHUNK), strict=True)]
                    nll = torch.stack(losses).sum() / len(final)
                    vjp = torch.autograd.grad(nll, [pending[i]["down"] for i in LAYERS])
                    for i, derivative in zip(LAYERS, vjp, strict=True):
                        pending[i].pop("down")
                        pending[i]["readout"] = derivative[0, :-1].detach().float() @ down[i][:, removed[i]].float()
                    print("Captured both true FFN and readout fit VJP", domain, j + 1, len(final), float(nll.detach()), flush=True)
                for i in LAYERS:
                    pending[i]["normalizer"] = pending[i]["normalizer"].detach()
                rows[active] = pending.copy()
                pending.clear()
    return rows


def by_domain(records, i):
    groups = {}
    for (domain, _), book in records.items():
        groups.setdefault(domain, []).append(book[i])
    return groups


def residual_stats(groups, down, keep, student):
    output = {}
    for domain, clips in groups.items():
        errors, positions = [0., 0.], 0
        for clip in clips:
            features, scale = clip["features"], clip["normalizer"]
            base = linear(features, down).float()
            surviving = features[:, keep]
            for j, w in enumerate((down[:, keep].contiguous(), student)):
                change = (linear(surviving, w).float() - base) * scale[:, None]
                errors[j] += float(change.square().sum())
            positions += len(features)
        output[domain] = {"uncompensated": errors[0] / positions, "compensated": errors[1] / positions,
                          "change_pct": 100 * (errors[1] / max(errors[0], 1e-20) - 1)}
    return output


@torch.inference_mode()
def fit_layer(groups, weight, removed):
    full = weight.to(DEVICE)
    allowed = torch.ones(full.shape[1], dtype=torch.bool, device=DEVICE)
    allowed[removed] = False
    keep = allowed.nonzero().flatten()
    left, right, Jacobian = [], [], []
    missing = full[:, removed].float()
    missing_metric = (missing.T @ missing).double()
    missing_metric /= missing_metric.diagonal().mean()
    for clips in groups.values():
        total = sum(len(clip["features"]) for clip in clips)
        jac = torch.cat([clip["readout"] for clip in clips])
        jac = jac / (jac.square().sum(-1).mean() / len(removed)).clamp_min(1e-20).sqrt()
        rows = torch.cat([clip["features"] for clip in clips]).float()
        scale = torch.cat([clip["normalizer"] for clip in clips]) / math.sqrt(total)
        weighted = rows * scale[:, None]
        right.append(weighted[:, removed])
        left.append(weighted)
        Jacobian.append(jac)
    x, y, sensitivity = (torch.cat(v) for v in (left, right, Jacobian))
    norm = x.square().sum(0).sqrt().clamp_min(1e-12)
    corr = ((x.T @ y).abs() / norm[:, None] /
            y.square().sum(0).sqrt().clamp_min(1e-12)).amax(dim=1)
    supporters = corr.masked_fill(~allowed, -float("inf")).argsort(descending=True, stable=True)[:SUPPORT].sort().values
    A, Y, J = (x[:, supporters] / norm[supporters]).double(), y.double(), sensitivity.double()
    design = (A[:, :, None] * J[:, None, :]).flatten(1)
    projected_target = (Y * J).sum(-1)
    gram = torch.kron(A.T @ A, missing_metric.contiguous()) + design.T @ design
    rhs = (A.T @ (Y @ missing_metric)).reshape(-1) + design.T @ projected_target
    eigen = torch.linalg.eigvalsh(gram)
    ridge = RIDGE * gram.diagonal().mean()
    gram.diagonal().add_(ridge)
    coeff = torch.linalg.solve(gram, rhs).view(SUPPORT, len(removed)) / norm[supporters, None]
    delta = missing @ coeff.T.float()
    original_selected = full[:, supporters]
    clip = (LIMIT * original_selected.float().norm(dim=0) / delta.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
    folded_selected = (original_selected.float() + delta * clip).bfloat16()
    actual_norm_ratio = (folded_selected.float() - original_selected.float()).norm(dim=0) / original_selected.float().norm(dim=0)
    original = full[:, keep].contiguous()
    proposal = original.clone()
    proposal[:, torch.searchsorted(keep, supporters)] = folded_selected
    stats = residual_stats(groups, full, keep, proposal)
    passed = all(rec["change_pct"] <= 0 for rec in stats.values()) and any(
        rec["change_pct"] < 0 for rec in stats.values()) and float(actual_norm_ratio.max()) <= .027
    proposal = proposal if passed else original
    return keep, original, proposal, {
        "fit_only_acceptance": passed, "fit_domain_actual_BF16_output": stats,
        "fixed_predictor_physical_rows": supporters.cpu().tolist(), "features": len(supporters),
        "normal_matrix_dimension": len(eigen),
        "normal_matrix_unregularized_smallest": float(eigen[0]),
        "normal_matrix_unregularized_largest": float(eigen[-1]), "ridge": float(ridge),
        "regularized_condition_number": float((eigen[-1] + ridge) / (eigen[0] + ridge)),
        "clipped_columns": int((clip < 1).sum()), "max_actual_BF16_column_norm_ratio": float(actual_norm_ratio.max()),
        "columns_actually_changed": int((proposal != original).any(0).sum())}


@torch.inference_mode()
def install(model, originals, widths, folded):
    for i, keep in widths.items():
        mlp = model.model.layers[i].mlp
        for name, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            weight = folded[i] if name == "down_proj" else originals[i][name].index_select(axis, keep).contiguous()
            module = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
            module.weight = nn.Parameter(weight, requires_grad=False)
            setattr(mlp, name, module)
        mlp.intermediate_size = len(keep)


def correlate(x, y):
    a, b = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-20))


def construct(plan, training):
    anchor = plan["anchor"]
    original_path = Path(anchor["path"])
    check_files(original_path, anchor["files"])
    model = prepared_student.__wrapped__(anchor, DEVICE)
    model.requires_grad_(False)
    removed = {i: torch.tensor(plan["frozen_mask"][str(i + 1)]["removed_physical_swiglu_channels"], device=DEVICE)
               for i in LAYERS}
    originals = {i: {name: getattr(model.model.layers[i].mlp, name).weight.detach()
                     for name in ("down_proj", "gate_proj", "up_proj")} for i in LAYERS}
    down = {i: layer["down_proj"] for i, layer in originals.items()}
    fit = get_traces(model, training, True, removed, down)
    widths, base, folded, fit_stats = {}, {}, {}, {}
    for i in LAYERS:
        widths[i], base[i], folded[i], fit_stats[str(i + 1)] = fit_layer(by_domain(fit, i), down[i], removed[i])
        checked = fit_stats[str(i + 1)]
        print("Fixed FIT fold", i + 1, checked["fit_only_acceptance"], checked["regularized_condition_number"],
              checked["columns_actually_changed"], flush=True)
    del fit
    locked = REPORT / "fold_fit_decision.json"
    save(locked, {"plan_sha256": sha256(REPORT / "plan.json"), "fit_before_probe_by_layer": fit_stats,
                  "accepted_layers": [i for i, row in fit_stats.items() if row["fit_only_acceptance"]]})
    if all(not stats["columns_actually_changed"] for stats in fit_stats.values()):
        raise ValueError("No BF16 value passed the fixed FIT compensation gate; no probe substitution")
    with torch.inference_mode():
        traces = get_traces(model, training, False, removed, down)
        local = {str(i + 1): residual_stats(by_domain(traces, i), down[i], widths[i], folded[i]) for i in LAYERS}
        del traces
        gc.collect()
        sequences = {(domain, j + 1): ids for domain, groups in training.items() for j, ids in enumerate(groups["probe"])}
        reference = readout.run_reference(model, sequences, DEVICE)
        install(model, originals, widths, base)
        before = readout.measure(model, "fixed_vjp_slice", DEVICE, sequences, reference)
        install(model, originals, widths, folded)
        after = readout.measure(model, "fixed_vjp_slice_fold", DEVICE, sequences, reference)
    stats = {}
    for domain in training:
        a = readout.describe([row for row in before if row["domain"] == domain])
        b = readout.describe([row for row in after if row["domain"] == domain])
        raw = sum(row[domain]["uncompensated"] for row in local.values())
        new = sum(row[domain]["compensated"] for row in local.values())
        stats[domain] = {"slice_only": a, "fold": b, "fold_minus_slice_true_nll": b["mean_nll"] - a["mean_nll"],
                         "native_local_relative_squared_error_change_pct": 100 * (new / raw - 1)}
    raw = [*before, *after]
    csv_save(REPORT / "probe_per_position.csv", raw)
    nll = [entry["fold"]["delta_nll_vs_qualified"] for entry in stats.values()]
    macro = sum(nll) / len(nll)
    checks = {"domains_true_nll": max(nll) <= cut.MAX_DOMAIN_PROBE_NLL,
              "equal_domain_macro_nll": macro <= cut.MAX_MACRO_PROBE_NLL,
              "domains_full_softmax_KL": max(x["fold"]["anchor_softmax_kl_mean"]
                                             for x in stats.values()) <= cut.MAX_DOMAIN_PROBE_KL}
    width = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    save(REPORT / "static_rank_transfer.json", {"intermediate_sizes_after": width, "frozen_fit_decision_sha256": sha256(locked),
         "native_independent_probe_local_each_layer": local, "native_independent_probe_each_domain": stats,
         "paired_local_MSE_vs_true_NLL_delta_Pearson_7_domains": correlate(
             [v["native_local_relative_squared_error_change_pct"] for v in stats.values()],
             [v["fold_minus_slice_true_nll"] for v in stats.values()]),
         "true_macro_nll_delta_nats_vs_qualified": macro, "frozen_independent_checks": checks,
         "admitted_for_export": all(checks.values()), "probe_raw_sha256": sha256(REPORT / "probe_per_position.csv")})
    print("Independent real-label ridge fold gate", checks, "macro", macro,
          {key: v["fold"]["delta_nll_vs_qualified"] for key, v in stats.items()}, flush=True)
    if not all(checks.values()):
        raise ValueError("The fixed FIT-only BF16 fold failed the unmodified independent readout gate")
    state = load_file(original_path / "model.safetensors")
    modified = {}
    for i in LAYERS:
        for name in ("gate_proj", "up_proj", "down_proj"):
            key = f"model.layers.{i}.mlp.{name}.weight"
            modified[key] = getattr(model.model.layers[i].mlp, name).weight.cpu().contiguous()
    state.update(modified)
    count = sum(t.numel() for t in state.values()) + sum(
        t.numel() for t in load_file(original_path / "vocabulary.safetensors").values())
    if count != plan["parameters"]:
        raise ValueError("Folding deleted responses must preserve the physical target count")
    path = WORK / ARM
    path.mkdir(parents=True, exist_ok=True)
    for asset in (*ASSETS, "vocabulary.safetensors"):
        shutil.copyfile(original_path / asset, path / asset)
    config, mapping = read(original_path / "config.json"), read(original_path / "mapping.json")
    save(path / "config.json", {**config, "intermediate_sizes": width})
    save(path / "mapping.json", {**mapping, "parameters": count})
    temporary = path / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path / "model.safetensors")
    reloaded = load_file(path / "model.safetensors")
    if any(not reloaded[k].view(torch.int16).equal(value.view(torch.int16)) for k, value in modified.items()):
        raise ValueError("Persisted BF16 projection differs from the original direct native probe")
    files = {name: sha256(path / name) for name in (*FILES, "vocabulary.safetensors")}
    if any(files[k] != anchor["files"][k] for k in ("vocabulary.safetensors", "tokenizer.json")):
        raise ValueError("Tokenization or approved vocabulary changed")
    save(REPORT / "construction.json", {**anchor, "path": str(path), "files": files, "parameters": count,
         "original_staged_runtime_sha256": read(RECEIPT)["state_sha256"], "plan_sha256": sha256(REPORT / "plan.json"),
         "reloaded_actual_modified_BF16_tensors_bitwise_equal": len(modified)})
    print("New physical folded FFN checkpoint", count, flush=True)


def native(device):
    with patch.object(capacity, "REPORT", REPORT):
        return capacity.load_native(device)


if __name__ == "__main__":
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
            raise ValueError("The fixed fold construction rule changed")
        if not lock.exists():
            save(lock, plan)
        if (REPORT / "construction.json").exists():
            raise ValueError("The completed physical folded artifact cannot change")
        construct(plan, training)
    else:
        with patch.object(capacity, "REPORT", REPORT):
            capacity.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-readout-weighted-ffn132-fold-v1",
                            HISTORY=[*screen.HISTORY, capacity.OLD_CAPACITY, capacity.OUT/"protocol.json",
                                     calibration.OUT/"protocol.json", replay.OUT/"protocol.json", q_planes.OUT/"protocol.json",
                                     q_fold.OUT/"protocol.json", allocated.OUT/"protocol.json", joint.OUT/"protocol.json"]):
            screen.prepare() if action == "freeze" else screen.run()
