"""Physically remove FFN channels by true-label readout sensitivity."""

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
from torch.nn.functional import cross_entropy

import diagnose_qwen15b_a_native_readout as readout
from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
from report_query_frontier import save as csv_save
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

REPORT = capacity.REPORT.with_name("qwen15b_rank128_ffn_target_slices")
OUT = REPORT / "fresh_capacity_screen"
WORK = q_planes.WORK.with_name("qwen15b_rank128_ffn_target_slices")
ARM = "rank128_weight_parent_ffn132_true_readout"
ANCHOR, DEVICE = capacity.ANCHOR, "cuda:7"
LAYERS, CUT = tuple(range(3, 25)), 6
DELTA = len(LAYERS) * CUT * 3 * capacity.HIDDEN
MAX_DOMAIN_PROBE_NLL, MAX_MACRO_PROBE_NLL, MAX_DOMAIN_PROBE_KL = .005, .002, .003


def freeze():
    anchor, training, documents, counts = calibration.inputs()
    prior = capacity.locked_plan()
    old = read(calibration.REPORT / "plan.json")
    if anchor != prior["anchor"] or documents != old["training_only_documents"] or counts != old["training_body_tokens_by_role"]:
        raise ValueError("The original qualified checkpoint and registered training data are required")
    refs = (Path(__file__), Path(readout.__file__), Path(calibration.__file__), Path(capacity.__file__),
            Path("src/drydistill/width_search.py"), ANCHOR / "construction.json",
            ANCHOR / "strict_prior_natural/decision.json", calibration.REPORT / "plan.json", RECEIPT)
    return {"anchor": anchor, "teacher": prior["teacher"], "teacher_parameters": prior["teacher_parameters"],
            "parameters": anchor["parameters"] - DELTA, "additional_parameters_removed": DELTA,
            "source_sha256": {str(p): sha256(p) for p in refs},
            "training_only_documents": documents, "unique_existing_training_body_tokens": counts,
            "eligible_one_indexed_FFN_layers": [i + 1 for i in LAYERS], "deleted_physical_channels_per_layer": CUT,
            "choice": "One full native BF16 true-next-token NLL VJP per fit-only document, retaining tensors for the "
                      "actual SwiGLU output as the only requested gradients. All real weights are frozen. "
                      "For a token position and channel, take gamma = -actual_activation * full-model NLL gradient. "
                      "Sum absolute document-average first-order sensitivity |sum_t gamma| and the square-root of the "
                      "sum of squared position sensitivities on that document. Mean across fit documents within each "
                      "domain, take worst of seven domains, then sort by smaller value and stable physical channel index. "
                      "Delete exactly six complete channels in each fixed eligible layer. No fold, fitting of new weights, "
                      "removed activation zeroing in deployment, vocabulary change or attention change.",
            "probe_admission": {"maximum_true_label_nll_delta_any_domain_nats": MAX_DOMAIN_PROBE_NLL,
                                "maximum_equal_domain_mean_true_label_nll_delta_nats": MAX_MACRO_PROBE_NLL,
                                "maximum_qualified_anchor_softmax_KL_any_domain_nats": MAX_DOMAIN_PROBE_KL,
                                "scope": "A coarse sanity bound on the original registered training probes. Never select a mask from it."},
            "evaluation_gate": "Fresh original-format dual language exposure and ordinary AR/C4 thresholds, then old strict 800 "
                               "and original utility if all preceding gates pass. No use of past blind text for selection."}, training


def label_sensitivity(model, training):
    pending = {}
    domain_docs = {}
    statistics = {}

    def capture(layer):
        def remember(_module, args):
            feature = args[0]
            if feature.dtype != torch.bfloat16:
                raise ValueError("Require real BF16 SwiGLU features")
            if not feature.requires_grad:
                feature = feature.detach().requires_grad_(True)
            pending[layer] = feature
            return (feature,)
        return remember

    model.requires_grad_(False)
    with ExitStack() as stack:
        for i in LAYERS:
            module = model.model.layers[i].mlp.down_proj
            stack.enter_context(module.register_forward_pre_hook(capture(i)))
        for domain, splits in training.items():
            scores, measurements = [], []
            for ids in splits["fit"]:
                labels = torch.tensor(ids, device=DEVICE)
                hidden = model.model(input_ids=labels[None], use_cache=False).last_hidden_state[0, :-1]
                if sorted(pending) != list(LAYERS) or not hidden.requires_grad:
                    raise ValueError("True-label VJP did not reach the requested intermediate nodes")
                losses = []
                for h, y in zip(hidden.split(readout.CHUNK), labels[1:].split(readout.CHUNK), strict=True):
                    logits = model.lm_head(h)
                    if logits.dtype != torch.bfloat16 or logits.shape != (len(y), readout.VOCAB):
                        raise ValueError("The VJP needs the true original native vocabulary")
                    losses.append(cross_entropy(logits.float(), y, reduction="sum"))
                mean_loss = torch.stack(losses).sum() / (len(ids) - 1)
                out = torch.autograd.grad(mean_loss, [pending[i] for i in LAYERS])
                score = []
                for i, grad in zip(LAYERS, out, strict=True):
                    if grad.dtype != torch.bfloat16 or not grad.isfinite().all():
                        raise ValueError("Invalid native SwiGLU readout VJP")
                    first = -(pending[i].detach()[0].float() * grad[0].float())
                    score.append((first.sum(0).abs() + first.square().sum(0).sqrt()).cpu())
                pending.clear()
                scores.append(torch.stack(score))
                measurements.append({"true_label_positions": len(ids) - 1, "mean_nll": float(mean_loss.detach()), "VJP_calls": 1})
                print("True label VJP native FFN", domain, len(ids) - 1, measurements[-1]["mean_nll"], flush=True)
            domain_docs[domain] = torch.stack(scores).mean(0)
            statistics[domain] = measurements
    per_domain = torch.stack(list(domain_docs.values()))
    order = per_domain.amax(0).argsort(dim=-1, stable=True)[:, :CUT].sort(dim=-1).values
    chosen_risk = per_domain.gather(-1, order[None].expand(len(domain_docs), -1, -1))
    physical = {}
    for j, i in enumerate(LAYERS):
        physical[str(i + 1)] = {"removed_physical_swiglu_channels": order[j].tolist(),
                                "selected_mean_readout_risk_by_domain": {
                                    domain: float(chosen_risk[domain_index, j].mean())
                                    for domain_index, domain in enumerate(domain_docs)},
                                "maximum_selected_scalar_readout_risk": float(chosen_risk[:, j].max())}
    return physical, statistics


@torch.inference_mode()
def slice_and_check(model, selected, training):
    sequences = {(domain, j + 1): ids for domain, roles in training.items() for j, ids in enumerate(roles["probe"])}
    anchor_cache = readout.run_reference(model, sequences, DEVICE)
    changed = {}
    for i in LAYERS:
        mlp = model.model.layers[i].mlp
        mask = torch.ones(mlp.gate_proj.out_features, dtype=torch.bool, device=DEVICE)
        mask[selected[str(i + 1)]["removed_physical_swiglu_channels"]] = False
        keep = mask.nonzero().flatten()
        for kind, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            dense = getattr(mlp, kind)
            weight = dense.weight.index_select(axis, keep).contiguous()
            thin = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
            thin.weight = nn.Parameter(weight, requires_grad=False)
            setattr(mlp, kind, thin)
            changed[f"model.layers.{i}.mlp.{kind}.weight"] = weight.cpu()
        mlp.intermediate_size = len(keep)
    candidate = readout.measure(model, ARM, DEVICE, sequences, anchor_cache)
    diagnostics = {}
    for domain, _ in sequences:
        if domain in diagnostics:
            continue
        data = readout.describe([row for row in candidate if row["domain"] == domain])
        print("Physical FFN held training true readout", domain, data["delta_nll_vs_qualified"],
              data["anchor_softmax_kl_mean"], flush=True)
        diagnostics[domain] = data
    return diagnostics, candidate, changed


def export(frozen, training):
    anchor = frozen["anchor"]
    proof = Path(anchor["path"])
    check_files(proof, anchor["files"])
    model = prepared_student.__wrapped__(anchor, DEVICE)
    physical, fit = label_sensitivity(model, training)
    save(REPORT / "fixed_readout_vjp_mask.json", {"plan_sha256": sha256(REPORT / "plan.json"), "fit": fit,
                                                "physical_qualified_anchor_mask": physical})
    probes, raw, changed = slice_and_check(model, physical, training)
    width = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    del model
    gc.collect()
    nll = [d["delta_nll_vs_qualified"] for d in probes.values()]
    macro = sum(nll) / len(nll)
    checks = {"domains_true_nll": max(nll) <= MAX_DOMAIN_PROBE_NLL,
              "equal_domain_macro_nll": macro <= MAX_MACRO_PROBE_NLL,
              "domains_full_softmax_KL": max(d["anchor_softmax_kl_mean"] for d in probes.values()) <= MAX_DOMAIN_PROBE_KL}
    csv_save(REPORT / "probe_per_position.csv", raw)
    save(REPORT / "static_rank_transfer.json", {"intermediate_sizes_after": width, "training_probe_checks": checks,
         "probe_equal_domain_macro_true_nll_delta": macro, "probe_nll_and_KL": probes,
         "physical_132_channel_mask_sha256": sha256(REPORT / "fixed_readout_vjp_mask.json"),
         "probe_raw_sha256": sha256(REPORT / "probe_per_position.csv"), "admitted_for_export": all(checks.values())})
    print("True label physical FFN training decision", checks, macro, flush=True)
    if not all(checks.values()):
        raise ValueError("Fixed sanity gate rejected the sole VJP-selected physical mask; no artifact exported")
    values = load_file(proof / "model.safetensors")
    values.update(changed)
    count = sum(v.numel() for v in values.values()) + sum(
        v.numel() for v in load_file(proof / "vocabulary.safetensors").values())
    if count != frozen["parameters"] or anchor["parameters"] - count != DELTA:
        raise ValueError("The fixed physical 132 channel budget is inconsistent")
    path = WORK / ARM
    path.mkdir(parents=True, exist_ok=True)
    for asset in (*ASSETS, "vocabulary.safetensors"):
        shutil.copyfile(proof / asset, path / asset)
    config, mapping = read(proof / "config.json"), read(proof / "mapping.json")
    save(path / "config.json", {**config, "intermediate_sizes": width})
    save(path / "mapping.json", {**mapping, "parameters": count})
    tmp = path / "model.partial"
    save_file(values, tmp, metadata={"format": "pt"})
    tmp.replace(path / "model.safetensors")
    files = {name: sha256(path / name) for name in (*FILES, "vocabulary.safetensors")}
    if any(files[k] != anchor["files"][k] for k in ("tokenizer.json", "vocabulary.safetensors")):
        raise ValueError("Original rank128 vocabulary changed during native shrink")
    save(REPORT / "construction.json", {**anchor, "path": str(path), "files": files, "parameters": count,
         "original_staged_runtime_sha256": read(RECEIPT)["state_sha256"], "plan_sha256": sha256(REPORT / "plan.json")})
    print("Physical VJP-selected FFN count", count, "teacher-relative saving",
          100 * (1 - count / frozen["teacher_parameters"]), flush=True)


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
        frozen, training = freeze()
        lock = REPORT / "plan.json"
        if lock.exists() and read(lock) != frozen:
            raise ValueError("Precommitted VJP slice rule changed")
        if not lock.exists():
            save(lock, frozen)
        if (REPORT / "construction.json").exists():
            raise ValueError("The only frozen VJP mask has already been exported")
        export(frozen, training)
    else:
        with patch.object(capacity, "REPORT", REPORT):
            capacity.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-rank128-ffn132-true-NLL-v1",
                            HISTORY=[*screen.HISTORY, capacity.OLD_CAPACITY, capacity.OUT/"protocol.json",
                                     calibration.OUT/"protocol.json", replay.OUT/"protocol.json", q_planes.OUT/"protocol.json",
                                     q_fold.OUT/"protocol.json", allocated.OUT/"protocol.json", joint.OUT/"protocol.json"]):
            screen.prepare() if action == "freeze" else screen.run()
