"""One robust, BF16-capped readout step on existing compact Qwen query biases."""

import argparse
import gc
import math
import shutil
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import cross_entropy

import diagnose_qwen15b_a_native_readout as readout
from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
from report_query_frontier import save as csv_save
import score_qwen15b_joint_query_ffn as joint
import score_qwen15b_q_plane_allocation as allocated
import score_qwen15b_q_plane_fold as q_fold
import score_qwen15b_q_planes as uniform
import score_qwen15b_rank128_ffn_calibrated as calibration
import score_qwen15b_rank128_ffn_capacity as capacity
import score_qwen15b_rank128_ffn_layer_replay as replay
import score_qwen15b_rank96_weight_parent as screen
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, FILES, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = uniform.REPORT.with_name("qwen15b_rank128_query_bias_readout")
OUT = REPORT / "fresh_capacity_screen"
WORK = uniform.WORK.with_name("qwen15b_rank128_query_bias_readout")
ARM = "rank128_weight_parent_query280_bias_readout"
ANCHOR = uniform.ANCHOR
DEVICE = "cuda:6"
ELEMENT_FP64, HEAD_FP64 = .025, .006
ELEMENT_BF16, HEAD_BF16 = .03, .007
NLL_TOL, NLL_MACRO = .0005, -.0001
KL_ABS, KL_REL = .00002, .05


def freeze(device):
    anchor, training, docs, counts = calibration.inputs()
    old = read(uniform.REPORT / "plan.json")
    if docs != old["training_only_sources"] or counts != old["unique_training_body_tokens"]:
        raise ValueError("The exact old seven-domain split must be reused")
    baseline = read(uniform.REPORT / "construction.json")
    if baseline["parameters"] != anchor["parameters"] - 860160:
        raise ValueError("Expected the 280-plane physical query baseline")
    names = (Path(__file__), Path(readout.__file__), Path(calibration.__file__), Path(uniform.__file__),
             Path("src/drydistill/qwen_query_planes.py"), uniform.REPORT / "construction.json",
             uniform.REPORT / "plan.json", ANCHOR / "construction.json", RECEIPT)
    rules = {"anchor": anchor, "teacher": old["teacher"], "teacher_parameters": old["teacher_parameters"],
             "parameters": baseline["parameters"], "additional_parameters_removed": 860160,
             "fixed_uniform_280_query_baseline": baseline, "source_sha256": {str(p): sha256(p) for p in names},
             "device": device, "registered_training_only_documents": docs, "unique_training_body_tokens": counts,
             "trainable_only": "Already persisted BF16 Q-projection bias slots in retained coordinates; "
                               "removed coordinates, every Q weight and all other model tensors stay unchanged.",
             "fit_rule": "Keep the model in eval mode, freeze all tensors except original Q biases, and compute "
                         "one autograd VJP of true next-token NLL per language/Web on its fit-only documents. "
                         "Use native BF16 SDPA/O and full logical-vocabulary native head; FP32 cross-entropy. "
                         "In bias-scaled coordinates, normalize each of the seven retained-axis gradient vectors "
                         "and solve the minimum Euclidean norm direction with seven equal negative inner products.",
             "one_step": {"relative_item_head_rms_floor": .05, "pre_BF16_element_cap": ELEMENT_FP64,
                          "pre_BF16_head_l2_cap": HEAD_FP64, "actual_BF16_element_cap": ELEMENT_BF16,
                          "actual_BF16_head_l2_cap": HEAD_BF16,
                          "quantization": "Use a single global step set by the frozen pre-BF16 element and head caps. "
                                          "Round to BF16. An element violating the actual cap is reset to its original "
                                          "bias, and a head violating its actual cap is reset entirely. No dose search."},
             "independent_training_probe_gates": {"actual_step_gradient_dot_strictly_negative_each_fit_domain": True,
                                                  "maximum_per_domain_true_nll_delta_nats_per_target": NLL_TOL,
                                                  "maximum_equal_domain_macro_true_nll_delta_nats_per_target": NLL_MACRO,
                                                  "maximum_anchor_softmax_KL_increase_nats": "max(relative tolerance times old KL, absolute tolerance)",
                                                  "relative_anchor_KL_tolerance": KL_REL, "absolute_anchor_KL_tolerance": KL_ABS},
             "natural_gate": "Same four fresh natural gates versus qualified rank128, then complete 800 strict and original utility. "
                             "No test IDs, blind outcomes or closed quality protocols influence candidate construction."}
    return rules, training


def biases(model):
    return tuple(layer.self_attn.q_proj.bias for layer in model.model.layers)


def one_gradient(model, parameters, documents, device):
    loss, total = [], 0
    for row in documents:
        ids = torch.tensor(row, device=device)
        hidden = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
        target = ids[1:]
        total += len(target)
        for piece, labels in zip(hidden[:-1].split(readout.CHUNK), target.split(readout.CHUNK), strict=True):
            logits = model.lm_head(piece)
            if logits.shape != (len(labels), 151936) or logits.dtype != torch.bfloat16:
                raise ValueError("VJP needs the same native BF16 full logical-vocabulary output")
            loss.append(cross_entropy(logits.float(), labels, reduction="sum"))
    objective = torch.stack(loss).sum() / total
    result = torch.autograd.grad(objective, parameters)
    if any(not tensor.isfinite().all() for tensor in result):
        raise ValueError("One domain has an invalid native BF16 readout gradient")
    return torch.stack([g.detach().cpu() for g in result]).double(), float(objective.detach()), total


def solve(old, kept, gradients):
    heads = (uniform.LAYERS, uniform.HEADS, uniform.DIMENSION)
    old, kept = old.reshape(heads), kept.reshape(heads)
    reference = old.double()
    head_norm = (reference * kept).norm(dim=-1)
    weight = torch.maximum(reference.abs(), .05 * head_norm[:, :, None] / kept.sum(-1, keepdim=True).sqrt())
    scaled = torch.stack([g.reshape(heads) * weight * kept for g in gradients.values()])
    scaled_norm = scaled.flatten(1).norm(dim=-1)
    if (scaled_norm <= 0).any():
        raise ValueError("The fixed retained-axis system has a zero gradient domain")
    unit = scaled.flatten(1) / scaled_norm[:, None]
    gram = unit @ unit.T
    lagrange = torch.linalg.solve(gram, torch.ones(len(unit), dtype=torch.float64))
    normalized_direction = -(unit.T @ lagrange).reshape(heads)
    native_direction = normalized_direction * weight * kept
    head_magnitude = native_direction.norm(dim=-1)
    max_element = normalized_direction.abs().max()
    largest_head_ratio = (head_magnitude / head_norm.clamp_min(1e-20)).max()
    if max_element <= 0 or largest_head_ratio <= 0:
        raise ValueError("The fixed bias direction had no real support")
    dose = min(ELEMENT_FP64 / float(max_element), HEAD_FP64 / float(largest_head_ratio))
    proposed = (reference + dose * native_direction).bfloat16()
    too_far = (proposed.double() - reference).abs() > ELEMENT_BF16 * weight
    proposed = torch.where(kept & ~too_far, proposed, old)
    head_ratio = (proposed.double() - reference).norm(dim=-1) / head_norm.clamp_min(1e-20)
    proposed = torch.where((head_ratio <= HEAD_BF16)[:, :, None], proposed, old)
    delta = (proposed.double() - reference).reshape_as(next(iter(gradients.values())))
    true_dots = {domain: float((raw * delta).sum()) for domain, raw in gradients.items()}
    if not proposed.isfinite().all() or (delta.reshape(heads)[~kept] != 0).any():
        raise ValueError("The single quantized dose exceeded the retained-axis scope")
    return proposed.reshape_as(delta), {"normalized_gradient_gram": gram.tolist(), "global_fixed_dose": dose,
                                         "native_actual_BF16_each_fit_directional_nll_derivative": true_dots,
                                         "active_BF16_retained_coordinates": int((delta != 0).sum()),
                                         "actual_max_head_relative_l2": float(
                                             ((proposed.double()-reference).norm(dim=-1) / head_norm.clamp_min(1e-20)).max()),
                                         "actual_max_normalized_element": float(
                                             ((proposed.double()-reference).abs() / weight.clamp_min(1e-20)).max()),
                                         "BF16_element_resets": int(too_far.sum()),
                                         "BF16_head_resets": int((head_ratio > HEAD_BF16).sum())}


def probes(model, anchor, sequences, device, candidate):
    frozen = prepared_student(anchor, device)
    anchors = readout.run_reference(frozen, sequences, device)
    del frozen
    gc.collect()
    torch.cuda.empty_cache()
    baseline = readout.measure(model, "uniform_query_280", device, sequences, anchors)
    with torch.no_grad():
        for old, proposed in zip(biases(model), candidate, strict=True):
            old.copy_(proposed)
    current = readout.measure(model, "query_bias_readout", device, sequences, anchors)
    summary = {}
    for domain, _ in sequences:
        if domain in summary:
            continue
        before = readout.describe([row for row in baseline if row["domain"] == domain])
        after = readout.describe([row for row in current if row["domain"] == domain])
        delta = after["mean_nll"] - before["mean_nll"]
        kl = after["anchor_softmax_kl_mean"] - before["anchor_softmax_kl_mean"]
        kl_guard = max(KL_ABS, KL_REL * before["anchor_softmax_kl_mean"])
        summary[domain] = {"before": before, "after": after, "true_nll_delta_nats_per_target": delta,
                           "true_relative_ppl_pct": 100 * math.expm1(delta), "anchor_KL_delta_nats": kl,
                           "allowed_anchor_KL_delta_nats": kl_guard,
                           "passes_nll": delta <= NLL_TOL, "passes_KL": kl <= kl_guard}
        print("Frozen bias readout probe", domain, "NLL delta", delta, "KL delta", kl, flush=True)
    return summary, [*baseline, *current]


def construct(plan, training, device):
    baseline = plan["fixed_uniform_280_query_baseline"]
    directory = Path(baseline["path"])
    check_files(directory, baseline["files"])
    model = uniform.native.__wrapped__(device)
    model.requires_grad_(False)
    parameters = biases(model)
    for bias in parameters:
        if bias.is_inference():
            raise ValueError("The native Qwen bias must be loaded as a real autograd tensor")
        bias.requires_grad_(True)
    initial = torch.stack([bias.detach().cpu().clone() for bias in parameters])
    kept = torch.zeros_like(initial, dtype=torch.bool)
    for i, layer in enumerate(model.model.layers):
        kept[i, layer.self_attn.q_proj.keep.cpu()] = True
    fit_stats, gradients = {}, {}
    for domain, docs in training.items():
        gradients[domain], nll, targets = one_gradient(model, parameters, docs["fit"], device)
        fit_stats[domain] = {"true_mean_nll": nll, "targets": targets, "VJP_calls": 1,
                             "retained_axis_gradient_l2": float(gradients[domain][kept].norm())}
        print("True native BF16 input loss VJP", domain, targets, nll, fit_stats[domain]["retained_axis_gradient_l2"], flush=True)
    proposed, calculation = solve(initial, kept, gradients)
    model.requires_grad_(False)
    sequences = {(domain, j + 1): row for domain, data in training.items() for j, row in enumerate(data["probe"])}
    summary, raw = probes(model, plan["anchor"], sequences, device, proposed)
    macro = sum(probe["true_nll_delta_nats_per_target"] for probe in summary.values()) / len(summary)
    passed = {"BF16_actual_direction_each_fit_domain": all(x < 0 for x in calculation[
                  "native_actual_BF16_each_fit_directional_nll_derivative"].values()),
              "each_probe_domain_nll": all(x["passes_nll"] for x in summary.values()),
              "probe_macro_nll": macro <= NLL_MACRO,
              "each_probe_domain_KL": all(x["passes_KL"] for x in summary.values())}
    csv_save(REPORT / "probe_per_position.csv", raw)
    save(REPORT / "static_rank_transfer.json", {"fit_readout_VJP": fit_stats, "single_fixed_dose": calculation,
         "independent_true_label_probe": summary, "macro_true_nll_delta_nats_per_target": macro,
         "admitted_for_export": all(passed.values()), "checks": passed,
         "probe_raw_sha256": sha256(REPORT / "probe_per_position.csv")})
    print("Frozen one-step readout probe decision", passed, "macro true NLL", macro, flush=True)
    if not all(passed.values()):
        raise ValueError("Rejected by independent training-only true-label / KL guard; no physical artifact exported")
    del model
    gc.collect()
    state = load_file(directory / "model.safetensors")
    for i, bias in enumerate(proposed):
        state[f"model.layers.{i}.self_attn.q_proj.bias"] = bias.contiguous()
    if sum(t.numel() for t in state.values()) + sum(
            t.numel() for t in load_file(directory / "vocabulary.safetensors").values()) != plan["parameters"]:
        raise ValueError("The bias update must retain the already physical count")
    output = WORK / ARM
    output.mkdir(parents=True, exist_ok=True)
    for name in (*ASSETS, "vocabulary.safetensors", "config.json", "mapping.json"):
        shutil.copyfile(directory / name, output / name)
    tmp = output / "model.partial"
    save_file(state, tmp, metadata={"format": "pt"})
    tmp.replace(output / "model.safetensors")
    files = {name: sha256(output / name) for name in (*FILES, "vocabulary.safetensors")}
    if any(files[name] != baseline["files"][name] for name in files if name != "model.safetensors"):
        raise ValueError("The one-step should only alter existing BF16 model bias tensors")
    save(REPORT / "construction.json", {**baseline, "path": str(output), "files": files,
         "plan_sha256": sha256(REPORT / "plan.json")})


def native(device):
    with patch.object(uniform, "REPORT", REPORT):
        return uniform.native(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "freeze", "run"))
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if args.action == "export":
        plan, training = freeze(args.device)
        lock = REPORT / "plan.json"
        if lock.exists() and read(lock) != plan:
            raise ValueError("The single readout candidate's objective and dose are fixed")
        if not lock.exists():
            save(lock, plan)
        if (REPORT / "construction.json").exists():
            raise ValueError("The one physical candidate is already frozen")
        construct(plan, training, args.device)
    else:
        with patch.object(capacity, "REPORT", REPORT):
            capacity.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=args.device, load_native=native,
                            SALT="qwen15b-retained-Q-bias-readout-v1",
                            HISTORY=[*screen.HISTORY, capacity.OLD_CAPACITY, capacity.OUT / "protocol.json",
                                     calibration.OUT / "protocol.json", replay.OUT / "protocol.json",
                                     uniform.OUT / "protocol.json", q_fold.OUT / "protocol.json",
                                     allocated.OUT / "protocol.json", joint.OUT / "protocol.json"]):
            screen.prepare() if args.action == "freeze" else screen.run()
