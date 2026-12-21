"""Fold deleted Qwen2 query directions into equal-budget adjacent RoPE planes."""

import argparse
import gc
import shutil
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
import score_qwen15b_q_planes as q_planes
import score_qwen15b_rank128_ffn_calibrated as calibrated
import score_qwen15b_rank128_ffn_capacity as capacity
import score_qwen15b_rank128_ffn_layer_replay as replay
import score_qwen15b_rank96_weight_parent as screen
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, FILES, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_query_planes import BiasFilledQuery

REPORT = q_planes.REPORT.with_name("qwen15b_rank128_query_plane_fold")
OUT = REPORT / "fresh_capacity_screen"
WORK = q_planes.WORK.with_name("qwen15b_rank128_query_plane_fold")
ARM = "rank128_weight_parent_query280_fold"
ANCHOR, DEVICE = q_planes.ANCHOR, q_planes.DEVICE
HALF = q_planes.DIMENSION // 2
NEIGHBORS, RIDGE, LIMIT = 2, .10, .02


def freeze():
    anchor, training, docs, counts = calibrated.inputs()
    earlier = read(q_planes.REPORT / "plan.json")
    if (docs != earlier["training_only_sources"] or counts != earlier["unique_training_body_tokens"]
            or anchor != earlier["anchor"]):
        raise ValueError("No change to the registered training-only partition or anchor is permitted")
    frozen = read(q_planes.REPORT / "construction.json")
    refs = (Path(__file__), Path(q_planes.__file__), Path(calibrated.__file__),
            Path("src/drydistill/qwen_query_planes.py"), q_planes.REPORT / "plan.json",
            q_planes.REPORT / "construction.json", ANCHOR / "construction.json", RECEIPT)
    return {"anchor": anchor, "teacher": earlier["teacher"], "teacher_parameters": earlier["teacher_parameters"],
            "parameters": frozen["parameters"], "additional_parameters_removed": q_planes.DELTA,
            "initial_physical_query_candidate": frozen, "training_only_sources": docs, "unique_training_body_tokens": counts,
            "source_sha256": {str(p): sha256(p) for p in refs},
            "fixed_mask": "No dropped or retained Q coordinate may change. Preserve the existing missing-axis constants. "
                          "All QKV shapes, FFN, tokenizer and tied rank128 vocabulary/output residual keep the existing budget.",
            "fixed_fit": {"same_head_nearest_retained_planes_per_drop": NEIGHBORS, "ridge_relative_mean_gram_diagonal": RIDGE,
                          "relative_retained_weight_row_cap_before_bfloat16": LIMIT,
                          "rule": "Take actual dropped BF16 pre-RoPE Q activations minus their existing fixed constants. "
                                  "For each drop, construct the exact linear logit features of routing either residual "
                                  "coordinate into either coordinate of the two nearest retained planes in that head. "
                                  "Use the original causal softmax to center each feature and the total missed query "
                                  "logit residual per query. Fit the aggregate normalized-domain weighted ridge in "
                                  "≤16 dimensions per head with no head or gradient training. Fold the coefficients "
                                  "into the already stored Q weight rows and biases. No additional persisted parameters.",
                          "independent_training_probe_admission": "For a layer to be written back, real native BF16 SDPA/O "
                                                                  "output MSE improves in all seven original held-aside "
                                                                  "training domains and the equal-domain relative mean "
                                                                  "improves at least 1%. At least one layer must be accepted "
                                                                  "or no new artifact is exported."}}, training


def basis_pairs(planes):
    split = defaultdict(list)
    by_head = {h: {p % HALF for p in planes if p // HALF == h} for h in range(q_planes.HEADS)}
    for head, missing in by_head.items():
        for dropped in sorted(missing):
            close = sorted(set(range(HALF)) - missing, key=lambda axis: (abs(axis - dropped), axis))[:NEIGHBORS]
            for saved in close:
                for old_component in (0, 1):
                    for receiving_component in (0, 1):
                        old_row = head * q_planes.DIMENSION + dropped + old_component * HALF
                        new_row = head * q_planes.DIMENSION + saved + receiving_component * HALF
                        split[head].append((old_row, new_row, saved, receiving_component))
    return split


def design(row, projector, pairs):
    query, key = q_planes.rotate(row["query"], row["key"], row["rope"])
    withheld = row["query"].clone()
    dropped = torch.ones(query.shape[0] * query.shape[2], device=DEVICE, dtype=torch.bool)
    dropped[projector.keep] = False
    withheld[:, dropped] = projector.bias[dropped]
    compressed, _ = q_planes.rotate(withheld, row["key"], row["rope"])
    original_logits = q_planes.full_logits(query, key)
    target = q_planes.full_logits(query - compressed, key)
    probs, _ = q_planes.causal_probabilities(original_logits)
    cos, sin = (x[0, :, :HALF].float() for x in row["rope"])
    scale = q_planes.DIMENSION ** -.5
    for head, entries in pairs.items():
        fields = []
        for source, _, frequency, side in entries:
            x, y = key[head, :, frequency], key[head, :, frequency + HALF]
            c, s = cos[:, frequency], sin[:, frequency]
            receiver = c[:, None] * x + s[:, None] * y if side == 0 else c[:, None] * y - s[:, None] * x
            signal = row["query"][:, source].float() - projector.bias[source].float()
            fields.append(receiver * signal[:, None] * scale)
        weight = probs[head]
        features = torch.stack(fields, dim=-1)
        features -= (features * weight[:, :, None]).sum(dim=1, keepdim=True)
        weighted = (features * weight.sqrt()[:, :, None]).flatten(0, 1)
        values = target[head]
        values = (values - (values * weight).sum(dim=1, keepdim=True)) * weight.sqrt()
        yield head, weighted.T @ weighted, weighted.T @ values.flatten()


@torch.inference_mode()
def fit(original, compact, rows, masks):
    mapping = basis_pairs(masks)
    group = {key: row for key, row in rows.items() if key[1] == "fit"}
    counts = defaultdict(int)
    for key, row in group.items():
        counts[key[0]] += len(row["query"])
    terms = {head: (torch.zeros(len(pairs), len(pairs), device=DEVICE), torch.zeros(len(pairs), device=DEVICE))
             for head, pairs in mapping.items()}
    for key, row in group.items():
        domain_scale = 1 / counts[key[0]]
        for head, gram, rhs in design(row, compact, mapping):
            total_gram, total_rhs = terms[head]
            total_gram.add_(gram, alpha=domain_scale)
            total_rhs.add_(rhs, alpha=domain_scale)
    change = torch.zeros_like(original.weight, dtype=torch.float32)
    bias_change = torch.zeros_like(original.bias, dtype=torch.float32)
    for head, (gram, rhs) in terms.items():
        penalty = RIDGE * gram.diagonal().mean().clamp_min(1e-12)
        gram.diagonal().add_(penalty)
        coefficients = torch.linalg.solve(gram, rhs)
        for gain, (source, destination, _, _) in zip(coefficients, mapping[head], strict=True):
            change[destination] += gain * original.weight[source].float()
            bias_change[destination] += gain * (original.bias[source].float() - compact.bias[source].float())
    change, bias_change_kept = change[compact.keep], bias_change[compact.keep]
    maximum = LIMIT * compact.weight.float().norm(dim=-1)
    cap = (maximum / change.norm(dim=-1).clamp_min(1e-20)).clamp_max(1)
    new = BiasFilledQuery(q_planes.HIDDEN, q_planes.HEADS, q_planes.DIMENSION, masks, device=DEVICE, dtype=torch.bfloat16)
    new.weight.copy_((compact.weight.float() + cap[:, None] * change).to(torch.bfloat16))
    new.bias.copy_(compact.bias)
    new.bias.index_copy_(0, compact.keep, (compact.bias[compact.keep].float() + cap * bias_change_kept).to(torch.bfloat16))
    if not new.weight.isfinite().all() or not new.bias.isfinite().all():
        raise ValueError("Nonfinite BF16 attention compensation")
    return new, {str(head + 1): len(entries) for head, entries in mapping.items()}


@torch.inference_mode()
def export(plan, training):
    anchor = plan["anchor"]
    initial = plan["initial_physical_query_candidate"]
    path = Path(initial["path"])
    check_files(Path(anchor["path"]), anchor["files"])
    check_files(path, initial["files"])
    model = prepared_student(anchor, DEVICE)
    token_docs = {(domain, role, i): ids for domain, groups in training.items() for role, values in groups.items()
                  for i, ids in enumerate(values)}
    activation = q_planes.capture(model, token_docs)
    state = load_file(path / "model.safetensors")
    masks = read(path / "config.json")["drydistill_qwen_query_planes"]
    audit, updated = {}, {}
    for i, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        prefix = f"model.layers.{i}.self_attn.q_proj."
        baseline = BiasFilledQuery(q_planes.HIDDEN, q_planes.HEADS, q_planes.DIMENSION, masks[i],
                                   device=DEVICE, dtype=torch.bfloat16)
        baseline.weight.copy_(state[prefix + "weight"])
        baseline.bias.copy_(state[prefix + "bias"])
        candidate, fit_sizes = fit(attention.q_proj, baseline, activation[i], masks[i])
        reference = q_planes.probe(attention, baseline, activation[i])
        proposal = q_planes.probe(attention, candidate, activation[i])
        activation[i] = None
        difference = {name: 100 * (proposal[name]["squared_error"] /
                                   max(ref["squared_error"], 1e-20) - 1) for name, ref in reference.items()}
        passed = (all(v < 0 for v in difference.values()) and sum(difference.values()) / len(difference) <= -1)
        changed = (candidate.weight.view(torch.int16) != baseline.weight.view(torch.int16)).any(dim=-1)
        if passed:
            updated[prefix + "weight"] = candidate.weight.cpu().contiguous()
            updated[prefix + "bias"] = candidate.bias.cpu().contiguous()
        audit[str(i + 1)] = {"updated": passed, "fit_dimensions_per_head": fit_sizes,
                             "actual_BF16_probe_baseline": reference, "actual_BF16_probe_proposal": proposal,
                             "proposed_attention_output_squared_error_delta_pct_by_domain": difference,
                             "proposed_attention_output_squared_error_delta_pct_mean": sum(difference.values()) / len(difference),
                             "proposed_changed_retained_weight_rows": int(changed.sum())}
        print("Q fold native held training probe", i + 1, passed, round(max(difference.values()), 5),
              round(sum(difference.values()) / len(difference), 5), flush=True)
    del model
    gc.collect()
    layers = [layer for layer, fields in audit.items() if fields["updated"]]
    save(REPORT / "static_rank_transfer.json", {"by_layer": audit, "accepted_layers": layers,
         "reused_query_mask": masks, "additional_persisted_parameters": 0, "physically_unchanged_query_budget": plan["parameters"]})
    if not updated:
        raise ValueError("Seven-domain independent training probe did not admit any layer; no artifact exported")
    state.update(updated)
    count = sum(w.numel() for w in state.values()) + sum(
        w.numel() for w in load_file(path / "vocabulary.safetensors").values())
    if count != plan["parameters"]:
        raise ValueError("Folding has to keep the true compact budget")
    result = WORK / ARM
    result.mkdir(parents=True, exist_ok=True)
    for asset in (*ASSETS, "vocabulary.safetensors", "mapping.json", "config.json"):
        shutil.copyfile(path / asset, result / asset)
    temporary = result / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(result / "model.safetensors")
    files = {name: sha256(result / name) for name in (*FILES, "vocabulary.safetensors")}
    if any(files[name] != initial["files"][name] for name in files if name != "model.safetensors"):
        raise ValueError("The fold must preserve all non-weight files byte for byte")
    save(REPORT / "construction.json", {**initial, "path": str(result), "files": files,
         "plan_sha256": sha256(REPORT / "plan.json"), "original_staged_runtime_sha256": read(RECEIPT)["state_sha256"]})
    print("Genuine same-budget folded query", count, "accepted layers", layers, flush=True)


def native(device):
    with patch.object(q_planes, "REPORT", REPORT):
        return q_planes.native(device)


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
            raise ValueError("A frozen same-budget query compensation cannot be changed")
        if not lock.exists():
            save(lock, plan)
        if (REPORT / "construction.json").exists():
            raise ValueError("The sole fixed physical folded candidate already exists")
        export(plan, training)
    else:
        with patch.object(capacity, "REPORT", REPORT):
            capacity.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-rank128-query-fold-near-280-v1",
                            HISTORY=[*screen.HISTORY, capacity.OLD_CAPACITY, capacity.OUT / "protocol.json",
                                     calibrated.OUT / "protocol.json", replay.OUT / "protocol.json",
                                     q_planes.OUT / "protocol.json"]):
            screen.prepare() if action == "freeze" else screen.run()
