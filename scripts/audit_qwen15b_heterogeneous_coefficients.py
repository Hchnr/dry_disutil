"""Static fixed-byte alternative to reducing all rows to rank 96."""

import math
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from audit_qwen15b_six_term_tail_residual import script
from audit_qwen15b_weight_parent_tail_residual import inverse
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE
import replay_qwen15b_packed_tail_natural as replay
import score_qwen15b_packed_tail_natural as scorer
import score_qwen15b_rank128_ffn_capacity as ffn
from score_qwen15b_vocab_subspace import EMBED, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

OUT = ffn.REPORT / "heterogeneous_coefficients"
TOTAL, FULL, REDUCED = 25_170, 128, 64
OLD_DELTA = 854_592
METADATA_ROW = 16 + 4 + 4
NET_PER_ROW = 2 * (FULL - REDUCED) - METADATA_ROW
MASK, BASIS_MASK, HEADER_RESERVE = math.ceil(TOTAL / 8), math.ceil(FULL / 8), 4096
REDUCED_ROWS = math.ceil((2 * OLD_DELTA + MASK + BASIS_MASK + HEADER_RESERVE) / NET_PER_ROW)
CONTEXTS = (ffn.OLD_CAPACITY, ffn.OUT / "protocol.json")


def registration():
    prior = ffn.locked_plan()
    refs = (Path(__file__), Path(replay.__file__), ffn.ANCHOR / "construction.json",
            ffn.REPORT / "plan.json", RECEIPT)
    return {"anchor": prior["anchor"], "teacher": prior["teacher"],
            "source_sha256": {str(p): sha256(p) for p in refs},
            "planned_exposure_audit_protocols": {str(p): sha256(p) for p in CONTEXTS},
            "new_calibration_tokens": 0,
            "codec_arithmetic": {"total_low_rows": TOTAL, "full_axes": FULL, "reduced_axes": REDUCED,
                                 "target_removed_coefficients": OLD_DELTA,
                                 "minimum_reduced_rows_if_counting_only_coefficients": math.ceil(OLD_DELTA / (FULL - REDUCED)),
                                 "reduced_rows_with_metadata": REDUCED_ROWS,
                                 "untouched_full_coefficient_rows": TOTAL - REDUCED_ROWS,
                                 "omitted_BF16_coefficients": REDUCED_ROWS * (FULL - REDUCED),
                                 "derived_original_8_encoded_words_bytes_per_reduced_row": 16,
                                 "derived_original_scale_f32_bytes_per_reduced_row": 4,
                                 "resolved_original_parent_index_i32_bytes_per_reduced_row": 4,
                                 "reduced_row_mask_bytes": MASK, "retained_axes_mask_bytes": BASIS_MASK,
                                 "file_header_and_schema_reserve_bytes": HEADER_RESERVE,
                                 "net_storage_saving_bytes_if_exported": NET_PER_ROW * REDUCED_ROWS - MASK - BASIS_MASK - HEADER_RESERVE,
                                 "new_basis_parameter_count": 0},
            "weight_only_selection": "Keep the 64 existing axes with greatest sum of per-row normalized individual squared "
                                     "coordinate contributions, stable axis ties. Given those exact 64 BF16 vectors, "
                                     "solve for least-squares representation of every original decoded input row in FP64. "
                                     "Round solved coefficients to BF16. Rank each row by max of perturbation RMS normalized "
                                     "by old input row norm or exact teacher row norm; lowest-risk rows have 64 axes, others preserve "
                                     "all original 128 coefficients. Preserve the original encoded output residual identities and gains. "
                                     "No writing-system or exposed target information is used to pick axes or rows.",
            "native_candidate_static_admittance": {"all_weighted_input_relative_rms_pct_at_most": 12.0,
                                                   "CJK_and_Cyrillic_input_relative_row_rms_p90_pct_at_most": 20.0,
                                                   "each_CJK_and_Cyrillic_output_relative_teacher_rms_increase_pp_at_most": .5}}


def vector_lengths(weights):
    return np.einsum("ij,ij->i", weights, weights)


def static_weights(plan):
    anchor = Path(plan["anchor"]["path"])
    teacher = Path(plan["teacher"]["path"])
    state_sha = read(RECEIPT)["state_sha256"]
    for path, digest in ((STATE, state_sha),
                         (anchor / "vocabulary.safetensors", plan["anchor"]["files"]["vocabulary.safetensors"]),
                         (anchor / "model.safetensors", plan["anchor"]["files"]["model.safetensors"]),
                         (anchor / "mapping.json", plan["anchor"]["files"]["mapping.json"]),
                         (anchor / "tokenizer.json", plan["anchor"]["files"]["tokenizer.json"]),
                         (teacher / "model.safetensors", plan["teacher"]["files"]["model.safetensors"])):
        if sha256(path) != digest:
            raise ValueError(f"The frozen static input changed: {path}")
    vocabulary = load_file(anchor / "vocabulary.safetensors")
    state = load_file(STATE)
    c = state["coefficients"].float().numpy().astype(np.float64)
    b = vocabulary["basis"].float().numpy().astype(np.float64)
    if c.shape != (TOTAL, FULL) or b.shape != (FULL, ffn.HIDDEN):
        raise ValueError("Static basis and coefficients diverged from known rank128")
    mapping = read(anchor / "mapping.json")
    exact_count = mapping["physical_size"]
    representatives = inverse(torch.tensor(mapping["tail_to_prototype"]), exact_count, TOTAL)
    with safe_open(teacher / "model.safetensors", framework="pt") as f:
        true = f.get_tensor(EMBED).index_select(0, representatives).float().numpy()
    gram = b @ b.T
    input_energy = np.einsum("ij,ij->i", c @ gram, c)
    true_energy = vector_lengths(true)
    importance = (np.square(c) / np.maximum(input_energy[:, None], 1e-30)).sum(axis=0) * np.diag(gram)
    axes = np.sort(np.argsort(-importance, kind="stable")[:REDUCED])
    reduced_gram = gram[np.ix_(axes, axes)]
    solved = np.linalg.solve(reduced_gram, (c @ gram[:, axes]).T).T
    rounded = torch.from_numpy(solved.copy()).to(torch.bfloat16).float().numpy().astype(np.float64)
    delta = -c.copy()
    delta[:, axes] += rounded
    drift = np.maximum(np.einsum("ij,ij->i", delta @ gram, delta), 0)
    risk = np.maximum(drift / np.maximum(input_energy, 1e-30), drift / np.maximum(true_energy, 1e-30))
    reduced_rows = np.sort(np.argsort(risk, kind="stable")[:REDUCED_ROWS])
    keep64 = np.zeros(TOTAL, dtype=bool)
    keep64[reduced_rows] = True
    delta[~keep64] = 0
    drift[~keep64] = 0
    save(OUT / "weight_only_selection.json", {"plan_sha256": sha256(OUT / "plan.json"),
         "full_basis_directions_present": FULL, "cheap_row_directions": axes.tolist(),
         "cheap_physical_low_row_indices": reduced_rows.tolist(), "original_base_encoded_state_sha256": state_sha})
    old_out_error, new_out_error = np.empty(TOTAL), np.empty(TOTAL)
    gains = state["correction"].numpy()
    indices = state["indices"].numpy()
    with safe_open(anchor / "model.safetensors", framework="pt") as f:
        parents = f.get_tensor(EMBED).float().numpy()
    dictionary = state["directions"].float().numpy()
    directions = np.concatenate((dictionary, parents))
    for start in range(0, TOTAL, 512):
        span = slice(start, start + 512)
        old_error = c[span] @ b - true[span]
        for term in range(indices.shape[1]):
            old_error += directions[indices[span, term]] * gains[span, term, None]
        old_out_error[span] = vector_lengths(old_error)
        new_out_error[span] = vector_lengths(old_error + delta[span] @ b)
    tok = Tokenizer.from_file(str(anchor / "tokenizer.json"))
    names = np.array([script(tok.decode([int(id)], skip_special_tokens=False)) for id in representatives.tolist()])
    scopes = {"all": np.ones(TOTAL, dtype=bool), **{key: names == key for key in set(names)}}
    summaries = {}
    for name, mask in sorted(scopes.items()):
        tail = mask & keep64
        row_drift = np.sqrt(drift[mask] / np.maximum(input_energy[mask], 1e-30)) * 100
        row_drift_reduced = row_drift[keep64[mask]]
        summaries[name] = {"rows": int(mask.sum()), "reduced_rows": int(tail.sum()),
                           "input_relative_row_rms_median_pct": float(np.median(row_drift)),
                           "input_relative_row_rms_p90_pct": float(np.quantile(row_drift, .9)),
                           "input_relative_row_rms_p99_pct": float(np.quantile(row_drift, .99)),
                           "only_reduced_rows_p90_pct": float(np.quantile(row_drift_reduced, .9)) if len(row_drift_reduced) else None,
                           "input_relative_rms_pct": 100 * float(np.sqrt(drift[mask].sum() / input_energy[mask].sum())),
                           "qualified_output_relative_teacher_rms_pct": 100 * float(np.sqrt(old_out_error[mask].sum() / true_energy[mask].sum())),
                           "new_output_relative_teacher_rms_pct": 100 * float(np.sqrt(new_out_error[mask].sum() / true_energy[mask].sum()))}
    target = plan["native_candidate_static_admittance"]
    criteria = {"all_input_rms": summaries["all"]["input_relative_rms_pct"] <= target["all_weighted_input_relative_rms_pct_at_most"]}
    for key in ("cjk_kana_hangul", "cyrillic"):
        info = summaries[key]
        criteria[f"{key}_input_p90"] = info["input_relative_row_rms_p90_pct"] <= 20
        criteria[f"{key}_output_rms_delta"] = (
            info["new_output_relative_teacher_rms_pct"] - info["qualified_output_relative_teacher_rms_pct"] <= .5)
    save(OUT / "static_result.json",
         {"selection_sha256": sha256(OUT / "weight_only_selection.json"), "criteria": criteria,
          "admitted_for_native_candidate": all(criteria.values()), "scopes": summaries})
    print("Fixed-byte static result", criteria, summaries["all"], flush=True)
    return keep64


def matched_exposure(plan, keep64):
    records = {}
    for path in CONTEXTS:
        if sha256(path) != plan["planned_exposure_audit_protocols"][str(path)]:
            raise ValueError("An archived exposure diagnostic changed")
        with patch.object(scorer, "OUT", path.parent), patch.object(replay, "save", lambda *args: None):
            _, cases, mapping = replay.prepare_replay()
        index = np.asarray(mapping["tail_to_prototype"]) - mapping["physical_size"]
        groups = {}
        for group, documents in cases.items():
            counts = Counter()
            unique_low, unique_reduced = set(), set()
            for _, ids in documents:
                low = index[ids[1:]]
                low = low[low >= 0]
                reduced = low[keep64[low]]
                counts.update({"documents": 1, "targets": len(ids) - 1, "all_low_targets": len(low),
                               "reduced_axis_low_targets": len(reduced), "documents_with_reduced_axis_targets": bool(len(reduced))})
                unique_low.update(low.tolist())
                unique_reduced.update(reduced.tolist())
            groups[group] = {**counts, "distinct_low_target_rows": len(unique_low),
                             "distinct_reduced_axis_target_rows": len(unique_reduced)}
        records[str(path)] = groups
    save(OUT / "archived_exposure_diagnostic.json",
         {"selection_sha256": sha256(OUT / "weight_only_selection.json"),
          "purpose": "Read-only archives opened after saving the fixed weight-only row selection. No language model scores.",
          "by_archived_cohort": records})


if __name__ == "__main__":
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    current = registration()
    lock = OUT / "plan.json"
    if lock.exists() and read(lock) != current:
        raise ValueError("The fixed coefficient-sparsity scout changed")
    if not lock.exists():
        save(lock, current)
    matched_exposure(current, static_weights(current))
