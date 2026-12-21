"""Export and score one rank-128 physical Qwen with 192 additional FFN deletions."""

import argparse
import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import score_qwen15b_rank96_weight_parent as screen
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, FILES, model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput
from drydistill.qwen_vocab_subspace import SubspaceInput

ANCHOR = screen.ANCHOR
OLD_CAPACITY = screen.REPORT / "fresh_capacity_screen/protocol.json"
REPORT = ANCHOR.parent / "qwen15b_rank128_ffn_capacity"
OUT = REPORT / "fresh_capacity_screen"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_rank128_ffn_capacity")
ARM = "rank128_weight_parent_ffn192"
DEVICE = "cuda:7"
LAYERS = tuple(range(8, 20))
REMOVED = 16
HIDDEN = 1536
DELTA = len(LAYERS) * REMOVED * 3 * HIDDEN


def plan():
    old = read(ANCHOR / "construction.json")
    teacher = read(ANCHOR / "plan.json")["teacher"]
    lock = ANCHOR / "strict_prior_natural/decision.json"
    old_screen = read(OLD_CAPACITY.parent / "decision.json")
    if not read(lock)["strict_all_ten_pass"] or old_screen["passed_to_old_strict"]:
        raise ValueError("The established qualified and failed capacity controls changed")
    references = (Path(__file__), Path(screen.__file__), ANCHOR / "construction.json", ANCHOR / "plan.json",
                  lock, RECEIPT, OLD_CAPACITY, OLD_CAPACITY.parent / "decision.json",
                  Path("src/drydistill/width_search.py"), Path("src/drydistill/qwen_vocab_subspace.py"),
                  Path("src/drydistill/qwen_morphology_tail_residual.py"))
    with safe_open(Path(teacher["path"]) / "model.safetensors", framework="pt") as dense:
        teacher_count = sum(math.prod(dense.get_slice(name).get_shape()) for name in dense.keys())
    return {"anchor": old, "teacher": teacher, "teacher_parameters": teacher_count,
            "source_sha256": {str(p): sha256(p) for p in references},
            "new_training_tokens": 0, "hidden_size": HIDDEN, "fixed_rank": 128,
            "one_indexed_layers": [i + 1 for i in LAYERS], "removed_full_ffn_channels_per_layer": REMOVED,
            "additional_parameters_removed": DELTA, "parameters": old["parameters"] - DELTA,
            "minimum_target_savings_pct": 3.057233,
            "method": "Only the middle twelve layers are eligible, with sixteen channels removed from each. "
                      "Avoid early residual stages and the late blocks whose recovery improved earlier tests. "
                      "In each actual qualified BF16 layer, apply its original RMS gain to the gate and up weights. "
                      "Under isotropic unit-variance pre-gain inputs, estimate E[SiLU(gate)^2 * up^2] from the "
                      "joint Gaussian covariance using 32-node Gauss-Hermite quadrature in FP64. Rank by this "
                      "moment times squared norm of the matching down column; smaller scores first, stable physical "
                      "row ties. Use local per-layer ranks with no cross-layer comparison, text or scores.",
            "preservation": "Same BF16 persistent rank128 input/output factors, exact rows, all logical token IDs, "
                            "native decoded parent buffers, attention and every retained tensor coefficient. "
                            "Export actual gate/up row and down column slices; no masking in the deployed forward."}


def locked_plan():
    path = REPORT / "plan.json"
    frozen = read(path)
    for src, digest in frozen["source_sha256"].items():
        if sha256(src) != digest:
            raise ValueError(f"Frozen zero-data construction source changed: {src}")
    return frozen


def rank_channels(gate, up, down, gain):
    gate = gate.float().numpy().astype(np.float64)
    up = up.float().numpy().astype(np.float64)
    down = down.float().numpy().astype(np.float64)
    gain = gain.float().numpy().astype(np.float64)
    gate *= gain
    up *= gain
    gate_variance = np.einsum("ij,ij->i", gate, gate)
    up_variance = np.einsum("ij,ij->i", up, up)
    covariance = np.einsum("ij,ij->i", gate, up)
    shared_variance = np.square(covariance) / np.maximum(gate_variance, 1e-300)
    noise_variance = np.maximum(up_variance - shared_variance, 0.0)
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    standard = np.sqrt(2.0) * nodes
    gate_samples = np.sqrt(gate_variance[:, None]) * standard
    # Algebraically SiLU(z), with sigmoid evaluated without exponent overflow.
    silu_samples = gate_samples * np.exp(-np.logaddexp(0.0, -gate_samples))
    up_moment = noise_variance[:, None] + shared_variance[:, None] * np.square(standard)
    moment = (np.square(silu_samples) * up_moment) @ weights / np.sqrt(np.pi)
    energy = moment * np.einsum("ij,ij->j", down, down)
    if not np.isfinite(energy).all() or energy.min() < 0 or energy.sum() <= 0:
        raise ValueError("Invalid teacher-weight analytic channel energies")
    return energy


def construct():
    frozen = locked_plan()
    source = Path(frozen["anchor"]["path"])
    check_files(source, frozen["anchor"]["files"])
    path = WORK / ARM
    path.mkdir(parents=True, exist_ok=True)
    config = read(source / "config.json")
    before = config["intermediate_sizes"].copy()
    widths = before.copy()
    state = load_file(source / "model.safetensors")
    old_numel = sum(w.numel() for w in state.values())
    audit = {}
    for i in LAYERS:
        mlp = f"model.layers.{i}.mlp."
        names = [mlp + kind + "_proj.weight" for kind in ("gate", "up", "down")]
        g, u, d = (state[key] for key in names)
        n = state[f"model.layers.{i}.post_attention_layernorm.weight"]
        if (g.shape != u.shape or g.shape != (widths[i], HIDDEN) or d.shape != (HIDDEN, widths[i])
                or n.shape != (HIDDEN,) or any(w.dtype != torch.bfloat16 for w in (g, u, d, n))):
            raise ValueError(f"Layer {i + 1} does not contain the original BF16 FFN coordinate system")
        energy = rank_channels(g, u, d, n)
        removed = energy.argsort(kind="stable")[:REMOVED]
        keep = np.ones(widths[i], dtype=bool)
        keep[removed] = False
        kept = torch.from_numpy(np.flatnonzero(keep))
        for key, axis in zip(names, (0, 0, 1), strict=True):
            state[key] = state[key].index_select(axis, kept).contiguous()
        widths[i] -= REMOVED
        audit[str(i + 1)] = {"physical_anchor_row_ids_removed": sorted(removed.tolist()),
                             "source_width": before[i], "exported_width": widths[i],
                             "removed_to_all_analytic_energy_ratio": float(energy[removed].sum() / energy.sum()),
                             "removed_analytic_energy_min": float(energy[removed].min()),
                             "removed_analytic_energy_max": float(energy[removed].max())}
    new_numel = sum(w.numel() for w in state.values())
    factors = load_file(source / "vocabulary.safetensors")
    count = new_numel + sum(w.numel() for w in factors.values())
    if count != frozen["parameters"] or old_numel - new_numel != DELTA:
        raise ValueError("Parameter budget mismatch in real BF16 tensors")
    for asset in (*ASSETS, "vocabulary.safetensors"):
        shutil.copyfile(source / asset, path / asset)
    save(path / "config.json", {**config, "intermediate_sizes": widths})
    mapping = read(source / "mapping.json")
    if mapping["subspace_rank"] != 128:
        raise ValueError("Different vocabulary rank from the qualified anchor")
    save(path / "mapping.json", {**mapping, "parameters": count})
    temporary = path / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path / "model.safetensors")
    files = {name: sha256(path / name) for name in (*FILES, "vocabulary.safetensors")}
    if files["vocabulary.safetensors"] != frozen["anchor"]["files"]["vocabulary.safetensors"]:
        raise ValueError("The candidate vocabulary factors differ from the qualified anchor")
    reduction = 100 * (1 - count / frozen["teacher_parameters"])
    if reduction < frozen["minimum_target_savings_pct"]:
        raise ValueError("Physical target was not met")
    save(REPORT / "static_rank_transfer.json",
         {"vocabulary_rank_unchanged": 128, "physical_FFN_change": audit,
          "intermediate_sizes_before": before, "intermediate_sizes_after": widths,
          "additional_BF16_parameters_removed": DELTA, "relative_teacher_savings_pct": reduction})
    save(REPORT / "construction.json", {"path": str(path), "files": files, "parameters": count,
         "native_BF16_logical_logits": mapping["logical_size"],
         "native_output_cache_bytes": frozen["anchor"]["native_output_cache_bytes"],
         "cache_bytes_by_name": frozen["anchor"]["cache_bytes_by_name"],
         "original_staged_runtime_sha256": read(RECEIPT)["state_sha256"],
         "plan_sha256": sha256(REPORT / "plan.json")})
    print("Exported aligned physical FFN model", count, reduction, flush=True)


@torch.inference_mode()
def load_native(device):
    frozen = locked_plan()
    proof = read(REPORT / "construction.json")
    path = Path(proof["path"])
    check_files(path, proof["files"])
    if sha256(STATE) != proof["original_staged_runtime_sha256"] or sha256(REPORT / "plan.json") != proof["plan_sha256"]:
        raise ValueError("The frozen exact rank128 parent runtime changed")
    state = load_file(STATE, device=device)
    model = model_for(SimpleNamespace(device=device, work=path.parent), path.name)
    source, head = model.get_input_embeddings(), model.get_output_embeddings()
    c = torch.nn.Parameter(state["coefficients"], requires_grad=False)
    model.set_input_embeddings(SubspaceInput(source.weight, source.basis, c, source.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(head.weight, head.basis, c, head.logical_rows,
                                                    state["directions"], state["indices"], state["correction"]))
    src, dst = model.get_input_embeddings(), model.get_output_embeddings()
    if src.weight is not dst.weight or src.basis is not dst.basis or src.coefficients is not dst.coefficients:
        raise ValueError("Qualified tied vocabulary is not tied in the real model")
    widths = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    if (sum(p.numel() for p in model.parameters()) != frozen["parameters"]
            or model.config.vocab_size != proof["native_BF16_logical_logits"]
            or widths != read(REPORT / "static_rank_transfer.json")["intermediate_sizes_after"]
            or any(p.dtype != torch.bfloat16 for p in model.parameters())):
        raise ValueError("Native model does not match the frozen BF16 parameter and shape ledger")
    print("Verified native BF16 physical widths and tied rank128 vocabulary", flush=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "freeze", "run"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(parents=True, exist_ok=True)
    if action == "export":
        lock = REPORT / "plan.json"
        if lock.exists() and read(lock) != plan():
            raise ValueError("The sole physical candidate plan changed")
        if not lock.exists():
            save(lock, plan())
        if (REPORT / "construction.json").exists():
            raise ValueError("The single frozen physical candidate already exists")
        construct()
    else:
        locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE,
                            SALT="qwen15b-rank128-ffn192-capacity-v1",
                            HISTORY=[*screen.HISTORY, OLD_CAPACITY], load_native=load_native):
            screen.prepare() if action == "freeze" else screen.run()
