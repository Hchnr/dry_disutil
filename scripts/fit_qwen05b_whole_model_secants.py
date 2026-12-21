"""Fold two FFN directions per layer into an independently reloadable Qwen student."""

import argparse
import fcntl
import gc
import json
import math
import shutil
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import score_qwen05b_shared_swiglu as earlier
import torch
from compression_nll import load_checkpoint
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_ppl
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.single_probe import inputs

ANCHOR = Path("artifacts/width_search_corrected/qwen_4096_kl")
SOURCE = Path("data/models/qwen")
REPORT = Path("reports/query_compact/qwen05b_whole_model_secants")
OUT = Path("/tmp/dry_disutil_20261218/qwen05b_whole_model_secants")
CONFIG = Path("configs/single.json")
ASSESS = (
    ("data/pg19", "wiki_pg19_validation", 32),
    ("data/compression_cross_domain", "wiki_c4_validation", 32),
)
STEP, TOP, HEAD_RANK = 0.5, 32, 24
COEFFICIENT_LIMIT = 1.0
ANCHOR_PARAMETERS = 444_487_552


def freeze():
    config = json.loads(CONFIG.read_text())
    config["calibration"] = [8]
    config["segment_seed"] = 20261220
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    train, input_sha = inputs(config, tokenizer, "train", "cpu")
    if train.shape != (8, 512):
        raise ValueError("The locked experiment uses two groups of four 512-token windows")
    info = {
        "source_hashes": earlier.input_files(SOURCE),
        "anchor_hashes": earlier.input_files(ANCHOR),
        "analysis_sha256": sha256(Path(__file__)),
        "source_config_sha256": sha256(CONFIG),
        "calibration_sha256": sha256(Path("data/eval/wiki_train.jsonl")),
        "calibration_ids_sha256": input_sha,
        "seed": config["segment_seed"],
        "local_calibration_tokens": 2048,
        "global_calibration_tokens": 2048,
        "directions": "Top-24 output eigenspace and orthogonal remainder of on-student-input FFN "
                      "output residual ridge in each of the 24 layers.",
        "ridge": {"local": 0.10, "global": 0.05},
        "secant_step": STEP,
        "categorical_head": TOP,
        "coefficient_limit": COEFFICIENT_LIMIT,
        "global_fit": "One screened Gauss–Newton fit in the span of 48 secants. Use fixed teacher top "
                      "32 logits plus the logsumexp of the complementary tail. Compare with the old "
                      "student and a common coefficient along every local direction, matched for the "
                      "actual squared BF16 down-weight change after rounding.",
        "heldout": {task: {"sha256": sha256(Path(folder) / f"{task}.jsonl"), "max_docs": limit}
                    for folder, task, limit in ASSESS},
        "comparison": "Require both full-document PPL 95% upper bounds against anchor and matched local "
                      "below 1 for an independent formal replication. The full teacher quality "
                      "qualification requires upper below 1.05 in both groups.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != info:
            raise ValueError("A frozen input to the secant experiment changed")
    else:
        save(path, info)
    return config, tokenizer, train


def recover_directions(teacher, student, tokens):
    hidden, intermediate = {}, {}

    def module_input(i, target):
        def record(_module, args):
            target[i] = args[0].flatten(0, 1)
        return record

    with ExitStack() as hooks:
        for i, layer in enumerate(student.model.layers):
            hooks.callback(layer.mlp.register_forward_pre_hook(module_input(i, hidden)).remove)
            hooks.callback(layer.mlp.down_proj.register_forward_pre_hook(module_input(i, intermediate)).remove)
        student.model(input_ids=tokens, use_cache=False)
    directions, receipts = [], []
    for i, (source, current) in enumerate(zip(teacher.model.layers, student.model.layers, strict=True)):
        x, h = hidden[i], intermediate[i]
        base = current.mlp.down_proj.weight
        # Keep the student's actual upstream states. Only this layer's missing FFN function supplies a target.
        residual = source.mlp(x).float() - current.mlp.down_proj(h).float()
        h32 = h.float()
        gram = h32 @ h32.T
        ridge = 0.1 * gram.diagonal().mean().clamp_min(1e-12)
        gram.diagonal().add_(ridge)
        update = torch.cholesky_solve(residual, torch.linalg.cholesky(gram)).T @ h32
        axes = torch.linalg.eigh(update @ update.T)[1][:, -HEAD_RANK:]
        leading = axes @ (axes.T @ update)
        remainder = update - leading
        local_residual = residual - h32 @ update.T
        directions.append((base, base.clone(), leading, remainder))
        receipts.append({
            "layer": i + 1, "width": base.shape[1],
            "local_relative_squared_error_after_ridge": float(local_residual.square().sum() / residual.square().sum()),
            "leading_fraction": float(leading.square().sum() / update.square().sum()),
            "full_rhs_norm": float(residual.norm()),
        })
    return directions, receipts


def grouped_logits(logits, ids):
    rows = []
    for vals, take in zip(logits.flatten(0, 1).split(192), ids.split(192), strict=True):
        value = vals.float()
        primary = value.gather(1, take)
        remaining = value.scatter_(1, take, -torch.inf)
        rows.append(torch.cat((primary, remaining.logsumexp(1, keepdim=True)), dim=1))
    return torch.cat(rows)


def fit(teacher, student, tokens, directions):
    t = teacher(input_ids=tokens, use_cache=False).logits
    support = t.flatten(0, 1).topk(TOP, dim=-1).indices
    desired = grouped_logits(t, support).softmax(1)
    del t
    base_logits = grouped_logits(student(input_ids=tokens, use_cache=False).logits, support)
    p = base_logits.softmax(1)
    columns = []
    early = monotonic()
    for i, (weight, base, *parts) in enumerate(directions):
        for component in parts:
            try:
                weight.copy_((base.float() + STEP * component).to(base.dtype))
                changed = grouped_logits(student(input_ids=tokens, use_cache=False).logits, support)
                columns.append((changed - base_logits) / STEP)
            finally:
                weight.copy_(base)
        if (i + 1) % 4 == 0:
            print("Secant layers", i + 1, "seconds", round(monotonic() - early, 2), flush=True)
    j = torch.stack(columns)
    centered = j - (j * p).sum(2, keepdim=True)
    cov = (centered * p.sqrt()).flatten(1)
    hessian = cov @ cov.T / len(p)
    rhs = j.flatten(1) @ (desired - p).flatten() / len(p)
    scale = hessian.diagonal().mean().clamp_min(1e-12)
    curv = hessian + torch.eye(len(hessian), device=p.device) * (0.05 * scale)
    # Solve the bounded quadratic by projected gradient in just 48 dimensions.
    def box_solve():
        coeffs = torch.zeros_like(rhs)
        step = 1 / torch.linalg.eigvalsh(curv)[-1].clamp_min(1e-12)
        for _ in range(160):
            coeffs = (coeffs + step * (rhs - curv @ coeffs)).clamp(-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT)
        return coeffs
    fitted = box_solve()
    return fitted, support, desired, base_logits, {"lambda": float(0.05 * scale),
        "effective_hessian_rank": int((torch.linalg.eigvalsh(hessian) > 0.01 * scale).sum()),
        "predicted_grouped_kl_delta": float(0.5 * (fitted @ hessian @ fitted) - rhs @ fitted),
        "seconds": monotonic() - early}


def write_edit(directions, coefficients):
    sq = 0.0
    for i, (weight, base, first, rest) in enumerate(directions):
        result = (base.float() + coefficients[2 * i] * first + coefficients[2 * i + 1] * rest).to(base.dtype)
        sq += float((result.float() - base.float()).square().sum())
        weight.copy_(result)
    return sq


def export(student, role, dose, coeffs):
    path = OUT / role
    path.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                     "vocab.json", "merges.txt"):
        shutil.copyfile(ANCHOR / filename, path / filename)
    tensors = {name: x.cpu().contiguous() for name, x in student.state_dict().items()
               if name != "lm_head.weight"}
    if sum(x.numel() for x in tensors.values()) != ANCHOR_PARAMETERS:
        raise ValueError("Weight folding changed the architecture budget")
    temp = path / "model.safetensors.part"
    target = path / "model.safetensors"
    save_file(tensors, temp, metadata={"format": "pt"})
    temp.replace(target)
    recorded = {"parameters": ANCHOR_PARAMETERS, "weight_sha256": sha256(target),
                "role": role, "dose_bf16": dose, "coefficients": coeffs.tolist()}
    save(path / "mapping.json", recorded)
    return recorded


def grouped_kl(logits, target):
    return float((target * (target.clamp_min(1e-30).log() - logits.log_softmax(1))).sum(1).mean())


def matched_scale(directions, fitted_dose, device):
    lo, hi = 0.0, 1.0
    target = fitted_dose
    all_directions = torch.ones(len(directions) * 2, device=device)
    if write_edit(directions, all_directions) < target:
        hi = 2.0
    for _ in range(16):
        mid = (lo + hi) / 2
        if write_edit(directions, all_directions * mid) < target:
            lo = mid
        else:
            hi = mid
    coefficients = all_directions * ((lo + hi) / 2)
    return coefficients, write_edit(directions, coefficients)


def paired(rows, ref, seed=20261220):
    assert [(r["id"], r["tokens"]) for r in rows] == [(r["id"], r["tokens"]) for r in ref]
    n = sum(r["tokens"] for r in rows)
    return {"ppl": math.exp(sum(r["nll"] for r in rows) / n),
            "relative": math.exp(sum(a["nll"] - b["nll"] for a, b in zip(rows, ref, strict=True)) / n),
            "ci95": interval(paired_ppl(rows, ref, 10_000, np.random.default_rng(seed))),
            "documents": len(rows), "tokens": n}


@torch.inference_mode()
def run(device):
    _, tokenizer, tokens = freeze()
    local, held_for_fit = (chunk.to(device) for chunk in tokens.split(4))
    teacher, student = load_checkpoint(SOURCE, device), load_checkpoint(ANCHOR, device)
    directions, layer_info = recover_directions(teacher, student, local)
    fitted, ids, desired, base, solver = fit(teacher, student, held_for_fit, directions)
    controls = {"anchor_grouped_kl": grouped_kl(base, desired)}
    global_dose = write_edit(directions, fitted)
    controls["global_grouped_kl"] = grouped_kl(
        grouped_logits(student(input_ids=held_for_fit, use_cache=False).logits, ids), desired)
    written = {"whole_model": export(student, "whole_model", global_dose, fitted)}
    matched, local_dose = matched_scale(directions, global_dose, device)
    controls["matched_local_grouped_kl"] = grouped_kl(
        grouped_logits(student(input_ids=held_for_fit, use_cache=False).logits, ids), desired)
    dose_gap = abs(global_dose - local_dose) / max(global_dose, 1e-20)
    if dose_gap > 0.003:
        raise ValueError(f"The same-dose control missed by {dose_gap:.4%}")
    written["matched_local"] = export(student, "matched_local", local_dose, matched)
    save(REPORT / "construction.json", {
        "physical_edits": written, "local_ridge": layer_info, "solver": solver, "calibration_kl": controls,
        "actual_relative_dose_gap": dose_gap, "teacher_native_forward_batches": 1, "student_forward_batches": 52,
        "student_analytic_block_teacher_mlp_calls": len(directions), "backward_steps": 0,
    })
    print("Frozen checkpoint edits", {k: (r["dose_bf16"], r["weight_sha256"]) for k, r in written.items()},
          "calibration KL", controls, flush=True)
    del teacher, student, directions
    gc.collect()
    torch.cuda.empty_cache()
    prepared = {
        task: task_inputs(Path(folder), task, tokenizer, {"context_length": 2048}, {"tokens_per_batch": 8192}, limit)
        for folder, task, limit in ASSESS
    }
    scores = {task: {} for task in prepared}
    paths = {"teacher": SOURCE, "anchor": ANCHOR, **{role: OUT / role for role in written}}
    for role, path in paths.items():
        net = load_checkpoint(path, device)
        count = sum(p.numel() for p in net.parameters())
        if role != "teacher" and count != ANCHOR_PARAMETERS:
            raise ValueError(f"Independent reloading changed parameter count for {role}")
        for task, batches in prepared.items():
            scored = score_task(net, batches, 2048, True)
            scores[task][role] = scored
            save(REPORT / f"{task}_{role}.json", scored)
            print("Scored", role, task, count, flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    comparison = {task: {control: paired(rows["whole_model"], rows[control])
                         for control in ("teacher", "anchor", "matched_local")} |
                  {"anchor_vs_teacher": paired(rows["anchor"], rows["teacher"]),
                   "local_vs_teacher": paired(rows["matched_local"], rows["teacher"])}
                  for task, rows in scores.items()}
    evaluation = {"paired": comparison,
                  "method_gate": all(max(row["anchor"]["ci95"][1], row["matched_local"]["ci95"][1]) < 1
                                     for row in comparison.values()),
                  "quality_gate": all(row["teacher"]["ci95"][1] <= 1.05 for row in comparison.values()),
                  "protocol_sha256": sha256(REPORT / "protocol.json")}
    save(REPORT / "result.json", evaluation)
    print(json.dumps(evaluation, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    with (OUT.parent / f"cuda{args.device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)
