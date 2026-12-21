"""Reduce the qualified 32B input residual basis using its training-archive exposure and static metric."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

import olmo32b_exact_packed_qk_gain as packed
import olmo32b_rank128_c4_low_data as archived
from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint

base, shared, first, anchors, prior = packed.base, packed.shared, packed.first, packed.anchors, packed.prior
PARENT = packed.OUT / packed.ROLE
PARENT_REPORT = packed.REPORT / packed.ROLE
REPORT = packed.REPORT.with_name("input_frequency_rank359")
OUT = packed.OUT.with_name(REPORT.name)
ROLE = "rank128_packed_input359"
MANIFEST = packed.MANIFEST
OLD_RANK, RANK, EDGE, TAIL, WIDTH, ANCHORS = 375, 359, 79030, 21248, 5120, 3
SAVE = (OLD_RANK - RANK) * (TAIL + WIDTH)
TARGET = packed.TARGET - SAVE
BASIS = "model.embed_tokens.basis"
COEF = "model.embed_tokens.coefficients"


def freeze(devices):
    outcome = packed.REPORT / "outcome.json"
    qual = base.read(outcome)
    manifest = base.read(PARENT / MANIFEST)
    if (qual != {"selected": packed.ROLE, "independent_pass": True, "original_utility": "pass", "finished": True} or
            manifest["physical_parameters"] != packed.TARGET):
        raise ValueError("Expected the current fully qualified packed rank128 parent")
    original = base.read(archived.REPORT / "protocol.json")
    frequency_sources = archived.REPORT / "natural_fit_windows.json"
    windows = base.read(frequency_sources)
    fit = [row["ids"] for bucket in original["output_fit"].values() for row in bucket]
    c4 = [row["ids"] for row in windows]
    if sum(map(len, fit)) != 8192 or sum(map(len, c4)) != 4096:
        raise ValueError("Expected only the already fitted archived model inputs")
    scoring = shared.REPORT / "protocol.json"
    files = (Path(__file__), Path(packed.__file__), Path(first.work.__file__), outcome,
             packed.REPORT / "physical_audit.json", archived.REPORT / "protocol.json", frequency_sources,
             archived.REPORT / "prefix_subset_audit.json", PARENT / MANIFEST, PARENT / "overlay.json",
             PARENT / first.INDEX, PARENT / "embedding_indices.safetensors", PARENT / "tokenizer.json",
             packed.PARENT / MANIFEST, packed.PARENT / "overlay.json", scoring,
             first.accepted.GLOBAL / "protocol.json")
    plan = {
        "sources_sha256": {str(path): shared.sha256(path) for path in files}, "devices": list(map(str, devices)),
        "parent": str(PARENT), "input_exact_rows": EDGE, "input_tail_rows": TAIL,
        "old_input_rank": OLD_RANK, "input_rank": RANK, "output_rank": 128, "unchanged_input_ref_columns": ANCHORS,
        "saved_parameters": SAVE, "physical_parameters": TARGET,
        "new_model_calibration_forward_tokens": 0, "new_text_scans": 0,
        "archived_inputs_counted_only_on_cpu": {"original_fit": 8192, "c4_train_more": 4096},
        "frequency": "Use only token IDs appearing in the sealed original train FIT and the already used "
                     "4,096 C4 training prefix input positions. Exclude the corresponding gold targets. "
                     "Assign row i mass (1+32 n_i) with n_i equal to its observed input frequency. "
                     "No new forwards, development labels, or test inputs choose the basis.",
        "projection": "Use the original regularized first-layer weight metric on the equivalent uncompressed-gain "
                      "view of this exact parent. Fit a rank359 right compression of the existing rank375 residual, "
                      "minimizing archived-frequency weighted squared error in this metric. Choose the smallest "
                      "frozen rank change of 16 directions. Balance rows before BF16 storage, then solve "
                      "new coefficients against the rounded basis. Leave the four ancestor weights, exact embeddings, "
                      "tokenizer, output head, and all body arrays intact.",
        "qualification": "Strict native reload and original three development panels plus cached/un-cached "
                         "generation. On original admission, score all three independent language sets and then "
                         "original utility: 60 Wiki items and 5,934 multiple-choice items.",
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The physical input-rank protocol changed")
    else:
        shared.save(lock, plan)
    return plan, fit + c4


def token_weight(windows, layout, device):
    ids = torch.tensor([tok for row in windows for tok in row], dtype=torch.long)
    counts = torch.bincount(ids, minlength=len(layout))
    tail_ids = layout.long().argsort()[EDGE:]
    n = counts.index_select(0, tail_ids).to(device)
    return n, 1 + 32 * n.float()


def read_embeds(folder, device):
    index = base.read(folder / first.INDEX)["weight_map"]
    result = {}
    for key in (BASIS, COEF):
        with safe_open(folder / index[key], framework="pt", device="cpu") as handle:
            result[key] = handle.get_tensor(key).to(device)
    layout = load_file(folder / "embedding_indices.safetensors", device="cpu")["layout"]
    return result[BASIS], result[COEF], layout


def basis_projection(basis, C, metric, w):
    L = torch.linalg.cholesky(metric)
    qb, rb = torch.linalg.qr((basis.float() @ L).T, mode="reduced")
    factors = C @ rb.T
    mult = w.sqrt()[:, None] * factors
    evals, vectors = torch.linalg.eigh(mult.T @ mult)
    if evals[0] <= 0:
        raise ValueError("Expected the pre-existing 375-D residual to be full rank")
    basis0 = vectors[:, -RANK:].T @ qb.T
    scales = ((w[:, None] * (factors @ vectors[:, -RANK:]).square()).sum(0) / w.sum()).sqrt().clamp_min(1e-8).sqrt()
    triangular = torch.linalg.solve_triangular(L.T, basis0.T, upper=True).T
    scaled = (triangular * scales[:, None]).bfloat16().contiguous()
    m_old = rb.T @ (qb.T @ (scaled.float() @ L).T)
    new_white = scaled.float() @ L
    coefficients = torch.cholesky_solve((C @ m_old).T, torch.linalg.cholesky(new_white @ new_white.T)).T
    return scaled, coefficients.to(torch.bfloat16).contiguous(), evals


def static_diagnostics(basis, C, basis_new, C_new, metric, observations, weights, eigen):
    L = torch.linalg.cholesky(metric)
    x, y = basis.float() @ L, basis_new.float() @ L
    parent_energy, errors = [], []
    for left, right in zip(C.split(256), C_new.split(256), strict=True):
        before = left @ x
        error = before - right.float() @ y
        parent_energy.append(before.square().sum(1))
        errors.append(error.square().sum(1))
    old, err = torch.cat(parent_energy), torch.cat(errors)
    active = observations > 0
    return {
        "recorded_tail_input_occurrences": int(observations.sum()),
        "distinct_observed_tail_ids": int(active.sum()),
        "max_observed_uses_per_tail_id": int(observations.max()),
        "metric_relative_residual_perturbation": float(err.sum() / old.sum()),
        "weighted_metric_relative_residual_perturbation": float((weights * err).sum() / (weights * old).sum()),
        "observed_row_only_relative_residual_perturbation": float(err[active].sum() / old[active].sum()),
        "archived_occurrences_weighted_relative_residual_perturbation": float(
            (observations * err).sum() / (observations * old).sum()),
        "analytic_removed_weighted_energy_fraction_before_bf16_round": float(eigen[:-RANK].sum() / eigen.sum()),
    }


def build(windows, device):
    basis, coeffs, layout = read_embeds(PARENT, device)
    if basis.shape != (OLD_RANK, WIDTH) or coeffs.shape != (TAIL, OLD_RANK + ANCHORS):
        raise ValueError("Unexpected qualified embedding layout")
    overlay = base.read(packed.PARENT / "overlay.json")
    cfg = base.read(packed.PARENT / "config.json")
    with first.work.loader.TensorShards(packed.PARENT, first.work.loader.source_index(packed.PARENT)) as shards:
        metric, _, _, _ = first.work.first_metric(shards, cfg, overlay["projections"], device)
    counts, weights = token_weight(windows, layout, device)
    parent_c = coeffs[:, :-ANCHORS].float()
    B, C, eigen = basis_projection(basis, parent_c, metric, weights)
    result = static_diagnostics(basis, parent_c, B, C, metric, counts, weights, eigen)
    coefficients = torch.cat((C, coeffs[:, -ANCHORS:]), 1)
    if not B.isfinite().all() or not coefficients.isfinite().all():
        raise ValueError("The exported BF16 input factors must remain finite")
    changed = {BASIS: B.cpu().contiguous(), COEF: coefficients.cpu().contiguous()}
    path = OUT / ROLE
    if not path.exists():
        exporter = prior.previous.exporter
        with patch.multiple(exporter, PARENT=PARENT, OUT=OUT, ROLE=ROLE):
            exporter.export({"parameters": TARGET}, changed, overlay["ffn_widths"])
    idx = base.read(path / first.INDEX)["weight_map"]
    for key, expected in changed.items():
        with safe_open(path / idx[key], framework="pt", device="cpu") as f:
            if not exact(f.get_tensor(key), expected):
                raise ValueError("Stored physical input factor differs from the frozen computation")
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "manifest_sha256": shared.sha256(path / MANIFEST),
        "changed_tensors": sorted(changed), "rewritten_shards": sorted({idx[key] for key in changed}),
        "input_factor_shapes": {k: list(v.shape) for k, v in changed.items()}, "diagnostics": result,
    })
    print("Sealed rank359 input factors", result, flush=True)


def audit():
    receipt = base.read(REPORT / "construction.json")
    path = OUT / ROLE
    with ExitStack() as scope, patch.object(prior.previous, "PARENT", PARENT):
        old = verified_checkpoint(PARENT, scope)
        new = verified_checkpoint(path, scope)
        a, b = old.parameter_count(), new.parameter_count()
        if b != TARGET or a - b != SAVE or not exact(old.tensor(COEF)[:, -ANCHORS:], new.tensor(COEF)[:, -ANCHORS:]):
            raise ValueError("The exact input anchor coefficients or physical budget changed")
        same, others = remaining_tensors(path, old, new, receipt)
        for file in (first.LAYOUT, "tokenizer.json", "embedding_indices.safetensors", old.index["lm_head.weight"]):
            if not (path / file).samefile(PARENT / file):
                raise ValueError("The output head or token map changed")
    shared.save(REPORT / "physical_audit.json", {
        "construction_sha256": shared.sha256(REPORT / "construction.json"), "parameters": b,
        "physical_params_saved": a - b, "same_files": same, "same_tensors_in_rewritten_shards": others,
        "all_anchor_gains_and_indices_preserved": True, "all_output_and_body_tensor_bytes_preserved": True,
    })


def language_pairs(scoring, holds):
    files = {f"development/{task}": Path("development") / f"{task}.jsonl" for task in shared.TASKS}
    files["development/fresh_c4"] = Path("fresh_c4.jsonl")
    files.update({f"holdout/{task}": Path("holdout") / f"{task}.jsonl" for task in holds if task in scoring["holdout_settings"]})
    shared.save(REPORT / "paired_to_qualified_parent.json", {
        k: shared.compare(PARENT_REPORT / rel, REPORT / ROLE / rel) for k, rel in files.items()
    })


@torch.inference_mode()
def run(windows, devices):
    if (REPORT / "outcome.json").exists() and base.read(REPORT / "outcome.json")["finished"]:
        return
    if not (REPORT / "construction.json").exists():
        build(windows, devices[0])
    record = base.read(REPORT / "construction.json")
    path, report = OUT / ROLE, REPORT / ROLE
    if (record["protocol_sha256"] != shared.sha256(REPORT / "protocol.json") or
            record["manifest_sha256"] != shared.sha256(path / MANIFEST)):
        raise ValueError("Candidate source lock changed during recovery")
    if not (REPORT / "physical_audit.json").exists():
        audit()
    model = packed.load_packed(path, devices)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    scoring = base.read(shared.REPORT / "protocol.json")
    with shared.olmo_layer_rope(model):
        if not (report / "admission.json").exists():
            with patch.object(prior.evaluator, "REPORT", REPORT):
                prior.evaluator.native_development(model, ROLE, tokenizer, scoring)
        admitted = base.read(report / "admission.json")["admitted"]
        held = {}
        if admitted:
            if not (report / "holdout.json").exists():
                with patch.object(shared, "REPORT", REPORT):
                    shared.save(report / "holdout.json", shared.evaluate(model, tokenizer, scoring, ROLE, "holdout"))
            held = base.read(report / "holdout.json")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    language_pairs(scoring, held)
    independent = len(held) == 3 and all(x["passes_2pct"] for x in held.values())
    utility = None
    if independent:
        with patch.object(anchors, "load", packed.load_packed), patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([ROLE], devices)
        utility = base.read(report / "original_utility/quality_gate_decisions.json")[ROLE]["qualification"]
    shared.save(REPORT / "outcome.json", {"selected": ROLE if admitted else None, "independent_pass": independent,
                                        "original_utility": utility, "finished": True})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    stage = cli.parse_args().stage
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    plan, windows = freeze(devices)
    print("Frozen input-only rank candidate", shared.sha256(REPORT / "protocol.json"), TARGET, flush=True)
    if stage == "run":
        with ExitStack() as stack:
            for path in [REPORT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)]:
                lock = stack.enter_context(path.open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(windows, devices)
