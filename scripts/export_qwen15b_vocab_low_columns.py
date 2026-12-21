"""Remove exact-table columns with a shared BF16 predictor and protected exact rows."""

import argparse
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

import export_qwen15b_vocab_exact_demote as failed
import score_qwen15b_ffn_input_complement as anchor
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import attach_input_complement
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput
from drydistill.qwen_vocab_subspace import SubspaceInput
from drydistill.qwen_weight_parent_tail_residual import decode_weight_parent

REPORT = failed.REPORT.with_name("qwen15b_vocab_low_columns")
WORK = failed.WORK.with_name("qwen15b_vocab_low_columns")
ARM = "rank128_exact_low_columns14"
DEVICE = "cuda:1"
WIDTH, DROPPED, DICT, CUT = 1536, 14, 256, failed.SAVED
RIDGE = .0001


def freeze():
    plan = read(anchor.REPORT / "plan.json")
    source = read(anchor.REPORT / "construction.json")
    prior = read(failed.REPORT / "construction.json")
    end = read(failed.REPORT / "fresh_capacity_screen/decision.json")
    if (prior["parameters"] != source["parameters"] - CUT or end["passed_to_old_strict"]
            or read(anchor.REPORT / "qualification_receipt.json")["qualification"] != "pass"):
        raise ValueError("Expected the same compressed size as the prior demotion failure")
    refs = (Path(__file__), Path("src/drydistill/qwen_input_complement.py"), Path(failed.__file__),
            anchor.REPORT / "plan.json", anchor.REPORT / "construction.json", anchor.REPORT / "qualification_receipt.json",
            failed.REPORT / "construction.json", failed.REPORT / "fresh_capacity_screen/decision.json", RECEIPT)
    return {"source_sha256": {str(p): sha256(p) for p in refs}, "teacher": plan["teacher"],
            "teacher_parameters": plan["teacher_parameters"], "anchor": plan["anchor"], "qualified_base": source,
            "same_budget_negative_control": prior, "parameters": source["parameters"] - CUT,
            "additional_parameters_removed": plan["additional_parameters_removed"] + CUT,
            "new_calibration_tokens": 0, "net_additional_BF16_parameters_removed": CUT, "dropped_exact_dimensions": DROPPED,
            "ridge_fraction": RIDGE,
            "rule": "Among original input/output coordinates, remove the fourteen smallest regularized conditional "
                    "exact-row variances multiplied by a sensitivity metric. Use half identity, quarter "
                    "first-layer Q/K/V projection energy under the original RMS gain, quarter last RMS gain energy. "
                    "Round a joint ridge predictor from the remaining exact-table coordinates to BF16. "
                    "Save original values in the omitted columns for all used legacy exact parents and every "
                    "logical ID below 8192, then for remaining rows with the largest predicted RMS relative error, "
                    "and final highest-error cells as needed to exactly match 1,048,576 additional removed BF16 values. "
                    "The old 256 dictionary directions are explicitly stored and counted. Keep all old near rows, "
                    "parent identities and output corrections fixed. Main-trunk and tokenizer tensors all fixed.",
            "runtime_boundary": "Publish actual narrow exact tensor, predictor and protected values. Rebuild a transient "
                                "full exact BF16 table for quality scoring in the original native GEMM arithmetic. "
                                "Runtime memory and speed are not the physical checkpoint measure."}


def quantiles(values):
    return {str(x): float(values.float().quantile(x / 100)) for x in (0, 25, 50, 75, 90, 99, 100)}


def covariance(exact):
    scatter = torch.zeros((WIDTH, WIDTH), device=DEVICE, dtype=torch.float64)
    for values in exact.split(4096):
        x = values.to(DEVICE).float()
        scatter += (x.T @ x).double()
    return (scatter + scatter.T) * (.5 / len(exact))


def first_metric(state):
    gain = state["model.layers.0.input_layernorm.weight"].to(DEVICE).double()
    local = torch.zeros_like(gain)
    for kind in ("q_proj", "k_proj", "v_proj"):
        w = state[f"model.layers.0.self_attn.{kind}.weight"].to(DEVICE).double() * gain
        energy = w.square().sum(0)
        local += energy / (3 * energy.mean())
    out = state["model.norm.weight"].to(DEVICE).double().square()
    return .5 + .25 * local + .25 * out / out.mean()


@torch.inference_mode()
def survey(plan):
    source = Path(plan["qualified_base"]["path"])
    check_files(source, plan["qualified_base"]["files"])
    if sha256(STATE) != read(RECEIPT)["state_sha256"]:
        raise ValueError("Frozen decoded state changed")
    state = load_file(source / "model.safetensors")
    exact = state[EMBED]
    mapping = read(source / "mapping.json")
    old = load_file(STATE)
    diag = old["indices"][:, -1]
    parent = (diag[diag >= DICT] - DICT).long().unique()
    n = len(exact)
    direct_keep = torch.zeros(n, dtype=torch.bool)
    direct_keep[parent] = True
    active = torch.tensor(mapping["tail_to_prototype"][:8192])
    direct_keep[active[active < n]] = True
    cov = covariance(exact)
    reg = RIDGE * cov.diag().mean()
    safe = cov + torch.eye(WIDTH, device=DEVICE, dtype=torch.float64) * reg
    precision = torch.cholesky_inverse(torch.linalg.cholesky(safe))
    sensitivity = first_metric(state)
    risk = sensitivity / precision.diagonal()
    columns = risk.argsort(stable=True)[:DROPPED].sort().values
    remain = torch.ones(WIDTH, device=DEVICE, dtype=torch.bool)
    remain[columns] = False
    kept = remain.nonzero().flatten()
    solve = torch.linalg.solve(safe[kept][:, kept], cov[kept][:, columns])
    fit = solve.bfloat16().contiguous()
    limit = n * len(columns) - fit.numel() - DICT * WIDTH - CUT
    needed_rows, partial = divmod(limit, len(columns))
    if int(direct_keep.sum()) > needed_rows or partial <= 0 or needed_rows >= n:
        raise ValueError("The fixed protect-all-parents budget is incompatible with fourteen omitted coordinates")
    prediction = []
    norms = []
    for values in exact.split(4096):
        values = values.to(DEVICE)
        w = values[:, kept].float()
        x = (w @ fit.float()).bfloat16()
        prediction.append(x.cpu())
        norms.append(values.float().square().sum(1).cpu())
    proposed = torch.cat(prediction)
    diff = (proposed.float() - exact[:, columns.cpu()].float()).square()
    normalized = diff.sum(1) / torch.cat(norms).clamp_min(1e-20)
    room = needed_rows - int(direct_keep.sum())
    chosen = normalized.masked_fill(direct_keep, -torch.inf).argsort(descending=True, stable=True)
    direct_keep[chosen[:room]] = True
    partial_row = chosen[room]
    fixed_cells = diff[partial_row].argsort(descending=True, stable=True)[:partial].sort().values
    residual = diff.clone()
    residual[direct_keep] = 0
    residual[partial_row, fixed_cells] = 0
    full_norm = torch.cat(norms)
    refined = (residual.sum(1) / full_norm.clamp_min(1e-20)).sqrt()
    base = (diff.sum(1) / full_norm.clamp_min(1e-20)).sqrt()
    proof = {"physical_exact_rows": n, "globally_dropped_coordinate_ids": columns.tolist(),
             "kept_exact_coordinate_count": len(kept), "fixed_true_exact_parent_count": len(parent),
             "restored_full_exact_rows": needed_rows, "actual_omitted_columns_restored_entries": limit,
             "one_additional_row_partially_restored_columns": partial, "partially_restored_physical_exact_row": int(partial_row),
             "covariance_regularization": float(reg), "covariance_regularized_condition_number": float(torch.linalg.cond(safe)),
             "minimum_conditional_risk": float(risk.min()), "median_conditional_risk": float(risk.median()),
             "dropped_coordinate_conditional_risk": risk[columns].tolist(),
             "dropped_coordinate_weight_RMS": cov.diag()[columns].sqrt().tolist(),
             "raw_14_column_zero_fill_relative_RMS": float((exact[:, columns.cpu()].float().square().sum() / full_norm.sum()).sqrt()),
             "without_protection_reconstructed_relative_RMS": float((diff.sum() / full_norm.sum()).sqrt()),
             "protected_and_reconstructed_relative_RMS": float((residual.sum() / full_norm.sum()).sqrt()),
             "all_row_relative_RMS": quantiles(refined), "changed_rows_input_relative_RMS": quantiles(refined[refined > 0]),
             "unprotected_hypothetical_row_relative_RMS": quantiles(base),
             "largest_relative_row_error": float(refined.max()), "weight_only_no_holdout_access": True,
             "plan_sha256": sha256(REPORT / "plan.json")}
    save(REPORT / "static_distribution.json", proof)
    print("Fixed physically omitted coordinate survey", proof, flush=True)
    kept_cpu, columns_cpu = kept.cpu(), columns.cpu()
    protection = direct_keep.nonzero().flatten()
    return state, mapping, proof, kept_cpu, columns_cpu, fit.cpu(), protection, partial_row.reshape(1), fixed_cells


@torch.inference_mode()
def construct(plan):
    raw, mapping, proof, kept, cols, fit, protection, part_row, part_cols = survey(plan)
    original = Path(plan["qualified_base"]["path"])
    exact = raw[EMBED]
    protected = exact.index_select(0, protection).index_select(1, cols)
    partial = exact[part_row[:, None], cols[part_cols][None]].flatten()
    raw[EMBED] = exact.index_select(1, kept).contiguous()
    old = load_file(STATE)
    orig = load_file(original / "vocabulary.safetensors")
    near_extra = {"predictor": fit, "protected_values": protected, "partial_values": partial,
                  "kept_columns": kept.to(torch.int16), "removed_columns": cols.to(torch.int16),
                  "protected_rows": protection.to(torch.int32), "partial_row": part_row.to(torch.int32),
                  "partial_columns": part_cols.to(torch.int16)}
    vocab = {**orig, **near_extra, "directions": old["directions"]}
    n = sum(x.numel() for x in raw.values()) + sum(t.numel() for t in vocab.values() if t.dtype == torch.bfloat16)
    if n != plan["parameters"]:
        raise ValueError("Actual narrow exact table did not match the failed arm's net physical count")
    build = WORK / ARM
    build.mkdir(parents=True, exist_ok=True)
    for asset in (*ASSETS, "config.json"):
        shutil.copyfile(original / asset, build / asset)
    save(build / "mapping.json", {**mapping, "parameters": n, "reconstructed_exact_columns": len(cols),
                                  "exact_dictionary_counted": DICT * WIDTH})
    pending = build / "model.partial"
    save_file(raw, pending, metadata={"format": "pt"})
    pending.replace(build / "model.safetensors")
    save_file(vocab, build / "vocabulary.safetensors", metadata={"format": "pt"})
    n0 = sum((original / name).stat().st_size for name in ("model.safetensors","vocabulary.safetensors"))
    n1 = sum((build / name).stat().st_size for name in ("model.safetensors","vocabulary.safetensors"))
    save(REPORT / "construction.json", {"path": str(build), "parameters": n,
         "files": {k: sha256(build / k) for k in (*FILES,"vocabulary.safetensors")},
         "static_distribution_sha256": sha256(REPORT / "static_distribution.json"),
         "plan_sha256": sha256(REPORT / "plan.json"), "old_state_sha256": sha256(STATE),
         "native_narrow_exact_shape": list(raw[EMBED].shape), "net_saved_tensor_file_bytes": n0-n1,
         "counted_legacy_direction_shapes": list(old["directions"].shape),
         "same_old_tail_basis_and_packed_row_bytes": True,
         "stored_exact_coordinate_predictions_excluding_slots": int(fit.numel()),
         "temporary_runtime_full_BF16_exact_table": True, "old_output_parent_count_preserved": proof["fixed_true_exact_parent_count"]})
    print("Physically narrowed exact-table shape", list(raw[EMBED].shape), n, n0-n1, flush=True)


@torch.inference_mode()
def native(device):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    proof = read(REPORT / "construction.json")
    root = Path(proof["path"])
    check_files(root, proof["files"])
    if proof["old_state_sha256"] != sha256(STATE):
        raise ValueError("The old unchanged tail state no longer matches the frozen codec")
    emb = load_file(root / "vocabulary.safetensors")
    mapping = read(root / "mapping.json")
    state = load_file(root / "model.safetensors")
    narrow = state[EMBED]
    keep, drop = emb["kept_columns"].long(), emb["removed_columns"].long()
    predicted = []
    for rows in narrow.split(4096):
        predicted.append((rows.to(device).float() @ emb["predictor"].to(device).float()).bfloat16().cpu())
    restored = torch.cat(predicted)
    restored[emb["protected_rows"].long()] = emb["protected_values"]
    restored[emb["partial_row"].long()[:,None], emb["partial_columns"].long()[None]] = emb["partial_values"]
    full = narrow.new_empty((len(narrow), WIDTH))
    full[:, keep] = narrow
    full[:, drop] = restored
    state[EMBED] = full
    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for layer, width in zip(model.model.layers, cfg.intermediate_sizes, strict=True):
            if width == cfg.intermediate_size:
                continue
            layer.mlp.gate_proj = nn.Linear(WIDTH,width,bias=False,device="meta")
            layer.mlp.up_proj = nn.Linear(WIDTH,width,bias=False,device="meta")
            layer.mlp.down_proj = nn.Linear(width,WIDTH,bias=False,device="meta")
            layer.mlp.intermediate_size = width
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if set(missing) != {"lm_head.weight"} or unexpected:
        raise ValueError("The native exact-column overlay did not build the same non-vocabulary state")
    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(root, local_files_only=True)
    model.to(device).eval()
    near = load_file(STATE,device=device)
    weight = model.get_input_embeddings().weight.detach()
    basis = nn.Parameter(emb["basis"].to(device),requires_grad=False)
    coeff = nn.Parameter(near["coefficients"],requires_grad=False)
    logical = torch.tensor(mapping["tail_to_prototype"],device=device)
    first = SubspaceInput(weight,basis,coeff,logical)
    head = MorphologyTailOutput(weight,basis,coeff,logical,emb["directions"].to(device),near["indices"],near["correction"])
    for module in (first,head):
        delattr(module,"weight")
        module.register_buffer("weight",weight,persistent=False)
    del head.directions
    head.register_parameter("directions",nn.Parameter(emb["directions"].to(device),requires_grad=False))
    for k, value in (("exact_kept_parameter",narrow),("predictor_parameter",emb["predictor"]),
                     ("fully_protected_parameter",emb["protected_values"]),("partial_protected_parameter",emb["partial_values"])):
        head.register_parameter(k,nn.Parameter(value,requires_grad=False))
    model.set_input_embeddings(first)
    model.set_output_embeddings(head)
    model.config.vocab_size = model.model.vocab_size = model.vocab_size = mapping["logical_size"]
    attach_input_complement(model)
    prepared = model.get_input_embeddings()
    del prepared.weight
    prepared.register_buffer("weight",weight,persistent=False)
    if sum(t.numel() for t in model.parameters()) != proof["parameters"] or model.config.vocab_size != 151936:
        raise ValueError("The native actual stored parameter ledger changed")
    return model.eval()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","construct"))
    action=parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan=freeze()
    lock=REPORT/"plan.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("The weight-only narrow-column rule changed")
    if not lock.exists():
        save(lock,plan)
    if action=="construct":
        if (REPORT/"construction.json").exists():
            raise ValueError("The only fixed narrow-column candidate already exists")
        construct(plan)
