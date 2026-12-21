"""Preregister, statically check, and materialize one adaptive eight-term Qwen checkpoint."""

import argparse
import gc
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from audit_qwen15b_six_term_tail_residual import MIN_SCRIPT_ROWS, script
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_eight_term_tail_residual import (CARRIERS, TERMS, clear_columns, decode_eight, encode_eight,
                                                    encoded_columns, restore_eight_term_tail)
from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import decode_six, fingerprint_bfloat


FOUR = Path("reports/query_compact/qwen15b_packed_tail_residual")
SIX = FOUR.parent / "qwen15b_six_term_tail_residual"
REPORT = FOUR.parent / "qwen15b_eight_term_tail_residual"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_eight_term_tail_residual")
ARM = "rank128_eight_term_adaptive_residual"


def freeze():
    instruction = read(FOUR / "plan.json")
    control = read(SIX / "construction.json")
    sources = (Path(__file__), Path("src/drydistill/qwen_eight_term_tail_residual.py"),
               Path("src/drydistill/qwen_packed_tail_residual.py"), Path("src/drydistill/qwen_six_term_tail_residual.py"),
               Path("scripts/audit_qwen15b_six_term_tail_residual.py"), FOUR / "plan.json", SIX / "construction.json")
    return {"same_persistent_parameter_count": control["parameters"], "teacher": instruction["teacher"],
            "unmodified_128_axis_anchor": instruction["base"], "six_term_comparison": control,
            "source_sha256": {str(x): sha256(x) for x in sources}, "terms": TERMS, "carriers_per_row": CARRIERS,
            "static_rule": "Fixed CPU canonical 256-axis dictionary from the stored exact word matrix and 128 original shared axes. "
                           "Reuse the two lowest bits of each of the 64 least-impact coefficients (preclear all low bits only for ranking). "
                           "Select eight residual directions by largest absolute teacher projection for each of all 25170 rows, using the "
                           "existing row-norm/256 unit and 8-bit signed amplitude. No data or natural test IDs. Verify exact decode, "
                           "<=1% maximal input row drift and reduced worst teacher relative weight RMS error among groups with at least "
                           "128 Unicode script rows, compared with the actually stored former six-term codec under the same CPU dictionary."}


@torch.inference_mode()
def build(plan):
    p = Path(plan["unmodified_128_axis_anchor"]["path"])
    six = Path(plan["six_term_comparison"]["path"])
    teacher = Path(plan["teacher"]["path"])
    check_files(p, plan["unmodified_128_axis_anchor"]["files"])
    check_files(six, plan["six_term_comparison"]["files"])
    check_files(teacher, plan["teacher"]["files"])
    factors = load_file(p / "vocabulary.safetensors")
    former = load_file(six / "vocabulary.safetensors")
    b, old = factors["basis"], factors["coefficients"]
    if not b.view(torch.int16).equal(former["basis"].view(torch.int16)):
        raise ValueError("Prior six-term and original 128-axis basis differ")
    info = read(p / "mapping.json")
    aliases = torch.tensor(info["tail_to_prototype"])
    inverse = torch.full((len(old),), len(aliases), dtype=torch.long)
    tail = (aliases >= info["physical_size"]).nonzero()[:, 0]
    inverse.scatter_reduce_(0, aliases[tail] - info["physical_size"], tail, reduce="amin")
    with safe_open(p / "model.safetensors", framework="pt") as stock:
        count = sum(math.prod(stock.get_slice(k).get_shape()) for k in stock.keys())
        axes = dictionary(stock.get_tensor(EMBED), b).to(torch.bfloat16)
    with safe_open(teacher / "model.safetensors", framework="pt") as original:
        e = original.get_tensor(EMBED).index_select(0, inverse).float()
    digest = fingerprint_bfloat(axes)
    if digest != plan["six_term_comparison"]["cpu_dictionary_sha256"]:
        raise ValueError("The CPU dictionary changed across the six/eight comparison")
    bf, q = b.float(), axes.float()
    c6, i6, a6 = decode_six(former["coefficients"], b)
    estimate6 = c6.float() @ bf
    estimate6 += (q[i6] * (coefficient_scale(c6, b)[:, None] * a6)[:, :, None]).sum(1)
    error6 = (e-estimate6).square().sum(-1)
    del estimate6
    carriers = encoded_columns(old,b)
    c8 = clear_columns(old, carriers)
    projection = e @ q.T
    axis_idx = projection.abs().argsort(dim=1, descending=True, stable=True)[:, :TERMS]
    scale = coefficient_scale(c8,b)
    amplitudes = (projection.gather(1,axis_idx) / scale[:, None]).round().clamp(-127, 127).int()
    packed = encode_eight(c8, carriers, axis_idx, amplitudes)
    decoded, verified_axis, verified_amp = decode_eight(packed, b)
    if not (verified_axis.equal(axis_idx) and verified_amp.equal(amplitudes) and decoded.view(torch.int16).equal(c8.view(torch.int16))
            and encoded_columns(packed,b).equal(carriers)):
        raise ValueError("Adaptive eight-term bit codec did not roundtrip")
    estimate8 = c8.float() @ bf
    original_input = old.float() @ bf
    movement = (estimate8-original_input).norm(dim=-1)/original_input.norm(dim=-1).clamp_min(1e-20)
    estimate8 += (q[axis_idx] * (scale[:, None] * amplitudes)[:, :, None]).sum(1)
    error8 = (e-estimate8).square().sum(-1)
    exact = e.square().sum(-1)
    tokenizer = Tokenizer.from_file(str(p / "tokenizer.json"))
    script_labels = [script(tokenizer.decode([i], skip_special_tokens=False)) for i in inverse.tolist()]
    tables = {}
    for key in ("all", *sorted(set(script_labels))):
        group = torch.tensor([key == "all" or label == key for label in script_labels],dtype=torch.bool)
        limit = float(exact[group].sum())
        six_energy, eight_energy = float(error6[group].sum()), float(error8[group].sum())
        tables[key] = {"rows": int(group.sum()), "six_teacher_relative_weight_RMS_pct": 100*math.sqrt(six_energy/limit),
                       "eight_teacher_relative_weight_RMS_pct": 100*math.sqrt(eight_energy/limit),
                       "relative_energy_change_pct": 100*(eight_energy/six_energy-1),
                       "eight_max_input_drift_pct": 100*float(movement[group].max())}
    worst = {k:max((row[f"{k}_teacher_relative_weight_RMS_pct"], name) for name,row in tables.items()
                  if name != "all" and row["rows"] >= MIN_SCRIPT_ROWS) for k in ("six","eight")}
    max_drift = tables["all"]["eight_max_input_drift_pct"]
    stats = {"plan_sha256": sha256(REPORT / "plan.json"), "same_storage_parameters": count + old.numel() + b.numel(),
             "rows_above_one_pct_input": int((movement > .01).sum()), "registered_worst_script": worst,
             "static_gate": max_drift <= 1 and worst["eight"][0] < worst["six"][0],"scripts": tables,
             "cpu_dictionary_sha256": digest, "dictionary_orthogonality_loaded_from_same_exact_matrix": True}
    save(REPORT / "static_eight_against_six.json",stats)
    print("Eight-term static", stats, flush=True)
    if not stats["static_gate"]:
        return
    if stats["same_storage_parameters"] != plan["same_persistent_parameter_count"]:
        raise ValueError("The anchor did not preserve precisely the frozen physical parameter count")
    output = WORK / ARM
    output.mkdir(exist_ok=True)
    for key in (*ASSETS, "config.json"):
        shutil.copyfile(p / key, output / key)
    install_link(output / "model.safetensors", p / "model.safetensors")
    save_file({"basis": b, "coefficients": packed}, output / "vocabulary.safetensors", metadata={"format": "pt"})
    if (output/"vocabulary.safetensors").stat().st_size != (six/"vocabulary.safetensors").stat().st_size:
        raise ValueError("Eight-term persistent packed bytes differ from original file")
    save(output/"mapping.json", {**info,"packed_tail_residual_format":3,"eight_term_cpu_dictionary_sha256":digest,
                                  "eight_term_export_plan_sha256":stats["plan_sha256"]})
    del e, error6, error8, estimate8, original_input, projection, q, axes
    gc.collect()
    net = restore_eight_term_tail(model_for(SimpleNamespace(work=WORK,device="cuda:7"),ARM),digest)
    check = net(input_ids=torch.tensor([[101,102,103,104]],device="cuda:7"),use_cache=True,logits_to_keep=1).logits
    head, embed = net.lm_head, net.get_input_embeddings()
    if (check.shape!=(1,1,len(aliases)) or not check.isfinite().all() or net.dtype!=torch.bfloat16
            or sum(v.numel() for v in net.parameters()) != plan["same_persistent_parameter_count"]
            or not head.coefficients.cpu().view(torch.int16).equal(decoded.view(torch.int16))
            or not head.indices.cpu().equal(axis_idx) or head.coefficients is not embed.coefficients or head.basis is not embed.basis):
        raise ValueError("GPU7 did not decode the exact CPU-written eight-term solution")
    caches = {key: value.numel()*value.element_size() for key,value in head.named_buffers()
              if key in ("directions", "indices", "correction")}
    receipt = {"path": str(output), "files": {k:sha256(output/k) for k in (*FILES,"vocabulary.safetensors")},
               "parameters": plan["same_persistent_parameter_count"], "native_output_cache_bytes":sum(caches.values()),
               "cache_bytes_by_name": caches, "native_BF16_logical_logits": int(check.size(-1)),"exact_dynamic_carrier_roundtrip":True,
               "same_persistent_factor_size_bytes":(output/"vocabulary.safetensors").stat().st_size,
               "cpu_dictionary_sha256":digest,"physical_directions":int(b.size(0)),"plan_sha256":stats["plan_sha256"],
               "static_evidence_sha256":sha256(REPORT/"static_eight_against_six.json")}
    save(REPORT/"construction.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze","export"))
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan=freeze()
    lock=REPORT/"plan.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("The one eight-term plan changed")
    if not lock.exists():
        save(lock,plan)
    if parser.parse_args().action=="export":
        build(plan)
