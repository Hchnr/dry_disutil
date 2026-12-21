"""Load the fixed byte-parent scout factors in a real byte-matched BF16 Qwen checkpoint."""

import argparse
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from audit_qwen15b_byte_morphology_tail_residual import REPORT, WORK
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import ASSETS, FILES, model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_byte_morphology_tail_residual import byte_parent_rows
from drydistill.qwen_eight_term_tail_residual import decode_eight
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput, PARENT
from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat
from drydistill.qwen_vocab_subspace import SubspaceInput


ARM = "rank128_byte_morphology_tail_residual"


@torch.inference_mode()
def restore_byte_tail(model, tokenizer, expected_dictionary):
    first, head = model.get_input_embeddings(), model.lm_head
    device = head.weight.device
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        weight, basis = head.weight.detach().cpu(), head.basis.detach().cpu()
        c, idx, amp = decode_eight(head.coefficients.detach().cpu(), basis)
        axes = dictionary(weight, basis).to(torch.bfloat16)
        if fingerprint_bfloat(axes) != expected_dictionary:
            raise ValueError("Failed to reproduce the existing CPU dictionary")
        scale = coefficient_scale(c, basis)
        gain = scale[:, None] * amp
        active = amp[:, -1] == PARENT
        parents = byte_parent_rows(tokenizer, head.logical_rows.cpu().tolist(), len(weight), len(c))
        code = idx[active, -1]
        selected = parents[active, code.bitwise_right_shift(6)]
        if (selected < 0).any():
            raise ValueError("A newly packed byte parent slot is unavailable")
        idx[active, -1] = selected + len(axes)
        norm = weight.index_select(0, selected).float().norm(dim=-1)
        gain[active, -1] = ((code.bitwise_and(63) - 32) * 8 * scale[active]) / norm.clamp_min(1e-20)
    finally:
        torch.set_num_threads(threads)
    coefficients = torch.nn.Parameter(c.to(device), requires_grad=head.coefficients.requires_grad)
    model.set_input_embeddings(SubspaceInput(first.weight, first.basis, coefficients, first.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(head.weight, head.basis, coefficients, head.logical_rows,
                                                    axes.to(device), idx.to(device), gain.to(device)))
    return model


@torch.inference_mode()
def run(action):
    static = read(REPORT / "full_vocab_weight_scout.json")
    protocol = read(REPORT / "plan.json")
    previous = protocol["previous_fixed_model"]
    receipt = read(REPORT / "static_factor_receipt.json")
    fixed = WORK / "fixed_factors.safetensors"
    if not static["candidate_gate"] or static["plan_sha256"] != sha256(REPORT / "plan.json") or receipt["sha256"] != sha256(fixed):
        raise ValueError("A single prospectively qualifying byte-parent scout is required")
    refs = (Path(__file__), REPORT / "plan.json", REPORT / "static_factor_receipt.json", REPORT / "full_vocab_weight_scout.json",
            Path("src/drydistill/qwen_byte_morphology_tail_residual.py"), Path("src/drydistill/qwen_morphology_tail_residual.py"))
    freeze = REPORT / "export_protocol.json"
    plan = {"source_sha256": {str(p): sha256(p) for p in refs}, "scout_receipt": receipt,
            "candidate": "Same entire physical budget, BF16 input and output shape, original morphology parents, and runtime buffers"}
    if freeze.exists() and read(freeze) != plan:
        raise ValueError("The byte-parent export lock changed")
    if not freeze.exists():
        save(freeze, plan)
    if action == "freeze":
        return
    source = Path(previous["path"])
    check_files(source, previous["files"])
    target = WORK / ARM
    target.mkdir(exist_ok=True)
    for k in (*ASSETS, "config.json"):
        shutil.copyfile(source / k, target / k)
    install_link(target / "model.safetensors", source / "model.safetensors")
    shutil.copyfile(fixed, target / "vocabulary.safetensors")
    mapping = read(source / "mapping.json")
    save(target / "mapping.json", {**mapping, "packed_tail_residual_format": 5,
                                  "eight_term_export_plan_sha256": sha256(freeze)})
    for name in ("mapping.json", "vocabulary.safetensors"):
        if (source / name).stat().st_size != (target / name).stat().st_size:
            raise ValueError(f"{name} stopped being exactly byte-matched")
    tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
    model = restore_byte_tail(model_for(SimpleNamespace(work=WORK, device="cuda:7"), ARM), tokenizer, previous["cpu_dictionary_sha256"])
    head, embed = model.lm_head, model.get_input_embeddings()
    logits = model(input_ids=torch.tensor([[101, 102, 103, 104]], device="cuda:7"), use_cache=True, logits_to_keep=1).logits
    params = sum(p.numel() for p in model.parameters())
    tensors = load_file(fixed)
    c, _, a = decode_eight(tensors["coefficients"], tensors["basis"])
    caches = {k: v.numel() * v.element_size() for k, v in head.named_buffers() if k in ("directions", "indices", "correction")}
    if (params != previous["parameters"] or logits.shape != (1, 1, previous["native_BF16_logical_logits"])
            or logits.dtype != torch.bfloat16 or not logits.isfinite().all() or sum(caches.values()) != previous["native_output_cache_bytes"]
            or head.coefficients is not embed.coefficients or head.basis is not embed.basis
            or not head.coefficients.cpu().view(torch.int16).equal(c.view(torch.int16))
            or not (head.indices[:, -1].cpu() >= 256).equal(a[:, -1] == PARENT)):
        raise ValueError("The actual BF16 loader failed the byte-matched construction check")
    result = {"path": str(target), "files": {k: sha256(target / k) for k in (*FILES, "vocabulary.safetensors")},
              "parameters": params, "native_output_cache_bytes": sum(caches.values()), "cache_bytes_by_name": caches,
              "native_BF16_logical_logits": logits.size(-1), "same_persistent_factor_size_bytes": (target / "vocabulary.safetensors").stat().st_size,
              "same_persistent_mapping_size_bytes": (target / "mapping.json").stat().st_size,
              "cpu_dictionary_sha256": previous["cpu_dictionary_sha256"], "new_byte_parent_rows": receipt["new_parents"],
              "export_protocol_sha256": sha256(freeze)}
    save(REPORT / "construction.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export"))
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run(parser.parse_args().action)
