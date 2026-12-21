"""Load the one preregistered exact weight-neighbor parent checkpoint on GPU7."""

import argparse
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from audit_qwen15b_weight_parent_tail_residual import REPORT, WORK
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import ASSETS, FILES, model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_morphology_tail_residual import PARENT
from drydistill.qwen_weight_parent_tail_residual import decode_weight_parent, restore_weight_parent_tail


ARM = "rank128_weight_parent_tail_residual"


@torch.inference_mode()
def run(action):
    scout = read(REPORT / "full_vocab_weight_scout.json")
    factors = WORK / "fixed_factors.safetensors"
    unfitted = read(REPORT / "plan.json")["anchor"]
    packed = read(REPORT / "static_factor_receipt.json")
    if (not scout["static_gate"] or scout["plan_sha256"] != sha256(REPORT / "plan.json")
            or packed["bank_sha256"] != scout["bank_sha256"] or sha256(factors) != packed["sha256"]):
        raise ValueError("The one frozen weight-neighbor fit did not pass its material static gate")
    refs = (Path(__file__), REPORT / "plan.json", REPORT / "static_factor_receipt.json", REPORT / "full_vocab_weight_scout.json",
            Path("src/drydistill/qwen_weight_parent_tail_residual.py"), Path("src/drydistill/qwen_morphology_tail_residual.py"))
    plan = {"sources_sha256": {str(p): sha256(p) for p in refs}, "static_receipt": packed, "anchor": unfitted,
            "native_scope": "BF16 body, input lookup, exact output and original tokenizer unchanged; exact runtime cache and full logits."}
    lock = REPORT / "export_protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The retained neighbor export lock changed")
    if not lock.exists():
        save(lock, plan)
    if action == "freeze":
        return
    base = Path(unfitted["path"])
    check_files(base, unfitted["files"])
    out = WORK / ARM
    out.mkdir(exist_ok=True)
    for name in (*ASSETS, "config.json"):
        shutil.copyfile(base / name, out / name)
    install_link(out / "model.safetensors", base / "model.safetensors")
    shutil.copyfile(factors, out / "vocabulary.safetensors")
    mapping = read(base / "mapping.json")
    save(out / "mapping.json", {**mapping, "packed_tail_residual_format": 6, "eight_term_export_plan_sha256": sha256(lock)})
    for name in ("mapping.json", "vocabulary.safetensors"):
        if (out / name).stat().st_size != (base / name).stat().st_size:
            raise ValueError(f"Changed persistent bytes in {name}")
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    model = model_for(SimpleNamespace(work=WORK, device="cuda:7"), ARM)
    model = restore_weight_parent_tail(model, tok, unfitted["cpu_dictionary_sha256"], packed["bank_sha256"])
    head, embed = model.lm_head, model.get_input_embeddings()
    params = sum(x.numel() for x in model.parameters())
    sample = model(input_ids=torch.tensor([[101, 102, 103, 104]], device="cuda:7"), use_cache=True, logits_to_keep=1).logits
    c0 = load_file(factors)
    exact_c, _, sign, newly = decode_weight_parent(c0["coefficients"], c0["basis"])
    cache = {name: value.numel() * value.element_size() for name, value in head.named_buffers()
             if name in ("directions", "indices", "correction")}
    if (params != unfitted["parameters"] or not head.coefficients.cpu().view(torch.int16).equal(exact_c.view(torch.int16))
            or head.coefficients is not embed.coefficients or head.basis is not embed.basis
            or not (head.indices[:, -1].cpu() >= 256).equal(sign[:, -1] == PARENT)
            or int(newly.sum()) != packed["weight_parent_rows"] or sum(cache.values()) != unfitted["native_output_cache_bytes"]
            or sample.shape != (1, 1, unfitted["native_BF16_logical_logits"]) or sample.dtype != torch.bfloat16
            or not sample.isfinite().all()):
        raise ValueError("Native real checkpoint or physical storage changed from the fixed construction")
    receipt = {"path": str(out), "files": {name: sha256(out / name) for name in (*FILES, "vocabulary.safetensors")},
               "parameters": params, "native_BF16_logical_logits": sample.size(-1), "native_output_cache_bytes": sum(cache.values()),
               "cache_bytes_by_name": cache, "bank_sha256": packed["bank_sha256"], "cpu_dictionary_sha256": unfitted["cpu_dictionary_sha256"],
               "weight_parent_rows": packed["weight_parent_rows"], "existing_morphology_rows": packed["existing_morphology_rows"],
               "same_persistent_factor_size_bytes": (out / "vocabulary.safetensors").stat().st_size,
               "same_persistent_mapping_size_bytes": (out / "mapping.json").stat().st_size, "export_protocol_sha256": sha256(lock)}
    save(REPORT / "construction.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export"))
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run(parser.parse_args().action)
