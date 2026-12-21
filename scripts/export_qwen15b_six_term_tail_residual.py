"""Materialize the already chosen adaptive six-term weight-only codec and check BF16 runtime."""

import gc
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import (
    CARRIERS, TERMS, carrier_positions, decode_six, encode_six, fingerprint_bfloat, plain_coefficients,
    restore_six_term_tail,
)


FOUR = Path("reports/query_compact/qwen15b_packed_tail_residual")
REPORT = FOUR.parent / "qwen15b_six_term_tail_residual"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_six_term_tail_residual")
ARM = "rank128_six_term_adaptive_residual"


@torch.inference_mode()
def build():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    WORK.mkdir(exist_ok=True)
    existing = read(FOUR / "plan.json")
    previous = read(FOUR / "construction.json")
    static = read(REPORT / "summary.json")
    if not static["admit_static"] or static["plan_sha256"] != sha256(REPORT / "plan.json"):
        raise ValueError("Only the existing eligible static design can be exported")
    prereg = {"static_plan_sha256": sha256(REPORT / "plan.json"), "static_summary_sha256": sha256(REPORT / "summary.json"),
              "preserved_four_term_artifact": previous, "same_persistent_float_elements": previous["parameters"],
              "code_terms": TERMS, "carrier_positions_per_row": CARRIERS, "dict_rebuild": "fixed eight-thread CPU float32 recipe",
              "field_hashes": {str(p): sha256(p) for p in (Path(__file__), Path("src/drydistill/qwen_six_term_tail_residual.py"),
                                                          Path("src/drydistill/qwen_packed_tail_residual.py"), FOUR / "plan.json")}}
    freeze = REPORT / "export_protocol.json"
    if freeze.exists() and read(freeze) != prereg:
        raise ValueError("The single export procedure changed")
    if not freeze.exists():
        save(freeze, prereg)
    anchor, teacher = Path(existing["base"]["path"]), Path(existing["teacher"]["path"])
    four = Path(previous["path"])
    check_files(anchor, existing["base"]["files"])
    check_files(teacher, existing["teacher"]["files"])
    check_files(four, previous["files"])
    factors = load_file(anchor / "vocabulary.safetensors")
    basis, old = factors["basis"], factors["coefficients"]
    metadata = read(anchor / "mapping.json")
    rows = torch.tensor(metadata["tail_to_prototype"])
    boundary = metadata["physical_size"]
    low = (rows >= boundary).nonzero()[:, 0]
    representative = torch.full((len(old),), len(rows), dtype=torch.long)
    representative.scatter_reduce_(0, rows[low] - boundary, low, reduce="amin")
    with safe_open(anchor / "model.safetensors", framework="pt") as existing_body:
        count = sum(math.prod(existing_body.get_slice(key).get_shape()) for key in existing_body.keys())
        axes = dictionary(existing_body.get_tensor(EMBED), basis).to(torch.bfloat16)
    with safe_open(teacher / "model.safetensors", framework="pt") as full:
        exact = full.get_tensor(EMBED).index_select(0, representative).float()
    chosen = carrier_positions(old, basis)
    decoded = plain_coefficients(old, chosen)
    response = exact @ axes.float().T
    index = response.abs().argsort(dim=1, descending=True, stable=True)[:, :TERMS]
    gains = (response.gather(1, index) / coefficient_scale(decoded, basis)[:, None]).round().clamp(-127, 127).int()
    packed = encode_six(decoded, chosen, index, gains)
    check, check_indices, check_gains = decode_six(packed, basis)
    if not (check.view(torch.int16).equal(decoded.view(torch.int16)) and check_indices.equal(index) and check_gains.equal(gains)
            and carrier_positions(packed,basis).equal(chosen)):
        raise ValueError("Six-term codec failed exact dynamic-carrier round trip")
    old_input = old.float() @ basis.float()
    new_input = decoded.float() @ basis.float()
    movement = 100 * ((new_input-old_input).norm(dim=-1) / old_input.norm(dim=-1).clamp_min(1e-20)).max().item()
    if (abs(movement-static["six_vs_four_max_single_row_input_drift_pct"][0]) > 1e-5 or movement > 1
            or count + packed.numel() + basis.numel() != previous["parameters"]):
        raise ValueError("Could not reproduce static BF16 input and physical budget")
    axes_sha = fingerprint_bfloat(axes)
    folder = WORK / ARM
    folder.mkdir(exist_ok=True)
    for file in (*ASSETS, "config.json"):
        shutil.copyfile(anchor / file, folder / file)
    install_link(folder / "model.safetensors", anchor / "model.safetensors")
    payload = folder / "vocabulary.safetensors"
    save_file({"basis": basis, "coefficients": packed}, payload, metadata={"format": "pt"})
    if payload.stat().st_size != (four / "vocabulary.safetensors").stat().st_size:
        raise ValueError("On-disk persistent width changed across four and six")
    save(folder / "mapping.json", {**metadata, "packed_tail_residual_format": 2,
         "six_term_cpu_dictionary_sha256": axes_sha, "six_term_export_protocol_sha256": sha256(freeze)})
    del exact, response, old_input, new_input, axes
    gc.collect()
    net = restore_six_term_tail(model_for(SimpleNamespace(work=WORK,device="cuda:7"), ARM), axes_sha)
    item = torch.tensor([[100, 523, 365, 879]], device="cuda:7")
    logits = net(input_ids=item, use_cache=True, logits_to_keep=1).logits
    head, embedded = net.lm_head, net.get_input_embeddings()
    if (logits.shape != (1, 1, len(rows)) or not logits.isfinite().all() or net.dtype != torch.bfloat16
            or head.coefficients is not embedded.coefficients or head.weight is not embedded.weight or head.basis is not embedded.basis
            or not head.coefficients.cpu().view(torch.int16).equal(decoded.view(torch.int16))
            or not head.indices.cpu().equal(index) or fingerprint_bfloat(head.directions) != axes_sha
            or sum(p.numel() for p in net.parameters()) != previous["parameters"]):
        raise ValueError("Actual native BF16 six-term decode differs from the frozen CPU encoding")
    storage = {name: buf.numel() * buf.element_size() for name,buf in head.named_buffers()
               if name in ("directions", "indices", "correction")}
    receipt = {"path": str(folder), "parameters": previous["parameters"], "physical_directions": 128,
               "native_BF16_logits": logits.size(-1), "files": {f:sha256(folder/f) for f in (*FILES, "vocabulary.safetensors")},
               "native_output_cache_bytes": sum(storage.values()), "native_extra_buffer_bytes_by_name": storage,
               "max_verified_input_row_drift_pct": movement, "cpu_dictionary_sha256": axes_sha,
               "same_float_tensor_and_serialized_factor_bytes": True, "exact_dynamic_carrier_roundtrip": True,
               "export_protocol_sha256": sha256(freeze)}
    save(REPORT / "construction.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    build()
