"""Export a single weight-only row-residual code in the existing BF16 tail bytes."""

import argparse
import gc
import hashlib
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
from drydistill.qwen_packed_tail_residual import (
    AMPLITUDE_DIVISOR, AXES, BITS_PER_CARRIER, CARRIERS, TERMS, carriers, cleared, coefficient_scale, dictionary,
    pack, restore_packed_tail, unpack,
)


PREVIOUS = Path("reports/query_compact/qwen15b_weight_only_rms_response")
REPORT = PREVIOUS.parent / "qwen15b_packed_tail_residual"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_packed_tail_residual")
ARM = "rank128_packed_teacher_tail_residual"
BASE = "rank128_rms_weight_only_response"


def freeze():
    old = read(PREVIOUS / "construction.json")
    source = read(PREVIOUS / "natural_confirmation/protocol.json")["teacher"]
    return {"base": old, "teacher": source, "parameter_budget": old["exact_parameters"], "source_fingerprints": {
               str(x): sha256(x) for x in (Path(__file__), Path("src/drydistill/qwen_packed_tail_residual.py"),
                                          PREVIOUS / "construction.json")},
            "same_original_tokenizer_and_exact_rows": True, "original_directions": 128,
            "code": {"dictionary_axes": AXES, "directions_per_row": TERMS, "carrier_fields": CARRIERS,
                     "bits_per_carrier": BITS_PER_CARRIER, "amplitude_unit": f"decoded row norm/{AMPLITUDE_DIVISOR}"},
            "rule": "Keep original 128 shared basis rows and original FFN/body. Compute principal axes of the orthogonal "
                    "residual covariance of the already stored exact vocabulary, canonicalize signs. Clear two BF16 low "
                    "mantissa bits in the 32 minimum basis-row-norm coordinates. Per physical tail row use this existing "
                    "64-bit space for four index uint8/amplitude int8 pairs. Choose by largest absolute projection of "
                    "that exact teacher row onto the positive-axis dictionary, no text. Quantize amplitude with the decoded "
                    "input row norm scaling and fixed signed range [-127,127]. Input uses the decoded, coarser coefficients. "
                    "The output adds the quantized correction to the usual 128-direction reconstruction. The native stored "
                    "BF16 shape and bytes of both factors are unchanged, extra generated runtime buffers reported separately.",
            "static_prerequisite": {"relative_input_reconstruction_RMS_pct_max": .75,
                                    "teacher_tail_residual_energy_reduction_pct_min": 2},
            "scoring": {"fitting_data": "none", "selection_by_historical_real_ids": False}}


def tensor_fingerprint(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def build(args, plan):
    base = Path(plan["base"]["path"])
    teacher = Path(plan["teacher"]["path"])
    check_files(base, plan["base"]["files"])
    check_files(teacher, plan["teacher"]["files"])
    factors = load_file(base / "vocabulary.safetensors", device=args.device)
    basis, old = factors["basis"], factors["coefficients"]
    info = read(base / "mapping.json")
    mapping = torch.tensor(info["tail_to_prototype"], device=args.device)
    full = info["physical_size"]
    eligible = (mapping >= full).nonzero()[:, 0]
    prototype = torch.full((len(old),), len(mapping), device=args.device, dtype=torch.long)
    prototype.scatter_reduce_(0, mapping[eligible] - full, eligible, reduce="amin")
    body = base / "model.safetensors"
    with safe_open(body, framework="pt") as bone:
        exact = bone.get_tensor(EMBED).to(args.device)
        count = sum(math.prod(bone.get_slice(k).get_shape()) for k in bone.keys())
    with safe_open(teacher / "model.safetensors", framework="pt") as truth:
        target = truth.get_tensor(EMBED).to(args.device).index_select(0, prototype).float()
    axes = dictionary(exact, basis).to(torch.bfloat16)
    decoded = cleared(old, basis)
    scale = coefficient_scale(decoded, basis)
    response = target @ axes.float().T
    chosen = response.abs().argsort(dim=1, descending=True, stable=True)[:, :TERMS]
    values = response.gather(1, chosen)
    signed = (values / scale[:, None]).round().clamp(-127, 127).int()
    packed = pack(decoded, basis, chosen, signed)
    restored, recovered, recovered_scale = unpack(packed, basis)
    if not (restored.view(torch.int16).equal(decoded.view(torch.int16)) and recovered.equal(chosen.int())
            and recovered_scale.equal(signed)):
        raise ValueError("The same-byte representation did not round-trip")
    b = basis.float()
    original_input, new_input = old.float() @ b, decoded.float() @ b
    residual = target - original_input
    output_approximation = new_input + ((scale[:, None] * signed)[:, :, None] * axes[chosen].float()).sum(1)
    input_movement = 100 * float((new_input - original_input).norm() / original_input.norm())
    relative_row_movement = (new_input - original_input).norm(dim=-1) / original_input.norm(dim=-1).clamp_min(1e-12)
    output_energy = 100 * float(1 - (target - output_approximation).square().sum() / residual.square().sum())
    evidence = {"same_persistent_BF16_size": int(old.numel()) == int(packed.numel()),
                "original_storage_parameter_count": count + old.numel() + basis.numel(),
                "carrier_coordinates": carriers(basis).cpu().tolist(),"relative_input_reconstruction_RMS_pct": input_movement,
                "relative_input_reconstruction_max_row_pct": float(relative_row_movement.max()) * 100,
                "teacher_tail_residual_energy_reduction_pct": output_energy,
                "saturated_amplitudes": int((signed.abs() == 127).sum()), "dictionary_bfloat16_sha256": tensor_fingerprint(axes),
                "max_dictionary_shared_span_overlap": float((torch.nn.functional.normalize(axes.float()) @
                    torch.nn.functional.normalize(b).T).abs().max()),
                "extra_persistent_floats": 0,
                "runtime_derived_buffers_bytes": axes.numel() * 2 + signed.numel() * 4 + recovered.numel() * 4,
                "advanced": input_movement <= .75 and output_energy >= 2}
    save(REPORT / "static_audit.json", evidence)
    print("Packed residual static", evidence, flush=True)
    if not evidence["advanced"]:
        return
    if evidence["original_storage_parameter_count"] != plan["parameter_budget"]:
        raise ValueError("Wrong parameter budget in the physically unchanged body")
    output = WORK / ARM
    output.mkdir(exist_ok=True)
    for file in (*ASSETS, "config.json"):
        shutil.copyfile(base / file, output / file)
    install_link(output / "model.safetensors", body)
    save(output / "mapping.json", {**info, "packed_tail_residual_format": 1,
                                   "packed_tail_residual_plan_sha256": sha256(REPORT / "plan.json")})
    target_file = output / "vocabulary.safetensors"
    save_file({"basis": basis.cpu(), "coefficients": packed.cpu()}, target_file, metadata={"format": "pt"})
    if target_file.stat().st_size != (base / "vocabulary.safetensors").stat().st_size:
        raise ValueError("The widened coding changed serialized float payload size")
    del exact, target, output_approximation, residual
    gc.collect()
    net = restore_packed_tail(model_for(args, ARM))
    head, embedding = net.lm_head, net.get_input_embeddings()
    logits = net(input_ids=torch.tensor([[100, 523, 365, 879]], device=args.device), use_cache=True, logits_to_keep=1).logits
    if (logits.shape != (1, 1, len(mapping)) or not logits.isfinite().all() or net.dtype != torch.bfloat16
            or tensor_fingerprint(head.directions) != evidence["dictionary_bfloat16_sha256"]
            or head.coefficients is not embedding.coefficients or head.basis is not embedding.basis
            or not head.coefficients.view(torch.int16).equal(decoded.view(torch.int16))
            or sum(p.numel() for p in net.parameters()) != plan["parameter_budget"]):
        raise ValueError("Native packed checkpoint did not preserve tied storage, pipeline, or budget")
    save(REPORT / "construction.json", {"path": str(output), "files": {key: sha256(output / key) for key in (*FILES, "vocabulary.safetensors")},
         "parameters": plan["parameter_budget"], "original_shared_rank": basis.size(0), "full_logits": len(mapping),
         "same_serialized_weight_bytes": True, "runtime_buffer_bytes": evidence["runtime_derived_buffers_bytes"],
         "plan_sha256": sha256(REPORT / "plan.json"), "static_audit_sha256": sha256(REPORT / "static_audit.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export"))
    torch.set_float32_matmul_precision("highest")
    opts = SimpleNamespace(**vars(parser.parse_args()), work=WORK, device="cuda:7")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    recipe = freeze()
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != recipe:
        raise ValueError("The single weight-only codec preregistration drifted")
    if not lock.exists():
        save(lock, recipe)
    if opts.action == "export":
        build(opts, recipe)
