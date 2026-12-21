"""Audit the deterministic decoding of an already frozen packed Qwen checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from drydistill.qwen_packed_tail_residual import carriers, coefficient_scale, dictionary, unpack
from scripts.ifeval_run import sha, verify, write_json

REPORT = Path("reports/query_compact/qwen15b_packed_tail_residual")
EMBED = "model.embed_tokens.weight"


def fingerprint(tensor):
    bits = tensor.detach().cpu().contiguous().view(torch.int16).numpy()
    return hashlib.sha256(bits.tobytes()).hexdigest()


@torch.inference_mode()
def reconstruct(exact, basis, stored, device):
    started = monotonic()
    exact, basis, stored = (tensor.to(device) for tensor in (exact, basis, stored))
    axes = dictionary(exact, basis).to(torch.bfloat16)
    decoded, indices, amplitudes = unpack(stored, basis)
    scale = coefficient_scale(decoded, basis)
    result = (axes.cpu(), indices.cpu(), amplitudes.cpu(), scale.cpu(), carriers(basis).cpu(), decoded.cpu())
    return result, monotonic() - started


def correction(axes, hidden, indices, amplitudes, scales):
    projections = hidden @ axes.float().T
    return (projections[:, indices] * (amplitudes * scales[:, None])).sum(-1)


def run(device):
    receipt_path = REPORT / "construction.json"
    receipt = json.loads(receipt_path.read_text())
    path = Path(receipt["path"])
    audit_path = REPORT / "static_audit.json"
    verify(audit_path, receipt["static_audit_sha256"])
    for filename in ("model.safetensors", "vocabulary.safetensors", "config.json"):
        verify(path / filename, receipt["files"][filename])
    expected = json.loads(audit_path.read_text())["dictionary_bfloat16_sha256"]
    factors = load_file(path / "vocabulary.safetensors")
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as file:
        exact = file.get_tensor(EMBED)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    (cpu, cpu_indices, cpu_amp, cpu_scale, cpu_carriers, cpu_coeff), cpu_time = reconstruct(
        exact, factors["basis"], factors["coefficients"], "cpu"
    )
    (gpu, gpu_indices, gpu_amp, gpu_scale, gpu_carriers, gpu_coeff), gpu_time = reconstruct(
        exact, factors["basis"], factors["coefficients"], device
    )
    # Compare the decoded corrections under one common FP32 accumulator and deterministic weight-derived queries.
    probes = torch.linspace(0, len(exact) - 1, 64).long()
    hidden = exact[probes].float()
    c = correction(cpu, hidden, cpu_indices, cpu_amp, cpu_scale)
    g = correction(gpu, hidden, gpu_indices, gpu_amp, gpu_scale)
    cos = torch.nn.functional.cosine_similarity(cpu.float(), gpu.float(), dim=1)
    result = {
        "construction_sha256": sha(receipt_path), "static_audit_sha256": sha(audit_path),
        "dictionary_bfloat16_sha256": {"frozen_export": expected, "cpu": fingerprint(cpu), device: fingerprint(gpu)},
        "cpu_matches_export": fingerprint(cpu) == expected, "gpu_matches_export": fingerprint(gpu) == expected,
        "axes_bitwise_equal_rows": int((cpu.view(torch.int16) == gpu.view(torch.int16)).all(1).sum()),
        "axes_total_rows": len(cpu), "axes_minimum_corresponding_cosine": float(cos.min()),
        "axis_elements_exact_fraction": float((cpu.view(torch.int16) == gpu.view(torch.int16)).float().mean()),
        "carrier_order_equal": torch.equal(cpu_carriers, gpu_carriers),
        "indices_equal": torch.equal(cpu_indices, gpu_indices), "signed_amplitudes_equal": torch.equal(cpu_amp, gpu_amp),
        "decoded_coefficients_equal": torch.equal(cpu_coeff.view(torch.int16), gpu_coeff.view(torch.int16)),
        "correction_probes": len(probes), "correction_relative_frobenius": float((c - g).norm() / g.norm()),
        "correction_maximum_absolute_error": float((c - g).abs().max()),
        "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "reconstruction_seconds_after_file_validation": {"cpu": cpu_time, device: gpu_time},
    }
    write_json(REPORT / "cross_backend_decode_audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    run(parser.parse_args().device)
