"""Run the unchanged utility protocol while reusing one checked native Qwen load."""

from hashlib import sha256 as tensor_digest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import confirm_qwen15b_six_term_tail_prior_natural as evaluator
import confirm_qwen15b_weight_parent_tail_prior_natural as fixed
from export_qwen15b_weight_parent_tail_residual import ARM, REPORT, WORK
from score_qwen15b_vocab_subspace import read

from drydistill import qwen_weight_parent_tail_residual as runtime
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_packed_tail_residual import AMPLITUDE_DIVISOR


ORIGINAL_SCALE_SHA256 = "2528591c35da697f6e97cbab9e8a5e204bf33923ae0d50d0d82b25e2c7065a3e"


def exact_early_scale(coefficients, basis):
    c = coefficients.float()
    b = basis.float()
    gram = b @ b.T
    product = c @ gram
    energy = product * c
    scale = energy.sum(-1).clamp_min(1e-20).sqrt() / AMPLITUDE_DIVISOR
    if tensor_digest(scale.numpy().tobytes()).hexdigest() != ORIGINAL_SCALE_SHA256:
        raise ValueError("The explicit temporary allocation did not reproduce the original scale bitwise")
    return scale


@torch.inference_mode()
def run():
    args = SimpleNamespace(action="utility", work=WORK, report=REPORT, device="cuda:7")
    strict = fixed.OUT / "decision.json"
    if not read(strict)["strict_all_ten_pass"]:
        raise ValueError("This fixed checkpoint did not pass the original strict gate")
    item = read(REPORT / "construction.json")
    factor_file = Path(item["path"]) / "vocabulary.safetensors"
    if sha256(factor_file) != item["files"]["vocabulary.safetensors"]:
        raise ValueError("The original physical factor file changed")
    arrays = load_file(factor_file)
    coefficients, _, _, _ = runtime.decode_weight_parent(arrays["coefficients"], arrays["basis"])
    # Preserve all original intermediates and their arithmetic before other CPU BLAS calls.
    scale = exact_early_scale(coefficients, arrays["basis"])
    if not scale.isfinite().all():
        raise ValueError("The exactly reused original F32 scale is invalid")
    coefficients_bits = coefficients.view(torch.int16)
    basis_bits = arrays["basis"].view(torch.int16)
    current_model = None

    def checked_scale(c, b):
        if not c.view(torch.int16).equal(coefficients_bits) or not b.view(torch.int16).equal(basis_bits):
            raise ValueError("The native decoder did not present the exact checked factors")
        return scale

    def native_once(current_args, role):
        nonlocal current_model
        if role != ARM or current_args.device != args.device:
            raise ValueError("The original utility must score just the one admitted candidate")
        if current_model is None:
            with patch.object(runtime, "coefficient_scale", checked_scale):
                current_model = fixed.native(current_args, role)
        return current_model

    receipt_path = REPORT / "general_quality/load_recovery_receipt.json"
    receipt = {"source_sha256": {str(p): sha256(p) for p in (Path(__file__), Path(fixed.__file__), Path(evaluator.__file__), strict)},
               "factor_sha256": sha256(factor_file), "scale_f32_sha256": tensor_digest(scale.numpy().tobytes()).hexdigest(),
               "scale_elements": scale.numel(), "operation": "The original F32 coefficient_scale runs on the identical BF16 inputs before "
                            "large CPU BLAS tasks. Candidate reuses one verified native model across all established utility benchmarks. "
                            "The original data, actual model logits, scoring, question IDs and thresholds are unchanged."}
    if receipt_path.exists() and read(receipt_path) != receipt:
        raise ValueError("The repeated CPU scale or its provenance differs")
    if not receipt_path.exists():
        receipt_path.parent.mkdir(exist_ok=True)
        save(receipt_path, receipt)
    print("Verified original F32 scale and prepared single native load", receipt["scale_f32_sha256"], flush=True)
    with patch.multiple(evaluator, ARM=ARM, FOUR=fixed.LEGACY, REPORT=REPORT, OUT=fixed.OUT,
                        BASE=fixed.BASE, prepare=fixed.prepare, native=native_once):
        evaluator.run(args)


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
