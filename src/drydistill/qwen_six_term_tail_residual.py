"""Decode the same-byte, dynamic-carrier six-term Qwen output residual format."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_vocab_subspace import SubspaceInput, SubspaceOutput


TERMS = 6
CARRIERS = 48


def carrier_positions(coefficients, basis):
    coarse = coefficients.view(torch.int16).bitwise_and(-4).view(torch.bfloat16)
    contribution = coarse.float().abs() * basis.float().norm(dim=1)
    return contribution.argsort(dim=1, stable=True)[:, :CARRIERS]


def plain_coefficients(coefficients, chosen):
    original = coefficients.view(torch.int16)
    return original.scatter(1, chosen, original.gather(1, chosen).bitwise_and(-4)).view(torch.bfloat16)


def encode_six(decoded, positions, axes, amplitudes):
    layout = axes.int().bitwise_or((amplitudes.int() + 128).bitwise_left_shift(8))
    shifts = torch.arange(0, 16, 2, device=layout.device)
    codes = layout[:, :, None].bitwise_right_shift(shifts).bitwise_and(3).reshape(-1, CARRIERS).to(torch.int16)
    values = decoded.view(torch.int16)
    return values.scatter(1, positions, values.gather(1, positions).bitwise_or(codes)).view(torch.bfloat16)


def decode_six(coefficients, basis):
    positions = carrier_positions(coefficients, basis)
    shifts = torch.arange(0, 16, 2, device=coefficients.device)
    collected = coefficients.view(torch.int16).gather(1, positions).int().bitwise_and(3).reshape(-1, TERMS, 8)
    words = collected.bitwise_left_shift(shifts).sum(-1)
    return plain_coefficients(coefficients, positions), words.bitwise_and(255), words.bitwise_right_shift(8) - 128


def fingerprint_bfloat(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


class SixTermTailOutput(SubspaceOutput):
    def __init__(self, weight, basis, coefficients, logical_rows, directions, indices, correction):
        super().__init__(weight, basis, coefficients, logical_rows)
        self.register_buffer("directions", directions, persistent=False)
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("correction", correction, persistent=False)

    def forward(self, hidden):
        exact = F.linear(hidden, self.weight)
        approx = F.linear(F.linear(hidden, self.basis), self.coefficients)
        residual_state = F.linear(hidden, self.directions)
        correction = approx.float()
        for term in range(TERMS):
            row = residual_state.index_select(-1, self.indices[:, term]).float()
            correction.addcmul_(row, self.correction[:, term])
        return torch.cat((exact, correction.to(approx.dtype)), dim=-1).index_select(-1, self.logical_rows)


@torch.inference_mode()
def restore_six_term_tail(model, expected_dictionary_sha256):
    original_in, head = model.get_input_embeddings(), model.lm_head
    device = head.basis.device
    threads = torch.get_num_threads()
    try:
        # Use the same CPU gather ranking and canonical CPU dictionary as the encoder.
        torch.set_num_threads(8)
        basis = head.basis.detach().cpu()
        decoded, indices, signed = decode_six(head.coefficients.detach().cpu(), basis)
        axes = dictionary(head.weight.detach().cpu(), basis).to(torch.bfloat16)
        if fingerprint_bfloat(axes) != expected_dictionary_sha256:
            raise ValueError("The rebuilt CPU dictionary differs from the frozen six-term encoding")
        amplitude = coefficient_scale(decoded, basis)[:, None] * signed
    finally:
        torch.set_num_threads(threads)
    new_coefficients = nn.Parameter(decoded.to(device), requires_grad=head.coefficients.requires_grad)
    model.set_input_embeddings(SubspaceInput(original_in.weight, original_in.basis, new_coefficients, original_in.logical_rows))
    model.set_output_embeddings(SixTermTailOutput(head.weight, head.basis, new_coefficients, head.logical_rows,
                                                  axes.to(device), indices.to(device), amplitude.to(device)))
    return model
