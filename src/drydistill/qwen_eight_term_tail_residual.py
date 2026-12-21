"""Optional two-bit carrier format with eight adaptive Qwen output residual terms."""

import torch
from torch import nn
from torch.nn import functional as F

from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat
from drydistill.qwen_vocab_subspace import SubspaceInput, SubspaceOutput


TERMS = 8
CARRIERS = 64


def encoded_columns(coefficients, basis):
    coarse = coefficients.view(torch.int16).bitwise_and(-4).view(torch.bfloat16)
    impact = coarse.float().abs() * basis.float().norm(dim=1)
    return impact.argsort(dim=1, stable=True)[:, :CARRIERS]


def clear_columns(coefficients, positions):
    values = coefficients.view(torch.int16)
    return values.scatter(1, positions, values.gather(1, positions).bitwise_and(-4)).view(torch.bfloat16)


def encode_eight(decoded, positions, axes, amplitudes):
    words = axes.int().bitwise_or((amplitudes.int() + 128).bitwise_left_shift(8))
    shifts = torch.arange(0, 16, 2, device=words.device)
    bits = words[:, :, None].bitwise_right_shift(shifts).bitwise_and(3).reshape(-1, CARRIERS).to(torch.int16)
    values = decoded.view(torch.int16)
    return values.scatter(1, positions, values.gather(1, positions).bitwise_or(bits)).view(torch.bfloat16)


def decode_eight(coefficients, basis):
    positions = encoded_columns(coefficients, basis)
    shifts = torch.arange(0, 16, 2, device=coefficients.device)
    codes = coefficients.view(torch.int16).gather(1, positions).int().bitwise_and(3).reshape(-1, TERMS, 8)
    words = codes.bitwise_left_shift(shifts).sum(-1)
    return clear_columns(coefficients, positions), words.bitwise_and(255), words.bitwise_right_shift(8) - 128


class EightTermTailOutput(SubspaceOutput):
    def __init__(self, weight, basis, coefficients, logical_rows, axes, indices, gains):
        super().__init__(weight, basis, coefficients, logical_rows)
        self.register_buffer("directions", axes, persistent=False)
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("correction", gains, persistent=False)

    def forward(self, hidden):
        exact = F.linear(hidden, self.weight)
        shared = F.linear(F.linear(hidden, self.basis), self.coefficients)
        projected = F.linear(hidden, self.directions)
        corrected = shared.float()
        for term in range(TERMS):
            row = projected.index_select(-1, self.indices[:, term]).float()
            corrected.addcmul_(row, self.correction[:, term])
        return torch.cat((exact, corrected.to(shared.dtype)), dim=-1).index_select(-1, self.logical_rows)


@torch.inference_mode()
def restore_eight_term_tail(model, expected_dictionary_sha256):
    embedding, head = model.get_input_embeddings(), model.lm_head
    device = head.basis.device
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        basis = head.basis.detach().cpu()
        decoded, indices, signed = decode_eight(head.coefficients.detach().cpu(), basis)
        axes = dictionary(head.weight.detach().cpu(), basis).to(torch.bfloat16)
        if fingerprint_bfloat(axes) != expected_dictionary_sha256:
            raise ValueError("The CPU dictionary differs from the frozen eight-term encoding")
        amplitudes = coefficient_scale(decoded, basis)[:, None] * signed
    finally:
        torch.set_num_threads(threads)
    coefficients = nn.Parameter(decoded.to(device), requires_grad=head.coefficients.requires_grad)
    model.set_input_embeddings(SubspaceInput(embedding.weight, embedding.basis, coefficients, embedding.logical_rows))
    model.set_output_embeddings(EightTermTailOutput(head.weight, head.basis, coefficients, head.logical_rows, axes.to(device),
                                                   indices.to(device), amplitudes.to(device)))
    return model
