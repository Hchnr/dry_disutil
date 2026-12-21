"""Optional Qwen tail readout with row corrections packed in existing coefficient bits."""

import torch
from torch import nn
from torch.nn import functional as F

from drydistill.qwen_vocab_subspace import SubspaceInput, SubspaceOutput


AXES = 256
TERMS = 4
BITS_PER_CARRIER = 2
CARRIERS = 32
AMPLITUDE_DIVISOR = 256


def carriers(basis):
    return basis.float().square().sum(1).argsort(stable=True)[:CARRIERS]


def dictionary(exact, basis):
    b = basis.float()
    d = b.size(1)
    orthogonal = torch.eye(d, device=b.device) - b.T @ torch.linalg.solve(b @ b.T, b)
    covariance = torch.zeros((d, d), device=b.device, dtype=torch.float32)
    for rows in exact.split(8192):
        x = rows.float() @ orthogonal
        covariance.addmm_(x.T, x)
    _, axes = torch.linalg.eigh((covariance + covariance.T) * .5)
    selected = (axes[:, -AXES:].flip(-1).T @ orthogonal).contiguous()
    selected = F.normalize(selected, dim=1)
    indices = selected.abs().argmax(dim=1, keepdim=True)
    return (selected * selected.gather(1, indices).sign()).contiguous()


def coefficient_scale(decoded, basis):
    c, b = decoded.float(), basis.float()
    norm = ((c @ (b @ b.T)) * c).sum(-1).clamp_min(1e-20).sqrt()
    return norm / AMPLITUDE_DIVISOR


def cleared(coefficients, basis):
    chosen = carriers(basis)
    decoded_bits = coefficients.view(torch.int16).clone()
    decoded_bits[:, chosen] = decoded_bits[:, chosen].bitwise_and(-4)
    return decoded_bits.view(torch.bfloat16)


def pack(decoded, basis, indices, signed_amplitudes):
    chosen = carriers(basis)
    words = indices.int().bitwise_or((signed_amplitudes.int() + 128).bitwise_left_shift(8))
    shift = torch.arange(0, 16, BITS_PER_CARRIER, device=words.device)
    payload = words[:, :, None].bitwise_right_shift(shift).bitwise_and(3).reshape(-1, CARRIERS)
    bits = decoded.view(torch.int16).clone()
    bits[:, chosen] = bits[:, chosen].bitwise_or(payload.to(torch.int16))
    return bits.view(torch.bfloat16)


def unpack(coefficients, basis):
    selected = carriers(basis)
    bits = coefficients.view(torch.int16)
    chunks = bits[:, selected].int().bitwise_and(3).reshape(-1, TERMS, 16 // BITS_PER_CARRIER)
    shift = torch.arange(0, 16, BITS_PER_CARRIER, device=bits.device)
    words = chunks.bitwise_left_shift(shift).sum(2)
    indices = words.bitwise_and(255)
    signs = words.bitwise_right_shift(8) - 128
    return cleared(coefficients, basis), indices, signs


class PackedTailOutput(SubspaceOutput):
    def __init__(self, weight, basis, coefficients, logical_rows, directions, indices, correction):
        super().__init__(weight, basis, coefficients, logical_rows)
        self.register_buffer("directions", directions, persistent=False)
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("correction", correction, persistent=False)

    def forward(self, hidden):
        exact = F.linear(hidden, self.weight)
        low = F.linear(F.linear(hidden, self.basis), self.coefficients)
        projections = F.linear(hidden, self.directions)
        correction = low.float()
        for term in range(TERMS):
            values = projections.index_select(-1, self.indices[:, term]).float()
            correction.addcmul_(values, self.correction[:, term])
        return torch.cat((exact, correction.to(low.dtype)), dim=-1).index_select(-1, self.logical_rows)


@torch.inference_mode()
def restore_packed_tail(model):
    embedding, head = model.get_input_embeddings(), model.lm_head
    decoded, indices, signed = unpack(head.coefficients, head.basis)
    quantized = nn.Parameter(decoded, requires_grad=head.coefficients.requires_grad)
    axes = dictionary(head.weight, head.basis).to(head.basis.dtype)
    correction = coefficient_scale(decoded, head.basis)[:, None] * signed
    model.set_input_embeddings(SubspaceInput(embedding.weight, embedding.basis, quantized, embedding.logical_rows))
    model.set_output_embeddings(PackedTailOutput(head.weight, head.basis, quantized, head.logical_rows, axes, indices, correction))
    return model
