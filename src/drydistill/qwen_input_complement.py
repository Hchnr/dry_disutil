"""Load and run the manifest-selected Qwen weight-parent input complement."""

import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn.functional import embedding

from .qwen_morphology_tail_residual import MorphologyTailOutput, PARENT, parent_rows
from .qwen_packed_tail_residual import AMPLITUDE_DIVISOR, dictionary
from .qwen_six_term_tail_residual import fingerprint_bfloat
from .qwen_vocab_subspace import SubspaceInput, restore_subspace_vocabulary
from .qwen_weight_parent_tail_residual import bank_fingerprint, decode_weight_parent, weight_parent_rows
from .width_search import load_variable

MANIFEST = "qwen_input_complement.json"
FORMAT = "qwen2-weight-parent-input-complement-v1"
WIDTH, RANK, CAP = 1536, 128, .5


def file_sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checkpoint_manifest(checkpoint):
    path = Path(checkpoint)
    info = json.loads((path / MANIFEST).read_text())
    required = {"config.json", "mapping.json", "model.safetensors", "tokenizer.json", "vocabulary.safetensors"}
    if info["format"] != FORMAT or set(info["tensor_and_mapping_sha256"]) != required:
        raise ValueError("Unsupported Qwen input-complement directory")
    for name, digest in info["tensor_and_mapping_sha256"].items():
        if file_sha256(path / name) != digest:
            raise ValueError(f"Qwen input-complement component changed: {name}")
    return info


class InputComplement(SubspaceInput):
    """Reconstruct only the missing-basis part of the existing row residual."""

    def __init__(self, original, head, projection):
        super().__init__(original.weight, original.basis, original.coefficients, original.logical_rows)
        self.register_buffer("indices", head.indices, persistent=False)
        self.register_buffer("directions", head.directions, persistent=False)
        self.register_buffer("correction", head.correction, persistent=False)
        self.register_buffer("right_projection", projection, persistent=False)

    def supplement(self, native_rows, tail_rows):
        indices = self.indices.index_select(0, tail_rows)
        gain = self.correction.index_select(0, tail_rows)
        axes = embedding(indices[:, :-1], self.directions).float()
        residual = (axes * gain[:, :-1, None]).sum(1)
        boundary = len(self.directions)
        last = indices[:, -1]
        axis = embedding(last.clamp_max(boundary - 1), self.directions)
        exact = embedding((last - boundary).clamp_min(0), self.weight)
        residual = residual + torch.where(last[:, None] < boundary, axis, exact).float() * gain[:, -1, None]
        complement = residual - (residual @ self.right_projection) @ self.basis.float()
        limit = CAP * native_rows.float().norm(dim=-1)
        clip = (limit / complement.norm(dim=-1).clamp_min(1e-20)).clamp_max(1)
        return (native_rows.float() + complement * clip[:, None]).bfloat16()

    def forward(self, ids):
        native = super().forward(ids)
        rows = self.logical_rows[ids.reshape(-1)]
        first_tail = len(self.weight)
        positions = (rows >= first_tail).nonzero().squeeze(1)
        if len(positions):
            view = native.view(-1, WIDTH)
            view.index_copy_(0, positions, self.supplement(view.index_select(0, positions), rows[positions] - first_tail))
        return native

    def prefill(self, ids, host_ids, logical_cpu):
        """Reuse the shaped prefill kernel, still using the exact low-row count."""
        from .qwen_parent_prefill_input import parent_prefill_embeddings

        native = parent_prefill_embeddings(self, ids, host_ids, logical_cpu)
        exact = len(self.weight)
        flat = (token for row in host_ids for token in row)
        near = [(i, logical_cpu[token] - exact) for i, token in enumerate(flat) if logical_cpu[token] >= exact]
        if not near:
            return native
        positions, rows = torch.tensor(near, dtype=torch.long, device=ids.device).T.contiguous()
        view = native.view(-1, WIDTH)
        view.index_copy_(0, positions, self.supplement(view.index_select(0, positions), rows))
        return native


class BatchedInputComplement(nn.Module):
    """Perform fixed B1/B2 reads, matching the actual one-row and two-row GEMM routes."""

    def __init__(self, original):
        from .qwen_parent_residual_input_batch2_kernel import FusedBatchTwoParentInput
        from .qwen_parent_residual_input_kernel import FusedSingleTokenParentInput

        super().__init__()
        self.original = original
        self.single = FusedSingleTokenParentInput(original).eval()
        self.paired = FusedBatchTwoParentInput(original).eval()

    @property
    def weight(self):
        return self.original.weight

    def forward(self, ids):
        batch = ids.size(0)
        if ids.ndim != 2 or ids.size(1) != 1 or batch not in (1, 2) or not ids.is_cuda or self.training:
            return self.original(ids)
        base = (self.single(ids) if batch == 1 else self.paired(ids)).view(batch, WIDTH)
        rows = self.original.logical_rows[ids.flatten()] - len(self.original.weight)
        low = rows >= 0
        safe = rows.clamp_min(0)
        if batch == 1:
            corrected = self.original.supplement(base, safe)
        else:
            # The sparse BF16 reference dispatches the residual matmuls at actual
            # compact width. Keep separate fixed one- and two-row computations.
            pair = self.original.supplement(base, safe)
            pick = (~low[:1]).to(torch.long)
            one = self.original.supplement(base.index_select(0, pick), safe.index_select(0, pick))
            corrected = torch.where(low.all(), pair, one.expand_as(pair))
        return torch.where(low[:, None], corrected, base).view(batch, 1, WIDTH)


@torch.inference_mode()
def attach_input_complement(model):
    original, head = model.get_input_embeddings(), model.get_output_embeddings()
    if (original.weight is not head.weight or original.basis is not head.basis
            or original.coefficients is not head.coefficients or original.basis.shape != (RANK, WIDTH)
            or not isinstance(head, MorphologyTailOutput)):
        raise ValueError("Input complement needs the original dense-exact and rank128 output factors")
    layer = model.model.layers[0]
    basis = original.basis.double()
    gain = layer.input_layernorm.weight.double()
    used = basis.T.contiguous().clone()
    for matrix in (layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight):
        w = matrix.double() * gain
        used += (w.T @ (w @ basis.T)) * (WIDTH / (3 * w.square().sum()))
    projection = torch.linalg.solve(basis @ used, used.T).T.float().contiguous()
    unit = torch.eye(RANK, device=projection.device)
    if not torch.allclose(basis.float() @ projection, unit, atol=2e-6, rtol=2e-6):
        raise ValueError("Could not reproduce the fixed input projection")
    model.set_input_embeddings(InputComplement(original, head, projection))
    return model


@torch.inference_mode()
def decode_parent_factors(model, tokenizer, info):
    """Derive the checked FP32 and BF16 native state from checkpoint tensors alone."""
    original = model.get_input_embeddings()
    device = original.weight.device
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(info["decode_cpu_threads"])
        exact, bf_basis = original.weight.cpu(), original.basis.cpu()
        c, indices, amplitude, parent = decode_weight_parent(original.coefficients.cpu(), bf_basis)
        c32 = c.float()
        b32 = bf_basis.float()
        gram = b32 @ b32.T
        product = c32 @ gram
        scale = (product * c32).sum(-1).clamp_min(1e-20).sqrt() / AMPLITUDE_DIVISOR
        if hashlib.sha256(scale.numpy().tobytes()).hexdigest() != info["scale_sha256"]:
            raise ValueError("The decoded native parent scale differs from the manifest")
        axes = dictionary(exact, bf_basis).bfloat16()
        if fingerprint_bfloat(axes) != info["dictionary_sha256"]:
            raise ValueError("The decoded native parent dictionary differs from the manifest")
        rows = original.logical_rows.cpu().tolist()
        lexical = (amplitude[:, -1] == PARENT) & ~parent
        lexicon = parent_rows(tokenizer, rows, len(exact), len(c))
        bank = weight_parent_rows(tokenizer, rows, exact, bf_basis, c, ~lexical)
        if bank_fingerprint(bank) != info["bank_sha256"]:
            raise ValueError("The decoded native retained-weight parent bank differs from the manifest")
        correction = scale[:, None] * amplitude
        for use, candidates in ((lexical, lexicon), (parent, bank)):
            code = indices[use, -1]
            selected = candidates[use, code.bitwise_right_shift(6)]
            if (selected < 0).any():
                raise ValueError("A decoded residual uses an unavailable exact parent")
            norm = exact.index_select(0, selected).float().norm(dim=-1)
            indices[use, -1] = len(axes) + selected
            correction[use, -1] = (code.bitwise_and(63) - 32) * 8 * scale[use] / norm.clamp_min(1e-20)
    finally:
        torch.set_num_threads(threads)
    coeff = nn.Parameter(c.to(device), requires_grad=False)
    model.set_input_embeddings(SubspaceInput(original.weight, original.basis, coeff, original.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(original.weight, original.basis, coeff, original.logical_rows,
                                                    axes.to(device), indices.to(device), correction.to(device)))
    return model


@torch.inference_mode()
def load_qwen_input_complement(checkpoint, device):
    """Load a normal local sidecar checkpoint without any teacher or staged runtime tensors."""
    path = Path(checkpoint)
    info = checkpoint_manifest(path)
    model = restore_subspace_vocabulary(load_variable(path, device), path)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    attach_input_complement(decode_parent_factors(model, tokenizer, info))
    if sum(p.numel() for p in model.parameters()) != info["parameters"]:
        raise ValueError("The loaded Qwen input-complement checkpoint changed its physical budget")
    return model.eval()
