"""Choose exact output parents from the Qwen checkpoint's retained weight coordinates."""

from collections import defaultdict
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

from drydistill.qwen_byte_morphology_tail_residual import byte_pieces, writing_system
from drydistill.qwen_eight_term_tail_residual import decode_eight, encode_eight, encoded_columns
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput, PARENT, parent_rows
from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat
from drydistill.qwen_vocab_subspace import SubspaceInput


BANK_SIZE = 4
QUERY_BLOCK = 128


def weight_parent_rows(tokenizer, logical_rows, exact, basis, coefficients, eligible):
    """Nearest exact rows under same-script retained-subspace cosine, with stable exact-ID ties."""
    size, rank = basis.shape
    if coefficients.size(1) != size or exact.size(1) != rank:
        raise ValueError("Qwen weight-parent search dimension mismatch")
    pieces = byte_pieces(tokenizer, len(logical_rows))
    exact_count = len(exact)
    exact_groups, query_groups = defaultdict(list), defaultdict(list)
    seen_exact, seen_query = set(), set()
    for i, row in enumerate(logical_rows):
        if row < exact_count and row not in seen_exact:
            exact_groups[writing_system(pieces[i])].append(row)
            seen_exact.add(row)
        elif row >= exact_count and row not in seen_query:
            query_groups[writing_system(pieces[i])].append(row - exact_count)
            seen_query.add(row)
    b = basis.float()
    lower = torch.linalg.cholesky(b @ b.T)
    proj = [torch.linalg.solve_triangular(lower, (w.float() @ b.T).T, upper=False).T for w in exact.split(8192)]
    exact_projected = F.normalize(torch.cat(proj), dim=1)
    query_projected = F.normalize(coefficients.float() @ lower, dim=1)
    parents = torch.full((len(coefficients), BANK_SIZE), -1, dtype=torch.long)
    for system, raw_query in query_groups.items():
        qids = torch.tensor(raw_query, dtype=torch.long)
        qids = qids[eligible[qids]]
        kids = torch.tensor(sorted(exact_groups.get(system, ())), dtype=torch.long)
        if not len(qids) or not len(kids):
            continue
        k = exact_projected.index_select(0, kids).T.contiguous()
        for q in qids.split(QUERY_BLOCK):
            similarity = query_projected.index_select(0, q) @ k
            quantized = (similarity * (1 << 20)).round().to(torch.int64)
            # Exact-ID tie-breaking leaves the ordering determined by quantized cosine first.
            ordered = quantized * (exact_count + 1) - kids[None, :]
            selected = ordered.topk(min(BANK_SIZE, len(kids)), dim=1).indices
            parents[q, :selected.size(1)] = kids[selected]
    return parents


def bank_fingerprint(rows):
    return sha256(rows.contiguous().numpy().tobytes()).hexdigest()


def encode_weight_parent(packed, basis, selected, word):
    """Use the reserved seventh amplitude without modifying its decoded axis or amplitude."""
    c, indices, amp = decode_eight(packed, basis)
    indices[selected, -1] = indices[selected, -2]
    amp[selected, -1] = amp[selected, -2]
    indices[selected, -2] = word[selected]
    amp[selected, -2] = PARENT
    return encode_eight(c, encoded_columns(packed, basis), indices, amp)


def decode_weight_parent(packed, basis):
    c, idx, amp = decode_eight(packed, basis)
    changed = amp[:, -2] == PARENT
    word = idx[changed, -2].clone()
    idx[changed, -2] = idx[changed, -1]
    amp[changed, -2] = amp[changed, -1]
    idx[changed, -1] = word
    amp[changed, -1] = PARENT
    return c, idx, amp, changed


@torch.inference_mode()
def restore_weight_parent_tail(model, tokenizer, expected_dictionary, expected_bank):
    first, head = model.get_input_embeddings(), model.lm_head
    device = head.weight.device
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        exact, basis = head.weight.detach().cpu(), head.basis.detach().cpu()
        c, idx, amp, new = decode_weight_parent(head.coefficients.detach().cpu(), basis)
        axes = dictionary(exact, basis).to(torch.bfloat16)
        if fingerprint_bfloat(axes) != expected_dictionary:
            raise ValueError("The CPU dictionary differs from the frozen weight-parent one")
        logical_rows = head.logical_rows.cpu().tolist()
        old = (amp[:, -1] == PARENT) & ~new
        lexical = parent_rows(tokenizer, logical_rows, len(exact), len(c))
        bank = weight_parent_rows(tokenizer, logical_rows, exact, basis, c, ~old)
        if bank_fingerprint(bank) != expected_bank:
            raise ValueError("The CPU retained-coordinate bank differs from its frozen hash")
        scale = coefficient_scale(c, basis)
        gain = scale[:, None] * amp
        for selected, parents in ((old, lexical), (new, bank)):
            code = idx[selected, -1]
            targets = parents[selected, code.bitwise_right_shift(6)]
            if (targets < 0).any():
                raise ValueError("A packed weight or lexical parent refers to an unavailable candidate")
            norm = exact.index_select(0, targets).float().norm(dim=-1)
            idx[selected, -1] = len(axes) + targets
            gain[selected, -1] = (code.bitwise_and(63) - 32) * 8 * scale[selected] / norm.clamp_min(1e-20)
    finally:
        torch.set_num_threads(previous_threads)
    coefficients = nn.Parameter(c.to(device), requires_grad=head.coefficients.requires_grad)
    model.set_input_embeddings(SubspaceInput(first.weight, first.basis, coefficients, first.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(head.weight, head.basis, coefficients, head.logical_rows,
                                                    axes.to(device), idx.to(device), gain.to(device)))
    return model
