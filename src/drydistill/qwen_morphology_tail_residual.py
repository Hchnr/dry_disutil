"""Decode an optional exact lexical parent from the eighth Qwen residual slot."""

from bisect import bisect_left
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F

from drydistill.qwen_eight_term_tail_residual import decode_eight
from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat
from drydistill.qwen_vocab_subspace import SubspaceInput, SubspaceOutput


PARENT = -128


def parent_rows(tokenizer, logical_rows, exact_count, tail_count):
    """Return four deterministic valid or unavailable parent candidates per near row."""
    def lexeme(token_id):
        word = unicodedata.normalize("NFKC", tokenizer.decode([token_id], skip_special_tokens=False)).strip().casefold()
        return word if word.isalpha() and (len(word) >= 2 or unicodedata.east_asian_width(word[0]) in "WF") else ""

    exact = {}
    representative = [-1] * tail_count
    for token_id, row in enumerate(logical_rows):
        if row < exact_count:
            word = lexeme(token_id)
            if word:
                exact.setdefault(word, row)
        elif representative[row - exact_count] == -1:
            representative[row - exact_count] = token_id
    words = sorted(exact)
    reverse = sorted((w[::-1], w) for w in words)
    reversed_words = [r[0] for r in reverse]

    def sibling(word, minimum):
        choices = []
        for keys, backwards in ((words, False), (reversed_words, True)):
            key = word[::-1] if backwards else word
            i = bisect_left(keys, key)
            for j in range(max(0, i - 4), min(len(keys), i + 5)):
                source = keys[j]
                shared = 0
                for a, b in zip(source, key):
                    if a != b:
                        break
                    shared += 1
                if shared >= minimum:
                    original = reverse[j][1] if backwards else source
                    choices.append((-shared, abs(len(word) - len(original)), exact[original]))
        return min(choices)[2] if choices else -1

    result = []
    for token_id in representative:
        if token_id < 0:
            raise ValueError("Unrepresented near row")
        word = lexeme(token_id)
        if not word:
            result.append((-1, -1, -1, -1))
            continue
        min_length = 1 if unicodedata.east_asian_width(word[0]) in "WF" else 3
        prefix = next((exact[word[:i]] for i in range(len(word) - 1, min_length - 1, -1) if word[:i] in exact), -1)
        suffix = next((exact[word[-i:]] for i in range(len(word) - 1, min_length - 1, -1) if word[-i:] in exact), -1)
        result.append((exact.get(word, -1), prefix, suffix, sibling(word, min_length)))
    return torch.tensor(result, dtype=torch.long)


class MorphologyTailOutput(SubspaceOutput):
    def __init__(self, weight, basis, coefficients, logical_rows, axes, indices, gains):
        super().__init__(weight, basis, coefficients, logical_rows)
        self.register_buffer("directions", axes, persistent=False)
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("correction", gains, persistent=False)

    def forward(self, hidden):
        exact = F.linear(hidden, self.weight)
        shared = F.linear(F.linear(hidden, self.basis), self.coefficients)
        projection = F.linear(hidden, self.directions)
        corrected = shared.float()
        for term in range(7):
            corrected.addcmul_(projection.index_select(-1, self.indices[:, term]).float(), self.correction[:, term])
        remaining = torch.cat((projection, exact), dim=-1).index_select(-1, self.indices[:, -1]).float()
        corrected.addcmul_(remaining, self.correction[:, -1])
        return torch.cat((exact, corrected.to(shared.dtype)), dim=-1).index_select(-1, self.logical_rows)


@torch.inference_mode()
def restore_morphology_tail(model, tokenizer, expected_dictionary_sha256):
    first, head = model.get_input_embeddings(), model.lm_head
    device = head.basis.device
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        basis = head.basis.detach().cpu()
        exact = head.weight.detach().cpu()
        decoded, indices, signed = decode_eight(head.coefficients.detach().cpu(), basis)
        axes = dictionary(exact, basis).to(torch.bfloat16)
        if fingerprint_bfloat(axes) != expected_dictionary_sha256:
            raise ValueError("The frozen morphology recipe recovered a different CPU dictionary")
        scale = coefficient_scale(decoded, basis)
        magnitudes = scale[:, None] * signed
        uses_parent = signed[:, -1] == PARENT
        parents = parent_rows(tokenizer, head.logical_rows.cpu().tolist(), len(exact), len(decoded))
        codes = indices[uses_parent, -1]
        chosen = parents[uses_parent, codes.bitwise_right_shift(6)]
        if (chosen < 0).any():
            raise ValueError("The packed morphology recipe refers to an unavailable lexical parent")
        indices[uses_parent, -1] = len(axes) + chosen
        selected_norm = exact.index_select(0, chosen).float().norm(dim=-1)
        magnitudes[uses_parent, -1] = (codes.bitwise_and(63) - 32) * 8 * scale[uses_parent] / selected_norm.clamp_min(1e-20)
    finally:
        torch.set_num_threads(threads)
    coefficients = nn.Parameter(decoded.to(device), requires_grad=head.coefficients.requires_grad)
    model.set_input_embeddings(SubspaceInput(first.weight, first.basis, coefficients, first.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(head.weight, head.basis, coefficients, head.logical_rows, axes.to(device),
                                                   indices.to(device), magnitudes.to(device)))
    return model
