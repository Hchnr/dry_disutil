"""Load aliases while validating all remaining omitted native RMS gain positions."""

from pathlib import Path
from unittest.mock import patch

import torch

from drydistill import olmo_vocab_tail
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from drydistill.query_compact import CompactProjection
from olmo7b_qk_response_alias import COEFFICIENT_LIMIT, read, restore


def inspect_alias(model, key, mapping):
    prefix, role, name = key.rsplit(".", 2)
    if name != "weight" or role not in ("q_norm", "k_norm"):
        raise ValueError(f"Unexpected alias target: {key}")
    module = model.get_submodule(prefix)
    norm = getattr(module, role)
    projection = getattr(module, role[0] + "_proj")
    if not isinstance(projection, CompactProjection) or norm.weight.dtype != torch.bfloat16:
        raise ValueError(f"Incompatible normalization module: {key}")
    source, target = (mapping[k] for k in ("source", "destination"))
    if (not source or len(source) != len(target) or len(set(target)) != len(target)
            or any(type(i) is not int or not 0 <= i < projection.out_features for i in source + target)):
        raise ValueError(f"Invalid alias indexes: {key}")
    kept = set(projection.keep.tolist())
    if (not kept.issuperset(source) or kept.intersection(target) or projection.energy_slot in target
            or any(a // 128 != b // 128 for a, b in zip(source, target, strict=True))
            or any((b // 128) * 128 + (b % 128 + 64) % 128 not in target for b in target)):
        raise ValueError(f"Aliases must map retained axes to a complete missing plane in the same head: {key}")
    device = norm.weight.device
    src, dst = torch.tensor(source, device=device), torch.tensor(target, device=device)
    coefficient = norm.weight[dst]
    if not torch.isfinite(coefficient).all() or coefficient.abs().max() > COEFFICIENT_LIMIT:
        raise ValueError(f"Invalid BF16 alias coefficient: {key}")
    return norm, src, dst


@torch.no_grad()
def load_response_alias(path, device):
    checkpoint = Path(path)
    aliases = read(checkpoint/"qk_response_aliases.json")
    validate_base = olmo_vocab_tail.validate_compact_gains

    def validate(model, projections):
        # The inherited zero-gain check still covers every unaliased omitted axis.
        prepared = [inspect_alias(model, key, mapping) for key, mapping in aliases.items()]
        stored = [norm.weight[dst].clone() for norm, _, dst in prepared]
        try:
            for norm, _, dst in prepared:
                norm.weight[dst] = 0
            validate_base(model, projections)
        finally:
            for (norm, _, dst), coeff in zip(prepared, stored, strict=True):
                norm.weight[dst] = coeff

    with patch.object(olmo_vocab_tail, "validate_compact_gains", validate):
        model = load_paired_parent_vocab(checkpoint, device)
    for key, mapping in aliases.items():
        restore(*inspect_alias(model, key, mapping))
    return model
