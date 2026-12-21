from types import SimpleNamespace

import pytest
import torch

from scripts.ifeval_layer_branch_graft import (
    SUFFIXES,
    bracket_scalar,
    displacement,
    fill_bf16_boundary,
    tensor_keys,
)


def test_branch_keys_include_matching_norms_and_partition_the_layer():
    prefix = "model.layers.8."
    source = SimpleNamespace(keys=[prefix + suffix for branch in SUFFIXES.values() for suffix in branch])
    groups = tensor_keys(source, [8])
    assert prefix + "self_attn.q_norm.weight" in groups["attention"]
    assert prefix + "post_attention_layernorm.weight" in groups["attention"]
    assert prefix + "post_feedforward_layernorm.weight" in groups["ffn"]
    assert not set(groups["attention"]) & set(groups["ffn"])
    with_extra_key = SimpleNamespace(keys=source.keys + [prefix + "unexpected.weight"])
    with pytest.raises(ValueError, match="partition"):
        tensor_keys(with_extra_key, [8])


def test_scalar_matches_the_physical_bf16_displacement_across_tensors():
    reference = torch.ones(3)
    teacher = torch.tensor([1.0625, 0.9375, 1.125], dtype=torch.bfloat16)
    values = {"all": (reference, teacher, teacher.float() - reference)}
    target = displacement(values, 0.5)
    assert bracket_scalar(values, target, displacement(values, 1.0), 20) == (0.5, 0.5, target, target)


def test_sparse_midpoint_selection_realizes_a_displacement_between_bf16_plateaus():
    reference = torch.ones(32)
    teacher = torch.full((32,), 1.0078125, dtype=torch.bfloat16)
    change = teacher.float() - reference
    values = {"all": (reference, teacher, change)}
    full = displacement(values, 1.0)
    desired = full / 2
    lo, hi, energy_lo, energy_hi = bracket_scalar(values, desired, full, 20)
    assert energy_lo == 0 and energy_hi == full
    weighted, count, upper = fill_bf16_boundary(reference, teacher, change, (lo, hi), 0.5, seed=2)
    assert count == 32 and upper == 16
    assert float((weighted.float() - reference).square().sum()) == desired
