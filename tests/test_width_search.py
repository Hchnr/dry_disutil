import itertools
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from drydistill.width_search import (
    candidate_masks,
    load_variable,
    optimal_widths,
    predictor,
    predictor_suffix,
    refine_widths,
    save_layer_inputs,
    widths_for_batch,
)


def test_exact_budget_allocation_can_cross_nonmonotone_costs():
    options = [(4, 6, 8), (2, 6, 8), (4, 6)]
    costs = [(1.1, 0.8, 0.0), (0.4, 0.1, 0.08), (0.2, 0.05)]
    dictionaries = [dict(zip(w, c, strict=True)) for w, c in zip(options, costs, strict=True)]
    vectors = [v for v in itertools.product(*options) if sum(v) == 18]
    expected = min((sum(d[x] for d, x in zip(dictionaries, v, strict=True)), v) for v in vectors)
    assert optimal_widths(options, costs, 18) == list(expected[1])
    with pytest.raises(ValueError, match="Unreachable"):
        optimal_widths(options, costs, 17)


def test_refinement_accepts_only_improved_joint_fixed_budget_vectors():
    scores = {(2, 2): 1.0, (3, 1): 0.4, (1, 3): 2.0}
    widths, history, work = refine_widths([2, 2], [1, 2, 3], 3, lambda w: scores.get(tuple(w), 0.2))
    assert widths == [3, 1]
    assert [record["kl"] for record in history] == [1.0, 0.4]
    assert all(sum(record["widths"]) == 4 for record in history)
    assert work > len(history)


def test_each_width_exports_all_document_mask_independently_of_last_fold():
    documents = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 5.0, 4.0]],
            [[0.0, 0.0, 0.0], [0.0, 4.0, 3.0]],
            [[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    down = torch.eye(3, dtype=documents.dtype)
    for width in [1, 2, 3]:
        deployment, folds = candidate_masks(documents, down, width)
        assert 0 in deployment
        if width < 3:
            assert 0 not in folds[-1]
        expected = torch.tensor([0, 1, 2])[:width]
        torch.testing.assert_close(deployment, expected)
        pooled, replicas = candidate_masks(documents, down, width, pooled=True)
        torch.testing.assert_close(pooled, deployment)
        torch.testing.assert_close(replicas, deployment.expand(3, -1))


@torch.inference_mode()
def test_suffix_replay_under_mask_matches_full_forward():
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    net = Qwen2ForCausalLM(cfg).eval()
    ids = torch.tensor([[1, 3, 7], [2, 6, 8]])
    indices = torch.tensor([0, 2])
    cache = []
    with save_layer_inputs(net, cache):
        predictor(net, ids, indices)
    masks = {1: torch.stack([torch.arange(12), torch.arange(12, 24)])}
    with widths_for_batch(net, masks):
        full = predictor(net, ids, indices)
        suffix = predictor_suffix(net, cache, 1, indices)
    torch.testing.assert_close(full, suffix, atol=0, rtol=0)


@torch.inference_mode()
def test_variable_width_checkpoint_independent_load(tmp_path):
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    net = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.data = parameter.data.to(torch.bfloat16)
    widths = [12, 20]
    torch.manual_seed(20261218)
    for layer, width in zip(net.model.layers, widths, strict=True):
        layer.mlp.gate_proj = torch.nn.Linear(16, width, bias=False, dtype=torch.bfloat16)
        layer.mlp.up_proj = torch.nn.Linear(16, width, bias=False, dtype=torch.bfloat16)
        layer.mlp.down_proj = torch.nn.Linear(width, 16, bias=False, dtype=torch.bfloat16)
    data = cfg.to_dict() | {"intermediate_sizes": widths}
    (tmp_path / "config.json").write_text(json.dumps(data))
    state = {k: v for k, v in net.state_dict().items() if k != "lm_head.weight"}
    save_file(state, tmp_path / "model.safetensors")
    tokens = torch.tensor([[1, 3, 7, 9]])
    restored = load_variable(tmp_path, "cpu")
    assert restored.model.rotary_emb.inv_freq.dtype == torch.float32
    torch.testing.assert_close(restored.model.rotary_emb.inv_freq, net.model.rotary_emb.inv_freq)
    output = restored(tokens, use_cache=True)
    torch.testing.assert_close(output.logits, net(tokens, use_cache=False).logits)
    assert [layer.mlp.down_proj.in_features for layer in restored.model.layers] == widths
    assert restored.lm_head.weight is restored.get_input_embeddings().weight
    next_token = torch.tensor([[12]])
    incremental = restored(next_token, use_cache=True, past_key_values=output.past_key_values).logits
    full = restored(torch.cat((tokens, next_token), dim=1), use_cache=False).logits[:, -1:]
    torch.testing.assert_close(incremental, full, atol=0.002, rtol=0.01)
