import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo3_ffn_position_marginals import choose_masks
from olmo_bpe_weight_trim import compare, cut_leaves, remapped_tokenizer


def test_first_position_protection_changes_channels_with_identical_widths():
    body = torch.arange(1, 65, dtype=torch.float32)
    first = body.clone()
    first[0] = 100_000
    masks = choose_masks([body, body], [first, first], 16)
    assert sum(layer["cut"] for layer in masks) == 32
    for layer in masks:
        saved = layer["removed"]
        assert len(saved["first_body"]) == len(saved["body"]) == layer["cut"]
        assert 0 in saved["body"] and 0 not in saved["first_body"]
        assert layer["first_risk"]["first_body"] < layer["first_risk"]["body"]


def test_bpe_removal_keeps_live_dependencies_and_protected_ids():
    model = {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "aba": 3, "abab": 4, "bb": 5, "[END]": 6},
             "merges": [["a", "b"], ["ab", "a"], ["ab", "ab"], ["b", "b"]]}
    scores = {"ab": -4, "aba": -2, "abab": -3, "bb": -1}
    gone, retained = cut_leaves(model, {"[END]"}, 0, 3, scores)
    assert gone == ["abab", "aba", "ab"]
    assert retained == [["b", "b"]]
    tokenizer = {"model": model, "padding": None, "truncation": None, "post_processor": None,
                 "added_tokens": [{"id": 6, "content": "[END]"}]}
    token_cfg = {"added_tokens_decoder": {"6": {"content": "[END]"}}}
    model_cfg = {"tie_word_embeddings": False, "eos_token_id": 6, "pad_token_id": 6, "vocab_size": 7}
    actual, config, meta, ids = remapped_tokenizer(tokenizer, model_cfg, token_cfg, gone, retained)
    assert ids == [0, 1, 5, 6]
    assert actual["model"]["vocab"] == {"a": 0, "b": 1, "bb": 2, "[END]": 3}
    assert actual["added_tokens"][0]["id"] == config["eos_token_id"] == config["pad_token_id"] == 3
    assert config["vocab_size"] == 4 and meta["added_tokens_decoder"] == {"3": {"content": "[END]"}}


def test_byte_likelihood_comparison_ignores_differences_in_token_count():
    current = [{"id": "a", "bytes": 8, "tokens": 5, "nll": 8.0}]
    teacher = [{"id": "a", "bytes": 8, "tokens": 3, "nll": 4.0}]
    bpb, delta, low, high = compare(current, teacher)
    assert 1.44 < bpb < 1.45
    assert delta == low == high == 100
