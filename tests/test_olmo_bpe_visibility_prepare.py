import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers.pre_tokenizers import ByteLevel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_olmo_bpe_visibility import (
    merge_index,
    non_ascii_byte_ids,
    protected_ids,
    removal_summary,
    select_hidden,
    slice_weights,
    write_student,
)


def test_ascii_protection_uses_bytelevel_surfaces_instead_of_unicode_codepoints():
    byte_level = ByteLevel(add_prefix_space=False, use_regex=False)
    surfaces = [byte_level.pre_tokenize_str(text)[0][0]
                for text in ("plain", " space", "\n\t", "é", "中", "plainé", " ")]
    surfaces.append("中")
    assert surfaces[1].startswith("Ġ") and surfaces[2] == "Ċĉ"
    graph = {"decoder": {"type": "ByteLevel"},
             "model": {"vocab": {surface: i for i, surface in enumerate(surfaces)}}}
    assert non_ascii_byte_ids(graph) == {3, 4, 5, 7}


def test_hide_internal_output_without_deleting_a_rule():
    graph = {
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "aa": 3, "aba": 4, "abb": 5, "bb": 6},
                  "merges": [["a", "a"], ["a", "b"], ["ab", "a"], ["a", "bb"], ["ab", "b"], ["b", "b"]]},
        "added_tokens": [{"id": 4, "content": "aba"}],
    }
    before = json.dumps(graph)
    ranks, dependencies = merge_index(graph["model"])
    protected = protected_ids(graph, {}, {"eos_token_id": 5}, {"suppress_tokens": [6]})
    scores = [-10., -10., -3., -10., -9., -8., -7.]
    removed, candidates = select_hidden(ranks, scores, protected, first_rank=1, count=1)
    assert ranks[5] == 3 and protected == {4, 5, 6}
    assert removed == [2] and candidates == 1
    assert json.dumps(graph) == before

    stats = removal_summary(removed, [6], dependencies, scores)
    assert stats["shared_removed_ids"] == 0
    assert stats["flexible"]["original_internal_outputs"] == 1
    assert stats["flexible"]["hidden_outputs_used_directly_by_visible_merge"] == 1

    unequal = removal_summary(removed, [2, 6], dependencies, scores)
    assert unequal["flexible_removed_count"] == 1 and unequal["leaf_removed_count"] == 2
    assert unequal["shared_removed_ids"] == 1 and unequal["leaf_only_removed_ids"] == 1


def test_export_keeps_original_graph_bytes_and_exact_tensor_rows(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    graph_contents = b'{\n  "model": {}, "keep_original_bytes": true\n}\n'
    (source / "tokenizer.json").write_bytes(graph_contents)
    target = tmp_path / "student"
    state = {
        "model.embed_tokens.weight": torch.arange(12).reshape(4, 3).to(torch.bfloat16),
        "lm_head.weight": torch.arange(20, 32).reshape(4, 3).to(torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.randn(5, 3),
        "model.norm.weight": torch.randn(3),
    }
    save_file(state, source / "model.safetensors")
    config = {"vocab_size": 4, "hidden_size": 3, "tie_word_embeddings": False, "eos_token_id": 3}
    generation = {"forced_eos_token_id": [3], "forced_decoder_ids": [[1, 3]], "suppress_tokens": [2]}
    resized, original_parameters = slice_weights(state, config, [0, 2, 3], expected_parameters=36)
    assert original_parameters == 42
    digest = write_student(
        resized, source, target, config, generation, [0, 2, 3], [1], {}, time.perf_counter()
    )
    assert {p.name for p in target.iterdir()} == {
        "config.json", "generation_config.json", "model.safetensors", "merge_graph.json",
        "visibility.json", "mapping.json",
    }
    assert (target / "merge_graph.json").read_bytes() == graph_contents
    assert json.loads((target / "visibility.json").read_text()) == {"student_to_graph_ids": [0, 2, 3]}
    assert json.loads((target / "config.json").read_text()) == {**config, "vocab_size": 3, "eos_token_id": 2}
    assert json.loads((target / "generation_config.json").read_text()) == {
        "forced_eos_token_id": [2], "forced_decoder_ids": [[1, 2]], "suppress_tokens": [1]
    }
    mapping = json.loads((target / "mapping.json").read_text())
    assert mapping["model_sha256"] == digest
    assert mapping["student_to_teacher_ids"] == [0, 2, 3] and mapping["removed_teacher_ids"] == [1]
    assert mapping["weight_slice_audit"] == {
        "checked_descriptors": 4, "body_tensor_slices": 2, "vocabulary_rows_per_matrix": 3
    }
    actual = load_file(target / "model.safetensors")
    assert torch.equal(actual["model.embed_tokens.weight"], state["model.embed_tokens.weight"][[0, 2, 3]])
    assert torch.equal(actual["lm_head.weight"], state["lm_head.weight"][[0, 2, 3]])
    assert torch.equal(actual["model.layers.0.mlp.up_proj.weight"], state["model.layers.0.mlp.up_proj.weight"])
