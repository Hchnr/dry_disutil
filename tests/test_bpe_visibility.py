import json

import pytest
from tokenizers import Tokenizer, decoders, models

from drydistill.bpe_visibility import VisibleBPE


def graph():
    vocab = {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "abc": 5, "[END]": 6}
    base = Tokenizer(models.BPE(vocab, [("a", "b"), ("b", "c"), ("ab", "c"), ("a", "bc")]))
    base.decoder = decoders.ByteLevel()
    base.add_special_tokens(["[END]"])
    return json.loads(base.to_str())


def test_hidden_intermediate_still_builds_the_original_visible_descendant(tmp_path):
    (tmp_path / "merge_graph.json").write_text(json.dumps(graph()))
    (tmp_path / "visibility.json").write_text(json.dumps({"student_to_graph_ids": [0, 1, 2, 4, 5, 6]}))
    visible = VisibleBPE.from_pretrained(tmp_path)
    assert visible.vocab_size == 6
    assert visible.graph_ids("abcab") == [5, 3]
    assert visible.encode("abcab").ids == [4, 0, 1]
    assert visible.decode([4, 0, 1]) == "abcab"


def test_hidden_final_uses_shortest_surviving_derivation():
    visible = VisibleBPE(graph(), [0, 1, 2, 4, 6])
    rows = visible.encode_batch(["abc", "abbc", "abc[END]"], add_special_tokens=False)
    assert [row.ids for row in rows] == [[0, 3], [0, 1, 3], [0, 3, 4]]
    assert visible.decode(rows[-1].ids, skip_special_tokens=False) == "abc[END]"
    assert visible.decode(rows[-1].ids) == "abc"


def test_rejects_a_hidden_base_or_special_token():
    with pytest.raises(ValueError, match="special token"):
        VisibleBPE(graph(), [0, 1, 2])
    with pytest.raises(ValueError, match="no visible derivation"):
        VisibleBPE(graph(), [1, 2, 3, 4, 5, 6])
