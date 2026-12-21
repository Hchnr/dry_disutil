import json

import pytest

from scripts.ifeval_run import OLMO_7B_PARAMETERS, dataset_split, final_response, merged_checkpoint, sha


def test_split_is_order_independent_and_holdout_excludes_every_diagnostic_key(tmp_path):
    source = tmp_path / "examples.jsonl"
    rows = [{"key": x} for x in range(541)]

    def choose(sequence):
        source.write_text("".join(json.dumps(row) + "\n" for row in sequence))
        return dataset_split(
            {
                "path": source,
                "sha256": sha(source),
                "rows": 541,
                "diagnostic_size": 128,
                "split_key": "ifeval-diagnostic-20261218",
            }
        )[1]

    a, b = choose(rows), choose(reversed(rows))
    assert a["diagnostic"] == b["diagnostic"]
    assert a["holdout"] == b["holdout"]
    diagnostic = set(a["diagnostic"])
    holdout = set(a["holdout"])
    assert len(diagnostic) == 128 and len(holdout) == 413
    assert diagnostic.isdisjoint(holdout) and diagnostic | holdout == set(range(541))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("notes</think>\n\nAnswer", ("Answer", True)),
        ("still reasoning", ("", False)),
        ("notes</think>\n  leading spaces preserved", ("  leading spaces preserved", True)),
    ],
)
def test_score_uses_only_completed_final_response(raw, expected):
    assert final_response(raw, "</think>") == expected


def test_direct_mode_accepts_a_direct_answer_and_strips_generated_thinking():
    assert final_response("Direct answer.", "</think>", direct=True) == ("Direct answer.", False)
    assert final_response("<think> unfinished", "</think>", direct=True) == ("", False)
    assert final_response("<think>reasoning</think>\nAnswer.", "</think>", direct=True) == ("Answer.", True)


def test_fusion_checkpoint_rejects_wrong_size_or_changed_shards(tmp_path):
    tokenizer = tmp_path / "tokenizer.json"
    shard = tmp_path / "model.safetensors"
    manifest = tmp_path / "fusion.json"
    shard.write_bytes(b"test fixture pretending to be one shard")
    tokenizer.write_bytes(b"test tokenizer bytes")
    record = {
        "method": "mean",
        "total_parameters": OLMO_7B_PARAMETERS,
        "shards": {shard.name: sha(shard)},
        "extra_files": {tokenizer.name: sha(tokenizer)},
        "sources": {"left": {"revision": "source-one"}, "right": {"revision": "source-two"}},
    }
    manifest.write_text(json.dumps(record))
    _, identity = merged_checkpoint(tmp_path, sha(tokenizer))
    assert identity["teachers"] == {"left": "source-one", "right": "source-two"}
    shard.write_bytes(b"corrupt shard")
    with pytest.raises(ValueError, match="expected SHA256"):
        merged_checkpoint(tmp_path, sha(tokenizer))
    record["total_parameters"] -= 1
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="same size"):
        merged_checkpoint(tmp_path, sha(tokenizer))
