"""Independent length-control reporting does not change primary answers."""

import json
import runpy
from pathlib import Path

import pytest

replay_counts = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/length_control.py"))[
    "replay_counts"
]


def test_replay_counts_pair_by_id_and_distinguish_scores_from_text(tmp_path):
    def dump(path, rows):
        path.write_text(
            "".join(json.dumps({"task": k, "id": i, "text": t, "correct": c}) + "\n" for k, i, t, c in rows)
        )

    short, long = tmp_path / "short", tmp_path / "long"
    dump(short, [("m", 1, "a", 0), ("m", 2, "b", 1), ("m", 3, "c", 0), ("c", 1, "pass", 1)])
    dump(long, [("c", 1, " pass", 1), ("m", 3, "d", 1), ("m", 1, "ab", 1), ("m", 2, "bc", 0)])
    assert replay_counts(short, long, "m", "c") == {
        "math_prefix_changed": 1,
        "math_score_changed_with_prefix_change": 1,
        "math_gained_same_prefix": 1,
        "math_lost_same_prefix": 1,
        "code_text_changed": 1,
    }
    dump(long, [])
    with pytest.raises(ValueError, match="unmatched"):
        replay_counts(short, long, "m", "c")
