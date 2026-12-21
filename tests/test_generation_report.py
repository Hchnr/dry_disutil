import ast
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from drydistill.generation_report import TEACHERS, approved_decoders, compare, decide, teacher_overlap


def test_approved_decoders_only_differ_in_verify():
    """Recover the original file from the published single-hunk diff without invoking patch."""
    root = Path(__file__).resolve().parents[1]
    audited = (Path(__file__).parent / "fixtures/olmo_decode_shared_yarn.py.txt").read_text()
    lines = (root / "reports/f/decode/verification.diff").read_text().splitlines(keepends=True)
    assert lines[2].startswith("@@") and all(line[0] in " +-" for line in lines[3:])
    before, after = ["".join(s[1:] for s in lines[3:] if s[0] != sign) for sign in "+-"]
    assert audited.count(after) == 1
    original = audited.replace(after, before)

    def without_verifier(source):
        tree = ast.parse(source)
        decoder = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Decoder")
        decoder.body.remove(next(n for n in decoder.body if getattr(n, "name", "") == "verify"))
        return ast.dump(tree)

    assert without_verifier(original) == without_verifier(audited)
    approved = approved_decoders()
    assert set(approved) == {sha256(src.encode()).hexdigest() for src in (original, audited)}
    active = root / "src/drydistill/olmo_decode.py"
    assert sha256(active.read_bytes()).hexdigest() not in approved
    assert len(set(approved.values())) == 1
    # ast.dump formatting changes across Python minor releases.
    if sys.version_info[:2] == (3, 12):
        assert set(approved.values()) == {sha256(without_verifier(audited).encode()).hexdigest()}


def test_gate_requires_strict_improvement_in_both_tasks():
    a, b = TEACHERS
    scores = {
        a: {"gsm_diag": 17, "mbpp_diag": 3},
        b: {"gsm_diag": 10, "mbpp_diag": 7},
        "allocate": {"gsm_diag": 11, "mbpp_diag": 4},
    }
    assert decide({a: 2, b: 3}, scores)["start_m3"]
    assert not decide({a: 1, b: 3}, scores)["start_m3"]
    scores["allocate"]["mbpp_diag"] = 3
    assert not decide({a: 3, b: 3}, scores)["start_m3"]
    with pytest.raises(ValueError):
        decide({a: 2}, scores)


def test_reselect_teacher_on_paired_draws():
    raw = {
        "x": np.array([[1, 0], [0, 1], [1, 1]], dtype=float),
        "y": np.array([[1, 0], [0, 1], [1, 1]], dtype=float),
    }
    rows = compare([*TEACHERS, "mean"], raw, 10_000, 3, ["mean"])
    assert rows[2]["specialty_vs_best"] == 50
    assert rows[2]["specialty_low"] == 0
    assert rows[2]["specialty_high"] == 50
    assert rows[2]["vs_mean_high"] == 0
    assert rows[0]["specialty_low"] < 0
    assert rows[0]["specialty_high"] == 0


def test_best_teacher_is_max_of_means():
    raw = {"x": np.array([[1], [0], [1]]), "y": np.array([[0], [1], [1]])}
    last = compare([*TEACHERS, "teacher_pair"], raw, 50, 0)[-1]
    assert last["x_vs_best"] == last["y_vs_best"] == 0
    assert last["specialty_vs_best"] == 50


def test_identical_resampling_when_adding_controls():
    rng = np.random.default_rng(77)
    raw = {key: rng.integers(2, size=(6, n)) for key, n in [("a", 35), ("b", 131)]}
    names = [*TEACHERS, "mean", "allocate", "task", "ties"]
    core = compare(names[:4], {k: v[:4] for k, v in raw.items()}, 901, 49)
    assert compare(names, raw, 901, 49)[:4] == core


def test_teacher_overlap_distinguishes_shared_and_unique_correct_answers():
    names = ["task", *TEACHERS]  # Task Arithmetic must not overwrite the benchmark name.
    raw = {"task": np.array([[1, 1, 0, 1, 1], [0, 0, 1, 1, 0], [0, 1, 0, 1, 1]])}
    rows = teacher_overlap(names, raw)
    assert [r["group"] for r in rows] == ["neither", "code_only", "math_only", "both"]
    assert [r["items"] for r in rows] == [1, 2, 1, 1]
    assert [r["benchmark"] for r in rows] == ["task"] * 4
    assert [r["task"] for r in rows] == [1, 2, 0, 1]
    assert [sum(r[n] for r in rows) for n in names] == [4, 2, 3]
