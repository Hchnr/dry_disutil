"""Regression tests for M2-F and M3, on CPU with no remote checkpoints."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from drydistill.fusion import FFN, PairScores, allocate, double_width, materialize, score_pairs
from drydistill.fusion_baselines import actmat_delta, merge_tensor, ties_delta, trim_plan, tsv_delta
from drydistill.fusion_export import build, METHODS


def random_ffn(m=14, d=7):
    return FFN(*(torch.randn(shape, dtype=torch.float64) * 0.4 for shape in [(m, d), (m, d), (d, m)]))


def output(ffn, x):
    gate, up, down = ffn
    return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T


def test_sign_flip_and_gate_flip_are_different():
    def unit(i):
        return torch.tensor([[float(i)]], dtype=torch.float64)

    a = FFN(unit(1), unit(1), unit(1))
    b = FFN(unit(1), unit(-1), unit(-1))
    c = FFN(unit(-1), unit(-1), unit(1))
    p = score_pairs(a, b, order=32)
    assert p.coefficient.item() == pytest.approx(-1)
    assert p.one.item() == pytest.approx(0)
    x = torch.linspace(-2.0, 2.0, 61).double()[:, None]
    torch.testing.assert_close(output(materialize(a, b, p, allocate(p)), x), output(a, x))
    assert score_pairs(a, c, order=32).coefficient.item() == pytest.approx(0.260360120, abs=1e-7)


def test_zero_dead_and_reciprocal_scaling():
    torch.manual_seed(101)
    a = random_ffn()
    scale = torch.linspace(-1e-4, 3.0, len(a.up), dtype=a.up.dtype)
    b = FFN(a.gate.clone(), a.up * scale[:, None], a.down / scale)
    a.up[0] = 0.0
    b.gate[1] = 0.0
    b.up[2] = 0.0
    a.gate[2] = 0.0
    b.down[:, 3] = 0.0
    p = score_pairs(a, b)
    x = torch.randn((13, 7), dtype=a.up.dtype)
    assert not p.keep_a[0] and p.keep_a[1]
    torch.testing.assert_close(output(double_width(a, b), x), (output(a, x) + output(b, x)) * 0.5)
    torch.testing.assert_close(
        output(materialize(a, b, p, allocate(p)), x), output(double_width(a, b), x), atol=1e-10, rtol=1e-10
    )
    with pytest.raises(ValueError):
        allocate(p, len(a.up) + 1)
    with pytest.raises(ValueError):
        materialize(a, b, p, torch.full_like(p.one, -1))


@pytest.mark.parametrize("width", [3, 7, 11, 13])
def test_assignment_matches_brute_force_greedy(width):
    rng = np.random.default_rng(3)
    for _ in range(10):
        zero = torch.from_numpy(rng.random(13))
        one = torch.from_numpy(rng.random(13)) * zero
        p = PairScores(zero, one, zero > 0, one, one)
        result = allocate(p, width)
        expected = torch.ones_like(result)
        expected[(zero - one).argsort()[: len(result) - width]] = 0
        while True:
            eligible = torch.where(expected == 1)[0].tolist()
            valid = [(float(one[i] + one[j] - zero[j]), i, j) for i in eligible for j in eligible if i != j]
            if not valid:
                break
            gain, i, j = max(valid)
            if gain <= 0:
                break
            expected[i], expected[j] = 2, 0
        assert torch.equal(result, expected)
        assert int(result.sum()) == width
        random = allocate(p, width, random_seed=41)
        assert torch.equal(random.sort().values, result.sort().values)
        assert torch.equal(random, allocate(p, width, random_seed=41))


def test_empirical_single_pair_error():
    torch.manual_seed(74)
    a, b = random_ffn(m=1, d=4), random_ffn(m=1, d=4)
    p = score_pairs(a, b, order=32)
    x = torch.randn(150000, 4, dtype=torch.float64)
    y = output(double_width(a, b), x)
    z = output(materialize(a, b, p, torch.ones(1, dtype=torch.int8)), x)
    assert y.square().sum(1).mean().item() == pytest.approx(p.zero.item(), rel=0.035)
    assert (y - z).square().sum(1).mean().item() == pytest.approx(p.one.item(), rel=0.035)


def test_global_ties_threshold_and_sign_election():
    d = torch.tensor([0.0, 0.25, -0.25, 1.0, -1.0, 1.0, 1.000001, 1.000002, -1.0, 3.0])
    plan = trim_plan(lambda: iter(d.split(3)), keep=0.5)
    mask = torch.cat([plan.mask(chunk) for chunk in d.split(4)])
    assert mask.tolist() == [False, False, False, True, True, False, True, True, False, True]
    assert plan.ties == 0 and plan.selected == 5
    a = torch.tensor([2.0, -3.0, 2.0, 7.0, 0.0, -1.0])
    b = torch.tensor([1.0, 1.0, -2.0, 0.0, 3.0, -3.0])
    trim = tuple(trim_plan(lambda: iter([t]), keep=1.0) for t in (a, b))
    torch.testing.assert_close(ties_delta(a, b, trim), torch.tensor([1.5, -3.0, 0.0, 7.0, 3.0, -2.0]))
    with pytest.raises(ValueError, match="non-finite"):
        trim_plan(lambda: iter([torch.tensor([np.nan])]))


@pytest.mark.parametrize("shape", [(4, 7), (9, 6), (8, 8)])
def test_full_matrix_baselines(shape):
    torch.manual_seed(53)
    a, b, base = [torch.randn(shape, dtype=torch.double) for _ in range(3)]
    assert torch.allclose(merge_tensor("task", "w", a, b, base), a + b - base, atol=1e-6)
    assert torch.allclose(merge_tensor("tsv", "lm_head.weight", a, b, base), (a + b) / 2, atol=1e-6)
    assert torch.allclose(merge_tensor("actmat", "norm", a[0], b[0], base[0]), (a[0] + b[0]) / 2, atol=1e-6)
    ca, cb = a.T @ a, b.T @ b
    expected = (a @ ca + b @ cb) @ torch.linalg.pinv(ca + cb)
    torch.testing.assert_close(actmat_delta(a, b), expected)
    u, s, v = torch.linalg.svd(torch.stack([a, b]), full_matrices=False)
    r = min(shape) // 2

    def ortho(x):
        U, _, V = torch.linalg.svd(x, full_matrices=False)
        return U @ V

    left = ortho(torch.cat((u[0, :, :r], u[1, :, :r]), 1))
    right = ortho(torch.cat((v[0, :r], v[1, :r]), 0))
    torch.testing.assert_close(tsv_delta(a, b), (left * s[:, :r].flatten()) @ right)


def tiny_sources(path: Path, sharded=False):
    from transformers import Olmo3Config, Olmo3ForCausalLM

    torch.manual_seed(101)
    model = Olmo3ForCausalLM(
        Olmo3Config(
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=44,
            intermediate_size=24,
            num_hidden_layers=2,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=1,
        )
    )
    cfg = {
        "seed": 17,
        "quadrature_order": 8,
        "eps": 1e-12,
        "joint_width": 20,
        "ties_keep": 0.2,
        "results": str(path / "results"),
        "output": str(path / "artifacts"),
        "scratch": str(path / "scratch"),
    }
    original = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for name in ["base", "math", "code"]:
        folder = path / name
        cfg[name] = str(folder)
        model.load_state_dict(original)
        if name != "base":
            with torch.no_grad():
                for w in model.parameters():
                    w.add_(torch.randn_like(w) * 0.002)
        model.save_pretrained(folder, max_shard_size="5KB" if sharded else "2GB")
        (folder / "tokenizer.json").write_text("{}")
    return cfg


def test_all_exports_reload_and_forward(tmp_path):
    from transformers import AutoModelForCausalLM

    cfg = tiny_sources(tmp_path, sharded=True)
    build(cfg, sorted(METHODS), torch.device("cpu"))
    ref = AutoModelForCausalLM.from_pretrained(cfg["math"], local_files_only=True)
    original = ref.num_parameters()
    for name in sorted(METHODS):
        path = Path(cfg["output"]) / name
        student = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
        rec = json.loads((path / "fusion.json").read_text())
        width = 48 if name == "double" else (20 if name.startswith("small_") else 24)
        assert student.config.intermediate_size == width
        assert student.num_parameters() == rec["total_parameters"] == original + 2 * 3 * 16 * (width - 24)
        assert rec["total_size"] == 4 * rec["total_parameters"]
        assert rec["sample_tokens"] == 0
        with torch.no_grad():
            y = student(torch.tensor([[1, 2, 3, 4, 5, 1]])).logits
        assert y.shape == (1, 6, 44) and y.isfinite().all()
    assert not (Path(cfg["output"]) / "allocate").is_symlink()


def test_mismatch_is_rejected(tmp_path):
    cfg = tiny_sources(tmp_path)
    (Path(cfg["code"]) / "tokenizer.json").write_text('{"unexpected":"change"}')
    with pytest.raises(ValueError, match="tokenizer"):
        build(cfg, ["mean"], torch.device("cpu"))


def test_probe_targets_reproduce_double_teacher(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from drydistill.fusion_probe import run
    from drydistill.fusion_report import summarize

    cfg = tiny_sources(tmp_path)
    tok = Tokenizer(models.WordLevel({"example": 0, "probe": 1, "X": 2}, unk_token="X"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    for name in ("math", "code"):
        tok.save(str(Path(cfg[name]) / "tokenizer.json"))
    cfg["scratch"] = None
    data = tmp_path / "probes.jsonl"
    data.write_text(json.dumps(dict(id="a", domain="code", split="discovery", text="example probe")) + "\n")
    methods = ["mean", "math_ffn", "code_ffn", "double", "pair", "allocate", "random"]
    build(cfg, methods, torch.device("cpu"))
    run(cfg, methods, torch.device("cpu"), data, length=2)
    m = json.loads((Path(cfg["results"]) / "double_probe.json").read_text())
    assert m["aggregate"]["all"]["pre_double"] < 1e-6
    assert m["aggregate"]["all"]["post_double"] < 1e-6
    assert m["aggregate"]["all"]["post_teacher_mean"] > 1e-6
    assert m["teacher_input_tokens_each"] == 2
    assert m["diagnostic_only"]
    report = summarize(cfg, check_hash=True)
    assert report["models"]["allocate"]["allocation"]["width"] == 48
    assert report["relative_l2"]["all"]["double"]["post_double"] < 1e-6
    assert report["relative_l2"]["all"]["allocate"]["allocate_minus_method_post_double"]["ci95"] == [0.0, 0.0]
    import csv
    import subprocess
    import sys
    from xml.etree import ElementTree

    dest = tmp_path / "rendered"
    script = Path(__file__).resolve().parents[1] / "scripts" / "fusion_tables.py"
    subprocess.run([sys.executable, str(script), "--root", cfg["results"], "--output", str(dest)], check=True)
    with (dest / "local.csv").open() as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    assert set(rows) == set(methods)
    assert float(rows["double"]["post_double"]) < 1e-6
    assert int(rows["allocate"]["width"]) == 24 and int(rows["allocate"]["assigned_slots_total"]) == 48
    with (dest / "layers.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 2 * len(methods)
    assert ElementTree.parse(dest / "local.svg").getroot().tag.endswith("svg")
    (Path(cfg["output"]) / "pair" / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum failed"):
        summarize(cfg, check_hash=True)


def test_optional_alignment_recovers_disguised_channels():
    from drydistill.fusion import align_by_weight

    torch.manual_seed(901)
    a = random_ffn(43, 13)
    p = torch.randperm(43)
    scale = (torch.rand(43).double() - 0.5) * 2
    b = FFN(a.gate[p], a.up[p] * scale[:, None], a.down[:, p] / scale)
    aligned, order = align_by_weight(a, b, block=7)
    assert torch.equal(p[order], torch.arange(43))
    x = torch.randn((17, 13), dtype=a.gate.dtype)
    s = score_pairs(a, aligned)
    torch.testing.assert_close(output(materialize(a, aligned, s, allocate(s)), x), output(a, x))


def test_reserved_base_ids_are_reported_but_ordinary_mismatches_fail(tmp_path):
    cfg = tiny_sources(tmp_path)
    base, expert = Path(cfg["base"]), Path(cfg["math"])
    vocab = {str(i): i for i in range(43)}
    for path in (base, expert):
        (path / "merges.txt").write_text("merges")
    (base / "tokenizer.json").write_text('{"version":"base"}')
    (base / "vocab.json").write_text(json.dumps({**vocab, "<|extra_id_1|>": 43}))
    (expert / "vocab.json").write_text(json.dumps({**vocab, "<|user|>": 43}))
    build(cfg, ["task"], torch.device("cpu"))
    source = json.loads((Path(cfg["results"]) / "task.json").read_text())["sources"]["base"]
    assert source["renamed_reserved_tokens"] == {"43": {"base": "<|extra_id_1|>", "expert": "<|user|>"}}
    (base / "vocab.json").write_text(json.dumps({**vocab, "normal": 43}))
    with pytest.raises(ValueError, match="non-reserved base token"):
        build(cfg, ["task"], torch.device("cpu"))


def test_export_resume_rejects_changed_local_weights(tmp_path):
    cfg = tiny_sources(tmp_path)
    build(cfg, ["mean"], torch.device("cpu"))
    build(cfg, ["mean"], torch.device("cpu"))
    source = Path(cfg["math"]) / "model.safetensors"
    with source.open("rb+") as stream:
        stream.seek(-1, 2)
        last = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([last ^ 1]))
    with pytest.raises(ValueError, match="different experiment"):
        build(cfg, ["mean"], torch.device("cpu"))
