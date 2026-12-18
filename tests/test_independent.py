import hashlib
import json

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from drydistill import independent as experiment
from drydistill import stats


def tiny_model(activation="gelu_new"):
    torch.manual_seed(101)
    config = GPTNeoXConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=2,
        vocab_size=64,
        max_position_embeddings=128,
        hidden_act=activation,
        use_parallel_residual=True,
    )
    return GPTNeoXForCausalLM(config).eval()


@torch.inference_mode()
def test_grouped_qkv_and_parallel_residuals():
    model = tiny_model()
    layer = model.gpt_neox.layers[0]
    weights = experiment.projections(layer, 2)
    assert set(weights) == {"q", "k", "v", "o", "up", "down"}
    original = layer.attention.query_key_value.weight
    for i, name in enumerate("qkv"):
        assert torch.equal(
            weights[name], torch.cat([original[8 * i : 8 * i + 8], original[24 + 8 * i : 32 + 8 * i]])
        )
    ids = torch.randint(64, (3, 24))
    captured = experiment.capture(model, ids)
    c = captured[0]
    assert torch.equal(c["ffn"], layer.post_attention_layernorm(c["residual"]))
    assert torch.equal(c["ffn_out"], layer.mlp.dense_4h_to_h(c["hidden"]))
    assert torch.equal(c["attn_norm"], layer.input_layernorm(c["residual"]))
    control = experiment.repeat_control(model, ids, 123)
    assert control["repeat_rel"] == 0
    assert control["permutation_rel"] < 1e-5
    assert control["permutation_top1"] == 1
    assert torch.equal(experiment.capture(model, ids)[0]["hidden"], c["hidden"])
    summary = stats.changes_by_group(
        [c, c], {"example": [0, 1, 2]}, 2, "cpu", np.random.default_rng(123), 10, None, [layer, layer]
    )
    assert summary["example"]["ffn"]["shared_a_raw"] == 0
    assert summary["example"]["hidden"]["channel_corr"] > 0.9999


@pytest.mark.parametrize("activation", ["gelu", "gelu_new"])
@torch.inference_mode()
def test_gelu_gaussian_moments_with_bias(activation):
    layer = tiny_model(activation).gpt_neox.layers[0]
    up = layer.mlp.dense_h_to_4h
    ln = layer.post_attention_layernorm
    up.weight.mul_(5)
    up.bias.normal_(std=0.2)
    ln.weight.uniform_(0.7, 1.3)
    ln.bias.normal_(std=0.12)
    # Include a constant channel to exercise the zero-direction case.
    up.weight[0].zero_()
    expected = experiment.prediction(layer, seed=4, order=24)
    x = torch.randn(30000, up.in_features)
    x = (x - x.mean(dim=1, keepdim=True)) * (up.in_features / (up.in_features - 1)) ** 0.5
    y = layer.mlp.act(up(x * ln.weight + ln.bias))
    covariance = y.T @ y / len(y)
    assert stats.relerr(expected["k"], covariance.diag()) < 0.025
    assert stats.relerr(expected["ij"], covariance[expected["i"], expected["j"]]) < 0.025
    assert not torch.any(expected["i"] == expected["j"])


def test_probe_guardrails(tmp_path, monkeypatch):
    tokens = Tokenizer(models.WordLevel(vocab={str(i): i for i in range(6)}))
    tokens.pre_tokenizer = pre_tokenizers.Whitespace()
    registry = {}
    for pair, names in experiment.PAIRS.items():
        for index, name in enumerate(names, 1):
            path = tmp_path / name
            path.mkdir()
            (path / "pytorch_model.bin").write_bytes(name.encode())
            monkeypatch.setitem(experiment.FINAL_SHA256, name, hashlib.sha256(name.encode()).hexdigest())
            repo = "EleutherAI/" + name.replace("pythia-", "pythia-160m-")
            registry[name] = [repo, "revision"]
            (path / "config.json").write_text("{}")
            (path / "special_tokens_map.json").write_text("{}")
            (path / "source.json").write_text(json.dumps({"repo": repo, "revision": "revision"}))
            if pair == "weight":
                ckpt = {"step": 143000, "trajectory": f"corrected-weight-seed{index}"}
                (path / "checkpoint-manifest.json").write_text(json.dumps(ckpt))
            tokens.save(str(path / "tokenizer.json"))
    catalog = tmp_path / "models.json"
    catalog.write_text(json.dumps(registry))
    probes = tmp_path / "probes.jsonl"
    probes.write_text(
        "".join(
            json.dumps({"id": str(i), "domain": domain, "split": split, "text": f"{i} 0 1"}) + "\n"
            for i, (domain, split) in enumerate(
                (d, s) for d in ("general", "code", "math") for s in ("discovery", "replication")
            )
        )
    )
    digest = hashlib.sha256(probes.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({probes.name: digest}))
    cfg = {"probes": str(probes), "documents_per_split": 1, "length": 3}
    ids, groups, info = experiment.read_inputs(cfg, tmp_path, catalog)
    assert ids.shape == (6, 3) and len(groups) == 6 and info["positions"] == 18
    with pytest.raises(ValueError, match="short probes"):
        experiment.read_inputs(dict(cfg, length=4), tmp_path, catalog)
    original = tmp_path / experiment.PAIRS["weight"][0] / "source.json"
    original.write_text(original.read_text().replace("-corrected", ""))
    with pytest.raises(ValueError, match="unverified model"):
        experiment.read_inputs(cfg, tmp_path, catalog)


@torch.inference_mode()
def test_local_model_load(tmp_path):
    model = tiny_model()
    model.save_pretrained(tmp_path)
    loaded = experiment.load_model(tmp_path)
    ids = torch.randint(64, (2, 12))
    torch.testing.assert_close(loaded(ids).logits, model(ids).logits)


def test_permutation_reference_ignores_constant_channels():
    torch.manual_seed(4)
    x = torch.randn(8, 128, 72)
    x[..., 0] = 0
    result = experiment.permutation_reference(x, x, 22, repeats=63)
    assert result["active_pairs"] == 71
    assert result["shuffle_upper_tail"] == 1 / 64
    assert result["shuffle_q025"] < 0 < result["shuffle_q975"]
    assert result == experiment.permutation_reference(x, x, 22, repeats=63)


def test_full_tiny_export(tmp_path, monkeypatch):
    import csv

    cfg = {
        "seed": 7,
        "bootstrap": 10,
        "relative_fp32_mlp_tolerance": 1e-5,
        "quadrature": 8,
        "svd": {"q": 16, "niter": 2, "energy_rank": 16},
    }
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps(cfg))
    monkeypatch.setattr(
        experiment,
        "read_inputs",
        lambda _: (torch.randint(64, (4, 24)), {"code_discovery": [0, 1], "code_replication": [2, 3]}, {}),
    )
    monkeypatch.setattr(experiment, "load_model", lambda _: tiny_model())
    previous = torch.get_num_threads()
    try:
        experiment.run("cpu", tmp_path / "raw", tmp_path / "reports", config)
    finally:
        torch.set_num_threads(previous)
    expected = {"activations": 8, "weights": 28, "predictions": 16, "summary": 4}
    for label, count in expected.items():
        with (tmp_path / "reports" / f"pythia_{label}.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == count
        if label == "summary":
            assert float(rows[0]["gelu_corr"]) > 0.9999 and float(rows[0]["own_relative"]) == 0
