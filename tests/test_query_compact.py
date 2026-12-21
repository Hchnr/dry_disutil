import json
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import Olmo3Config, Olmo3ForCausalLM
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

from drydistill.compact_projection_pair_graph import CompactQKPairGraphs
from drydistill.query_compact import CompactProjection, CompactQuery, export, query_mask, query_weights
from drydistill.width_search import load_variable


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@torch.inference_mode()
def test_paired_qk_replay_uses_each_layers_device_and_caller_stream():
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    layers, test_inputs = [], []
    for device in devices:
        q = CompactProjection(16, 8, [0, 1, 4, 5], rank=2, device=device, diagonal=True)
        k = CompactProjection(16, 6, [0, 1, 4, 5], rank=1, device=device)
        generator = torch.Generator(device=device).manual_seed(131)
        for module in (q, k):
            module.weight.copy_(torch.randn(module.weight.shape, device=device, generator=generator))
        layers.append(SimpleNamespace(self_attn=SimpleNamespace(q_proj=q, k_proj=k)))
        test_inputs.append([torch.randn((2, length, 16), device=device, generator=generator) for length in (1, 3)])
    model = SimpleNamespace(device=devices[0], training=False, model=SimpleNamespace(layers=layers))

    def outputs():
        return [projection(hidden).view(torch.uint8).clone()
                for layer, inputs in zip(layers, test_inputs, strict=True)
                for hidden in inputs for projection in (layer.self_attn.q_proj, layer.self_attn.k_proj)]

    with torch.cuda.device(devices[0]):
        native = outputs()
        graphs = CompactQKPairGraphs(model, batch=2)
        with graphs.active():
            optimized = outputs()
        assert graphs.replays == len(layers)
        assert all(a.equal(b) for a, b in zip(native, optimized, strict=True))
        assert all(a.equal(b) for a, b in zip(native, outputs(), strict=True))
        with (torch.cuda.stream(torch.cuda.Stream(device=devices[1])),
              pytest.raises(ValueError, match="stream"), graphs.active()):
            pass


def test_energy_coordinate_recovers_dense_rms_when_dropped_rows_have_rank_one():
    weight = torch.tensor([[0.6, 1.4], [3.0, -2.0], [6.0, -4.0], [-0.7, 0.2]])
    gain = torch.tensor([1.1, 0.0, 0.0, 0.8])
    remove = gain == 0
    x = torch.randn(3, 7, 2, generator=torch.Generator().manual_seed(131))
    net = CompactQuery(2, 4, [0, 3], rank=1)
    norm = Olmo3RMSNorm(4)
    with torch.no_grad():
        compact, gains, _ = query_weights(weight, gain, remove, rank=1, seed=3)
        net.weight.copy_(compact)
        norm.weight.copy_(gains)
    full = F.linear(x, weight)
    query = net(x)
    assert sum(p.numel() for p in net.parameters()) == 6
    torch.testing.assert_close(query.square().sum(-1), full.square().sum(-1))
    torch.testing.assert_close(norm(query), norm(full))


def test_magnitude_control_matches_gain_mask_budget():
    weight = torch.diag(torch.tensor([1.0, 4.0, 0.5, 3.0]))
    gain = torch.tensor([1.0, 0.0, 0.0, 1.0])
    by_gain, _ = query_mask(weight, gain, "gain", 1e-6, 0.01)
    magnitude, _ = query_mask(weight, gain, "magnitude", 1e-6, 0.01)
    assert by_gain.tolist() == [False, True, True, False]
    assert magnitude.tolist() == [True, False, True, False]


def test_diagonal_rms_sketch_recovers_energy_on_each_input_axis():
    weight = torch.tensor([[0.6, 1.4], [3.0, -2.0], [-0.1, 7.0], [-0.7, 0.2]])
    gain = torch.tensor([1.1, 0.0, 0.0, 0.8])
    compact, gains, _ = query_weights(weight, gain, gain == 0, rank=1, seed=3, diagonal=True)
    net = CompactQuery(2, 4, [0, 3], rank=1, diagonal=True)
    norm = Olmo3RMSNorm(4)
    with torch.no_grad():
        net.weight.copy_(compact)
        norm.weight.copy_(gains)
    axes = torch.eye(2)
    torch.testing.assert_close(norm(net(axes)), norm(F.linear(axes, weight)))


def test_compact_olmo_strictly_reloads_for_prefill_and_cached_inference(tmp_path):
    cfg = Olmo3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        layer_types=["full_attention"],
        attention_bias=False,
        tie_word_embeddings=False,
    )
    teacher = Olmo3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for parameter in teacher.parameters():
            parameter.data = parameter.data.to(torch.bfloat16)
    state = teacher.state_dict()
    prefix = "model.layers.0.self_attn."
    keep = [i for i in range(16) if i not in (1, 3, 5)]
    state[prefix + "q_proj.weight"][1::2][:3] = 0
    state[prefix + "q_norm.weight"][1::2][:3] = 0
    cfg.compact_query = [{"keep": keep, "rank": 0}]
    cfg.save_pretrained(tmp_path)
    state[prefix + "q_proj.weight"] = state[prefix + "q_proj.weight"][keep].contiguous()
    save_file(state, tmp_path / "model.safetensors")
    student = load_variable(tmp_path, "cpu")
    assert student.model.rotary_emb.inv_freq.dtype == torch.float32
    torch.testing.assert_close(student.model.rotary_emb.inv_freq, teacher.model.rotary_emb.inv_freq)
    assert sum(p.numel() for p in student.parameters()) == sum(p.numel() for p in teacher.parameters()) - 48
    tokens = torch.tensor([[1, 12, 9, 6]])
    with torch.inference_mode():
        original = teacher(tokens, use_cache=True)
        compact = student(tokens, use_cache=True)
        torch.testing.assert_close(original.logits, compact.logits)
        next_token = torch.tensor([[7]])
        original = teacher(next_token, past_key_values=original.past_key_values, use_cache=True)
        compact = student(next_token, past_key_values=compact.past_key_values, use_cache=True)
        torch.testing.assert_close(original.logits, compact.logits)


@pytest.mark.parametrize(("names", "ffn_width"), [("k", 32), ("qk", 24)])
def test_export_olmo_key_with_gqa_preserves_prefill_decode_and_cache_shape(tmp_path, names, ffn_width):
    source, output = tmp_path / "source", tmp_path / "student"
    cfg = Olmo3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
        layer_types=["full_attention"],
        attention_bias=False,
        tie_word_embeddings=False,
    )
    teacher = Olmo3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for param in teacher.parameters():
            param.data = param.to(torch.bfloat16)
    state = teacher.state_dict()
    attention = "model.layers.0.self_attn."
    removed = {"q": [1, 3, 5], "k": [1, 3]}
    for name, rows in removed.items():
        state[f"{attention}{name}_proj.weight"][rows] = 0
        state[f"{attention}{name}_norm.weight"][rows] = 0
    state[attention + "k_norm.weight"][3] = 8e-6
    if ffn_width < cfg.intermediate_size:
        cfg.intermediate_sizes = [ffn_width]
        mlp = "model.layers.0.mlp."
        for name in ("gate_proj", "up_proj"):
            state[f"{mlp}{name}.weight"][ffn_width:] = 0
            state[f"{mlp}{name}.weight"] = state[f"{mlp}{name}.weight"][:ffn_width].contiguous()
        state[mlp + "down_proj.weight"][:, ffn_width:] = 0
        state[mlp + "down_proj.weight"] = state[mlp + "down_proj.weight"][:, :ffn_width].contiguous()
    cfg.save_pretrained(source)
    save_file(state, source / "model.safetensors")

    export(Namespace(
        source=source, output=output, device="cpu", projections=list(names), method="guarded",
        rank=1, rms_repair="sketch", seed=17, gain=1e-6, norm=0.01, key_gain=1e-5, key_norm=None,
    ))
    mapping = json.loads((output / "mapping.json").read_text())
    assert mapping["projections"]["k"]["gain_threshold"] == 1e-5
    assert mapping["projections"]["k"]["layers"][0]["removed"] == 2
    student = load_variable(output, "cpu")
    attn = student.model.layers[0].self_attn
    assert isinstance(attn.k_proj, CompactProjection)
    assert attn.k_proj.out_features == 8
    assert isinstance(attn.q_proj, CompactProjection) == ("q" in names)
    assert student.model.layers[0].mlp.gate_proj.out_features == ffn_width
    saved = sum((len(removed[name]) - 1) * cfg.hidden_size for name in names)
    assert sum(p.numel() for p in student.parameters()) == mapping["original_parameters"] - saved
    torch.testing.assert_close(student.model.rotary_emb.inv_freq, teacher.model.rotary_emb.inv_freq)
    tokens = torch.tensor([[1, 12, 9, 6]])
    with torch.inference_mode():
        hidden = teacher.model.embed_tokens(tokens)
        keys = attn.k_norm(attn.k_proj(hidden))
        assert keys.shape == (1, 4, 8)
        assert torch.count_nonzero(keys[..., removed["k"]]) == 0
        reference, result = teacher(tokens, use_cache=True), student(tokens, use_cache=True)
        torch.testing.assert_close(reference.logits, result.logits)
        original_keys = reference.past_key_values.layers[0].keys
        compact_keys = result.past_key_values.layers[0].keys
        assert compact_keys.shape == original_keys.shape == (1, 1, 4, 8)
        torch.testing.assert_close(compact_keys, original_keys)
        next_token = torch.tensor([[7]])
        reference = teacher(next_token, past_key_values=reference.past_key_values, use_cache=True)
        result = student(next_token, past_key_values=result.past_key_values, use_cache=True)
        torch.testing.assert_close(reference.logits, result.logits)

    data = load_file(output / "model.safetensors")
    data[attention + "k_norm.weight"][1] = 1.0
    save_file(data, output / "model.safetensors")
    with pytest.raises(ValueError, match="Discarded k coordinates need zero RMS gain"):
        load_variable(output, "cpu")
