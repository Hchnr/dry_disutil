from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    ("full", "cached", "fast", "accept"),
    [
        ([0.8, 0], [1, 0], [1.04, 0], True),  # stock cache explains the discrepancy
        ([0.95, 0], [1, 0], [1.04, 0], False),  # stock change below threshold
        ([0.8, 0], [1, 0], [1.08, 0], False),  # cached step remains inaccurate
        ([0.8, 0], [1, 0.99], [0.99, 1], False),  # cached top-1 disagreement
    ],
)
def test_cached_reference_requires_all_conditions(full, cached, fast, accept):
    from drydistill.olmo_decode import Decoder

    def model(ids, *, use_cache, logits_to_keep, past_key_values=None):
        row = cached if past_key_values else full if ids.shape[1] == 3 else [1, 0]
        return SimpleNamespace(logits=torch.tensor([[row]]), past_key_values=use_cache)

    decoder = object.__new__(Decoder)
    decoder.device = "cpu"
    decoder.model = model
    decoder.layer_rope = False
    decoder.slots = torch.tensor([0])
    decoder.prefill = lambda *_: torch.tensor([[1.0, 0.0]])
    decoder.forward = lambda *_: torch.tensor([fast])
    if accept:
        check = decoder.verify([1, 2])
        assert max(check["relative_logits"]) < 0.06
        assert check["stock_cached_vs_full"] >= 0.06
    else:
        with pytest.raises(ValueError, match="Decode verification failed"):
            decoder.verify([1, 2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Flash Attention GPU")
@torch.inference_mode()
def test_graph_decode():
    pytest.importorskip("flash_attn")
    from transformers import Olmo3Config, Olmo3ForCausalLM

    from drydistill.olmo_decode import Decoder

    torch.manual_seed(20261217)
    cfg = Olmo3Config(
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        hidden_size=256,
        vocab_size=384,
        max_position_embeddings=512,
        intermediate_size=320,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=256,
        pad_token_id=0,
    )
    m = Olmo3ForCausalLM(cfg).eval().to("cuda", dtype=torch.bfloat16)
    d = Decoder(m, batch=4, context=128)
    prompts = [[1, 2], [7, 3, 19, 53], [30, 10, 8]]
    assert max(d.verify(prompts[1])["relative_logits"]) < 0.05
    d.prefill(prompts, [0, 2, 3])
    tokens = d.step([10, 0, 11, 12], [2, 0, 4, 3])
    for ix, seq, new in zip([0, 2, 3], prompts, [10, 11, 12]):
        expected = m(torch.tensor([seq + [new]], device="cuda"), use_cache=False).logits[0, -1].float()
        assert expected.max() - expected[tokens[ix]] < 0.05

    class Tok:
        def decode(self, x, **kw):
            return ",".join(map(str, x))

    jobs = [({"id": j}, prompts[j % 3], 2 + j % 5) for j in range(13)]
    out = list(d.generate(jobs, [], Tok(), lambda *_: False))
    assert len(out) == len(jobs)
    for row, raw, n, reason in out:
        assert reason == "length" and n == 2 + row["id"] % 5
        seq = prompts[row["id"] % 3].copy()
        for tok in map(int, raw.split(",")):
            expected = m(torch.tensor([seq], device="cuda"), use_cache=False).logits[0, -1].float()
            assert expected.max() - expected[tok] < 0.05
            seq.append(tok)
