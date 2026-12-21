from types import SimpleNamespace

import pytest
import torch

from drydistill.qwen_compact_value_decode_graph import CompactValueDecodeGraphs
from drydistill.qwen_gqa_value import CompactBiasedValues
from drydistill.value_compact import CompactOutput


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph capture")
def test_compact_value_and_output_graph_match_native_for_both_buffers():
    options = {"device": "cuda", "dtype": torch.bfloat16}
    v = CompactBiasedValues(16, [3, 2], 4, **options).to("cuda")
    o = CompactOutput(16, [3, 3, 2, 2], 4, **options).to("cuda")
    attention = SimpleNamespace(v_proj=v, o_proj=o, head_dim=4)
    model = SimpleNamespace(training=False, config=SimpleNamespace(hidden_size=16, num_attention_heads=4),
                            model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)]))
    short = torch.randn((2, 1, 16), **options)
    changed = torch.randn((2, 1, 16), **options)
    long = torch.randn((2, 3, 16), **options)
    with torch.inference_mode():
        pairs = [(v(x), o(x)) for x in (short, changed, long)]
        graph = CompactValueDecodeGraphs(model, 2)
        with graph.active():
            with pytest.raises(ValueError):
                with graph.active():
                    pass
            for x, (expected_v, expected_o) in zip((short, changed, long), pairs, strict=True):
                assert v(x).view(torch.int16).equal(expected_v.view(torch.int16))
                assert o(x).view(torch.int16).equal(expected_o.view(torch.int16))
        assert graph.calls == 4
        assert v(short).view(torch.int16).equal(pairs[0][0].view(torch.int16))
