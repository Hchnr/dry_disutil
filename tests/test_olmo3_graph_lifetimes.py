from contextlib import contextmanager, nullcontext
from gc import collect
from types import SimpleNamespace
from weakref import ref

import pytest
import torch
from transformers import Olmo3Config, Olmo3ForCausalLM

from drydistill import olmo3_slot_prefill_pool as shared
from drydistill.olmo3_b1_rolling_delivery import RollingOlmo3Request


class _Stream:
    def wait_stream(self, other):
        pass


class _ProjectionScope:
    def __init__(self, active_buffers):
        self.active_buffers = active_buffers
        self.scratch = torch.empty(1)

    @contextmanager
    def active(self):
        self.active_buffers.append(ref(self.scratch))
        try:
            yield
        finally:
            self.active_buffers.pop()


@pytest.fixture
def capture_on_cpu(monkeypatch):
    active_buffers = []
    caller = _Stream()
    empty = torch.empty

    class Graph:
        def replay(self):
            # A recorded kernel address does not own its source tensor.
            assert all(buffer() is not None for buffer in self.buffers), "captured scratch was released"

        def pool(self):
            return self.pool_id

    @contextmanager
    def graph_capture(graph, *, stream, pool=None):
        graph.buffers = tuple(active_buffers)
        graph.pool_id = pool
        yield

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", graph_capture)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (1, 2))
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    return active_buffers


@pytest.fixture
def model():
    config = Olmo3Config(
        vocab_size=16, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, layer_types=["full_attention"],
        sliding_window=12, max_position_embeddings=32, eos_token_id=15,
    )
    config._attn_implementation = "sdpa"
    return Olmo3ForCausalLM(config).to(dtype=torch.bfloat16).eval()


@pytest.mark.parametrize("attached", [True, False])
def test_rolling_request_keeps_capture_only_decode_scratch_until_teardown(capture_on_cpu, model, attached):
    ids = torch.tensor([[1, 2, 3]])

    def build():
        scope = _ProjectionScope(capture_on_cpu)
        request = RollingOlmo3Request(model, ids, 3, nullcontext, model.get_input_embeddings(),
                                     scope.active, attached=attached)
        return request, ref(scope.scratch)

    request, scratch = build()
    collect()
    assert request.decode_graph.buffers == (scratch,)
    with torch.inference_mode():
        request.replay(request.prefill(ids), ids[:, -1:], None)
    del request
    collect()
    assert scratch() is None


def test_shared_prefill_pool_keeps_both_captures_and_their_scratch_alive(capture_on_cpu, model, monkeypatch):
    class Publish:
        def __getitem__(self, _grid):
            def publish(source, output, slot, _width, _block):
                output[int(slot[0])].copy_(source[0])
            return publish

    def update(layer, keys, values, *args):
        layer.cumulative_length = keys.shape[-2]
        return keys, values

    monkeypatch.setattr(shared, "_publish_logits", Publish())
    monkeypatch.setattr(shared._GraphSlotPrefillLayer, "update", update)
    decoder = SimpleNamespace(device=model.device, model=model, batch=2, capacity=12, packed=False,
                              states=[SimpleNamespace(capacity=12)])
    examples = {n: torch.arange(n)[None] for n in (3, 5)}

    def build():
        runtime = _ProjectionScope(capture_on_cpu)
        scope = runtime.active

        def fallback(ids, slot):
            with scope():
                return model(ids, logits_to_keep=1).logits[:, -1]

        return shared.SlotPrefillGraphPool(decoder, examples, scope, fallback), ref(runtime.scratch)

    bank, scratch = build()
    collect()
    assert {entry.graph.pool() for entry in bank.entries.values()} == {bank.pool}
    assert all(entry.graph.buffers == (scratch,) for entry in bank.entries.values())
    graph_refs = [ref(entry.graph) for entry in bank.entries.values()]
    staged_refs = [ref(tensor) for entry in bank.entries.values() for tensor in (entry.tokens, entry.positions)]
    for n, slot in ((3, 1), (5, 0), (3, 0)):
        assert bank(examples[n], slot).shape == (1, model.config.vocab_size)
    assert bank(torch.arange(4)[None], 0).shape == (1, model.config.vocab_size)
    assert all(graph() is not None for graph in graph_refs)
    assert all(tensor() is not None for tensor in staged_refs)
    del bank
    collect()
    assert all(graph() is None for graph in graph_refs)
    assert all(tensor() is None for tensor in staged_refs)
    assert scratch() is None
