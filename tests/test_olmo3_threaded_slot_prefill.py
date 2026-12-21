from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from drydistill.olmo3_threaded_slot_prefill import ThreadedSlotPrefill


class _Bank:
    def __init__(self, device):
        self.decoder = SimpleNamespace(device=device, batch=2)
        self.caller = torch.cuda.current_stream(device)
        self.entries = {2: True}

    def __call__(self, ids, _slot):
        return ids.to(torch.bfloat16)

    def _validate(self, ids, slot):
        assert ids.device == self.decoder.device and 0 <= slot < self.decoder.batch


class _HostEvent:
    def record(self, _stream):
        pass

    def synchronize(self):
        pass


@pytest.fixture(params=("host", "cuda"))
def device(request, monkeypatch):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("Requires a CUDA device")
        return torch.device("cuda", torch.cuda.current_device())

    # Check the handoff, ordering and failure recovery independently of device work.
    stream = object()
    empty = torch.empty
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _HostEvent)
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    return torch.device("cpu")


def test_threaded_prefill_delivers_before_next_submission_finishes(device):
    bank = _Bank(device)
    started, release = Event(), Event()

    def eager(ids, slot):
        assert slot == 0
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("The first completed graph was not delivered independently")
        return ids.to(torch.bfloat16)

    a, b = (torch.tensor([row], device=device) for row in ([1, 3, 2], [3, 7]))
    with ThreadedSlotPrefill(bank, eager, nullcontext) as wave:
        flight = wave([(0, a), (1, b)])
        try:
            slot, token, logits, lane, _ = next(flight)
            assert (slot, token, lane) == (1, 1, 0)
            assert logits.equal(b.to(torch.bfloat16))
            assert started.wait(timeout=2)
        finally:
            release.set()
        assert [(s, t) for s, t, *_ in flight] == [(0, 1)]
        assert wave.counters["graph"] == wave.counters["eager"] == 1


def test_threaded_prefill_propagates_submission_failure_and_resets_wave(device):
    bank = _Bank(device)

    def eager(_ids, _slot):
        raise RuntimeError("Injected dispatch failure")

    with ThreadedSlotPrefill(bank, eager, nullcontext) as wave:
        with pytest.raises(RuntimeError, match="Injected dispatch failure"):
            list(wave([(0, torch.tensor([[1, 2, 3]], device=device))]))
        second = list(wave([(0, torch.tensor([[2, 1]], device=device))]))
        assert len(second) == 1 and second[0][:2] == (0, 0)
