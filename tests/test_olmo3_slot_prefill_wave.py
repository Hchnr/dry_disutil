from types import SimpleNamespace

import pytest
import torch

from drydistill.olmo3_slot_prefill_priority import SerialSlotPrefill
from drydistill.olmo3_slot_prefill_wave import SlotPrefillWave, partition_lengths


def test_partition_prefill_lengths_is_deterministic_and_balances_prompt_tokens():
    assert partition_lengths([2, 4, 6, 8], 2) == {8: 0, 6: 1, 4: 1, 2: 0}


def test_shortest_admitted_slot_is_published_before_the_next_prefill():
    calls = []

    def bank(ids, slot):
        calls.append(slot)
        return torch.tensor([[0, ids.shape[1]]])

    priority = SerialSlotPrefill(bank, short_first=True)
    jobs = [(2, torch.empty((1, 9))), (1, torch.empty((1, 3))), (0, torch.empty((1, 6)))]
    responses = iter(priority(jobs))
    assert next(responses)[:2] == (1, 1)
    assert calls == [1]
    assert [result[0] for result in responses] == [0, 2]
    assert calls == [1, 0, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA streams and events")
def test_async_prefill_wave_delivers_actual_host_tokens_for_disjoint_slots():
    device = torch.device("cuda", torch.cuda.current_device())
    decoder = SimpleNamespace(device=device, batch=4)
    assignment = {5: 0, 9: 1}

    class Bank:
        def __init__(self, lengths):
            self.decoder = decoder
            self.caller = torch.cuda.Stream(device=device)
            self.entries = dict.fromkeys(lengths)
            self.output = torch.empty((decoder.batch, 16), device=device, dtype=torch.bfloat16)

        def __call__(self, ids, slot):
            assert torch.cuda.current_stream(device) == self.caller
            out = self.output[slot:slot + 1]
            out.zero_()
            out.scatter_(1, ids[:, -1:], 1)
            return out

    banks = [Bank([5]), Bank([9])]
    wave = SlotPrefillWave(banks, assignment)
    jobs = [(2, torch.full((1, 9), 7, device=device)), (1, torch.full((1, 5), 3, device=device)),
            (3, torch.full((1, 11), 8, device=device))]
    collected = {slot: (token, out, lane) for slot, token, out, lane, _ in wave(jobs)}
    assert set(collected) == {1, 2, 3}
    for slot, ids in jobs:
        token, out, lane = collected[slot]
        assert token == out.argmax(-1).item() == ids[0, -1].item()
        assert lane == {1: 0, 2: 1, 3: 0}[slot]
    with pytest.raises(ValueError, match="distinct free slots"):
        list(wave([jobs[0], jobs[0]]))
