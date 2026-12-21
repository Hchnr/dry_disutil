"""Deliver ready prefill tokens from independent CUDA streams before the decode barrier."""

from time import perf_counter, sleep

import torch


def partition_lengths(lengths, lanes):
    """Assign known lengths to persistent lanes by their total prompt tokens."""
    loads = [0] * lanes
    assignment = {}
    for length in sorted(lengths, reverse=True):
        lane = min(range(lanes), key=loads.__getitem__)
        assignment[length] = lane
        loads[lane] += length
    return assignment


class SlotPrefillWave:
    """Queue a fixed set of free slots and expose each actual host token when ready.

    Each lane must own its graph-private, projection and output scratch. Only
    weights and disjoint rows of the decode arena may be shared between lanes.
    The consumer drains the iterator before running any decode step.
    """

    def __init__(self, banks, assignment):
        self.banks = tuple(banks)
        self.assignment = assignment
        self.decoder = d = self.banks[0].decoder
        self.caller = torch.cuda.current_stream(d.device)
        streams = {bank.caller for bank in self.banks}
        if (len(streams) != len(self.banks) or self.caller in streams
                or any(bank.decoder is not d for bank in self.banks)
                or any(set(bank.entries) != {n for n, i in assignment.items() if i == lane}
                       for lane, bank in enumerate(self.banks))):
            raise ValueError("Each lane requires its own stream, graph lengths and the same decode arena")
        self.host_tokens = torch.empty(d.batch, dtype=torch.long, pin_memory=True)
        self.events = tuple(torch.cuda.Event() for _ in range(d.batch))
        self.running = False

    def __call__(self, jobs):
        slots = [slot for slot, _ in jobs]
        if (self.running or len(slots) != len(set(slots)) or any(not 0 <= s < self.decoder.batch for s in slots)
                or torch.cuda.current_stream(self.decoder.device) != self.caller):
            raise ValueError("A prefill wave requires distinct free slots and its original decode stream")
        self.running = True
        loads = [0] * len(self.banks)
        launched = []
        pending = []
        try:
            # FIFO selected the requests. Independently admitted prefills may
            # now publish in an order that reduces waiting for short prompts.
            for slot, ids in sorted(jobs, key=lambda job: job[1].shape[1]):
                n = ids.shape[1]
                lane = self.assignment.get(n)
                if lane is None:
                    lane = min(range(len(self.banks)), key=loads.__getitem__)
                bank = self.banks[lane]
                if lane not in launched:
                    bank.caller.wait_stream(self.caller)
                    launched.append(lane)
                with torch.cuda.stream(bank.caller):
                    logits = bank(ids, slot)
                    self.host_tokens[slot:slot + 1].copy_(logits.argmax(-1), non_blocking=True)
                    self.events[slot].record(bank.caller)
                loads[lane] += n
                pending.append((slot, logits, lane))

            while pending:
                left = []
                for slot, logits, lane in pending:
                    if self.events[slot].query():
                        yield slot, self.host_tokens[slot].item(), logits, lane, perf_counter()
                    else:
                        left.append((slot, logits, lane))
                pending = left
                if pending:
                    sleep(0.000025)
        finally:
            for lane in launched:
                self.caller.wait_stream(self.banks[lane].caller)
            self.running = False
