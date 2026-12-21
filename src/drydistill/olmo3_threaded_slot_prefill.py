"""Overlap serial CUDA prefill submission with ordered first-token delivery."""

from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from time import perf_counter

import torch


class ThreadedSlotPrefill:
    """Submit one wave on its original stream, returning each ready row in order.

    The queued work uses disjoint admitted slots and the same stream as decode.
    The caller must drain the wave before reusing a row or running another
    forward on the model. Each bank has its own scoped eager fallback.
    """

    def __init__(self, bank, eager, scope):
        self.bank = bank
        self.eager = eager
        self.scope = scope
        self.decoder = bank.decoder
        self.caller = bank.caller
        self.host = torch.empty(self.decoder.batch, dtype=torch.long, pin_memory=True)
        self.events = tuple(torch.cuda.Event() for _ in range(self.decoder.batch))
        self.counters = {"waves": 0, "eager": 0, "graph": 0, "next_started_before_delivery": 0}
        self.running = False
        self.closed = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="olmo-prefill")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True
        self.worker.shutdown(wait=True)

    @torch.inference_mode()
    def _submit(self, jobs, out):
        starts, graphs = [], 0
        with torch.cuda.device(self.decoder.device), torch.cuda.stream(self.caller), self.scope():
            for slot, ids in jobs:
                starts.append(perf_counter())
                known = ids.shape[1] in self.bank.entries
                if known:
                    logits = self.bank(ids, slot)
                else:
                    self.bank._validate(ids, slot)
                    logits = self.eager(ids, slot)
                self.host[slot:slot + 1].copy_(logits.argmax(-1), non_blocking=True)
                self.events[slot].record(self.caller)
                out.put((slot, logits))
                graphs += known
        return starts, graphs

    @torch.inference_mode()
    def __call__(self, jobs):
        jobs = sorted(jobs, key=lambda job: job[1].shape[1])
        slots = [slot for slot, _ in jobs]
        if (self.closed or self.running or len(slots) != len(set(slots))
                or any(not 0 <= slot < self.decoder.batch for slot in slots)
                or torch.cuda.current_stream(self.decoder.device) != self.caller):
            raise ValueError("Use distinct free slots on the original stream and one prefill wave at a time")

        out, delivered = SimpleQueue(), []
        future = self.worker.submit(self._submit, jobs, out)
        future.add_done_callback(lambda _: out.put(None))
        self.running = True
        try:
            while (pending := out.get()) is not None:
                slot, logits = pending
                self.events[slot].synchronize()
                token = self.host[slot].item()
                ready = perf_counter()
                delivered.append(ready)
                yield slot, token, logits, 0, ready
            starts, graphs = future.result()
            self.counters["waves"] += 1
            self.counters["graph"] += graphs
            self.counters["eager"] += len(jobs) - graphs
            self.counters["next_started_before_delivery"] += sum(
                launch < publication for launch, publication in zip(starts[1:], delivered[:-1], strict=True)
            )
        finally:
            # Leave the shared model unpatched even if the consumer closes early.
            try:
                future.result()
            finally:
                self.running = False
