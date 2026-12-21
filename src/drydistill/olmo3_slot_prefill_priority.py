"""Publish each completed prefill before submitting the next admitted request."""

from time import perf_counter


class SerialSlotPrefill:
    """Optionally order already admitted slots by prompt length, without moving them."""

    def __init__(self, bank, *, short_first):
        self.bank = bank
        self.short_first = short_first

    def __call__(self, jobs):
        order = sorted(jobs, key=lambda job: job[1].shape[1]) if self.short_first else jobs
        for slot, ids in order:
            logits = self.bank(ids, slot)
            token = logits.argmax(-1).item()
            yield slot, token, logits, 0, perf_counter()
