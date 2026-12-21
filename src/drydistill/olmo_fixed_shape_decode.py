"""Short-context OLMo 3 decode with fixed compute shapes across queue occupancy."""

from collections import defaultdict
from functools import partial

import torch

from .olmo_decode import Decoder


class FixedShapeDecoder(Decoder):
    """Separate logical queue size from the shapes sent to the native kernels.

    All prefill rows stay in prompt-length buckets. A staging cache holds
    padded rows, so dummy writes cannot touch live K/V. Decode uses the full
    physical width and a fixed FlashAttention split count.
    """

    def __init__(self, model, batch, context, *, physical_batch=8, prompt_bucket=64, max_prompt=256):
        if not 1 <= batch <= physical_batch or prompt_bucket <= 0:
            raise ValueError("invalid logical batch or prompt bucket")
        if not 1 <= max_prompt <= context or max_prompt % prompt_bucket:
            raise ValueError("max_prompt must be a positive bucket multiple within the context")
        super().__init__(model, batch=physical_batch, context=context, graph=False)
        self.physical_batch = physical_batch
        self.batch = batch
        self.prompt_bucket = prompt_bucket
        self.max_prompt = max_prompt
        self.prefill_cache = [entry[:, :, :max_prompt].new_empty(
            (2, physical_batch, max_prompt, *entry.shape[3:]),
        ) for entry in self.cache]
        self.attend = partial(self.attend, num_splits=1)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._step()

    def _step(self):
        self.decode_logits = self.forward(self.token, self.slots, self.position)
        return self.decode_logits.argmax(-1)

    def step(self, tokens, lengths):
        if len(tokens) != self.batch or len(lengths) != self.batch:
            raise ValueError("decode inputs must match the logical queue")
        padding = [0] * (self.physical_batch - self.batch)
        return super().step([*tokens, *padding], [*lengths, *padding])[:self.batch]

    def prefill(self, seq, slots):
        if len(seq) != len(slots) or len(set(slots)) != len(slots):
            raise ValueError("prefill requires a distinct destination for each prompt")
        by_width = defaultdict(list)
        for i, (prompt, slot) in enumerate(zip(seq, slots, strict=True)):
            if not 1 <= len(prompt) <= self.max_prompt or not 0 <= slot < self.batch:
                raise ValueError("prefill prompt or lane outside the registered shape")
            width = ((len(prompt) + self.prompt_bucket - 1) // self.prompt_bucket) * self.prompt_bucket
            by_width[width].append((i, prompt, slot))
        if not by_width:
            raise ValueError("empty prefill")

        result = [None] * len(seq)
        live = self.cache
        start = torch.zeros_like(self.slots)
        for width, group in by_width.items():
            ids = [prompt + [0] * (width - len(prompt)) for _, prompt, _ in group]
            last = [len(prompt) - 1 for _, prompt, _ in group]
            fillers = self.physical_batch - len(group)
            ids = torch.tensor(ids + [[0] * width] * fillers, device=self.device)
            last = torch.tensor(last + [0] * fillers, device=self.device)
            try:
                self.cache = self.prefill_cache
                logits = self.forward(ids, self.slots, start, last)
            finally:
                self.cache = live
            destination = torch.tensor([slot for _, _, slot in group], device=self.device)
            for kv, staging in zip(live, self.prefill_cache, strict=True):
                kv[:, :, :width].index_copy_(1, destination, staging[:, :len(group), :width])
            for scores, (i, _, _) in zip(logits[:len(group)], group, strict=True):
                result[i] = scores
        return torch.stack(result)
