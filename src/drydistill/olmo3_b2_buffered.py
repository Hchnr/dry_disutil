"""Fixed-shape Flash prefill and buffered B2 decoding on the native OLMo 3 graph."""

import torch


class FixedFlashB2Prefill:
    """In-place prefix replay on the decoder's ordinary KV storage."""

    @torch.inference_mode()
    def __init__(self, decoder, length, scope):
        if decoder.batch != 2 or not 0 < length <= decoder.context:
            raise ValueError("Expected a supported fixed B2 prefix shape")
        self.decoder = decoder
        self.tokens = torch.zeros((2, length), dtype=torch.long, device=decoder.device)
        self.start = torch.zeros(2, dtype=torch.int32, device=decoder.device)
        self.last = torch.full((2,), length - 1, dtype=torch.long, device=decoder.device)
        parent = torch.cuda.current_stream(decoder.device)
        side = torch.cuda.Stream(device=decoder.device)
        side.wait_stream(parent)
        with scope():
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._prefill()
            parent.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.logits, self.first_id = self._prefill()

    def _prefill(self):
        logits = self.decoder.forward(self.tokens, self.decoder.slots, self.start, self.last)
        return logits, logits.argmax(-1)

    def __call__(self, tokens):
        if tokens.shape != self.tokens.shape or tokens.dtype != self.tokens.dtype:
            raise ValueError("Prompt does not match the fixed prefill capture")
        self.tokens.copy_(tokens)
        self.graph.replay()
        return self.logits, self.first_id


class BufferedB2Decode:
    """Keep argmax dependencies and responses on device until a requested boundary."""

    @torch.inference_mode()
    def __init__(self, decoder, length, steps):
        if decoder.batch != 2 or length + steps > decoder.context:
            raise ValueError("Decode would exceed the fixed two-row KV allocation")
        self.decoder = decoder
        offsets = torch.arange(length, length + steps, dtype=torch.int32, device=decoder.device)
        self.positions = offsets[:, None].expand(-1, 2).contiguous()
        self.forced = torch.empty((steps, 2, 1), dtype=torch.long, device=decoder.device)
        self.ids = torch.empty((steps, 2), dtype=torch.long, device=decoder.device)

    def load_forced(self, tokens):
        if tokens.shape != self.forced.shape or tokens.dtype != self.forced.dtype:
            raise ValueError("Forced suffix does not match the fixed decode shape")
        self.forced.copy_(tokens)

    def run(self, first_ids, *, forced, collect_logits=False, steps=None):
        previous = first_ids
        traces = []
        limit = len(self.positions) if steps is None else steps
        for i in range(limit):
            token = self.forced[i] if forced else previous[:, None]
            self.decoder.replay(token, self.positions[i])
            previous = self.decoder.output
            self.ids[i].copy_(previous)
            if collect_logits:
                traces.append(self.decoder.logits.clone())
        return self.ids[:limit], traces
