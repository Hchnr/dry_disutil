"""Optional fixed eight-step CUDA graph for the native two-row OLMo 3 decoder."""

import torch


class ChunkedB2Decode:
    """Keep the native Flash arithmetic and group eight decode commands per replay."""

    block_steps = 8

    @torch.inference_mode()
    def __init__(self, decoder, length, steps, scope):
        if decoder.batch != 2 or steps % self.block_steps or length + steps > decoder.context:
            raise ValueError("Expected full chunks inside the fixed B2 KV allocation")
        self.decoder = decoder
        device = decoder.device
        pos = torch.arange(length, length + steps, dtype=torch.int32, device=device)
        self.positions = pos[:, None].expand(-1, 2).contiguous()
        self.forced = torch.empty((steps, 2, 1), dtype=torch.long, device=device)
        self.generated = torch.empty((steps, 2), dtype=torch.long, device=device)
        self.token_block = torch.zeros((self.block_steps, 2, 1), dtype=torch.long, device=device)
        warm_pos = torch.arange(self.block_steps, dtype=torch.int32, device=device)
        self.position_block = warm_pos[:, None].expand(-1, 2).contiguous()
        self.seed = torch.zeros(2, dtype=torch.long, device=device)
        self.teacher_forced = torch.ones((), dtype=torch.bool, device=device)
        self.ids = torch.empty((self.block_steps, 2), dtype=torch.long, device=device)
        caller = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(caller)
        with scope():
            with torch.cuda.stream(side):
                self._decode_block()
            caller.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.logits = self._decode_block()

    def _decode_block(self):
        previous = self.seed
        stored = []
        for i in range(self.block_steps):
            token = torch.where(self.teacher_forced, self.token_block[i], previous[:, None])
            logits = self.decoder.forward(token, self.decoder.slots, self.position_block[i])
            previous = logits.argmax(-1)
            self.ids[i].copy_(previous)
            stored.append(logits)
        return stored

    def load_forced(self, tokens):
        if tokens.shape != self.forced.shape or tokens.dtype != self.forced.dtype:
            raise ValueError("Expected the fixed B2 continuation tensor")
        self.forced.copy_(tokens)

    def run(self, first_ids, *, forced, collect_logits=False):
        self.teacher_forced.fill_(forced)
        previous = first_ids
        traces = []
        for i in range(0, len(self.positions), self.block_steps):
            end = i + self.block_steps
            self.seed.copy_(previous)
            self.position_block.copy_(self.positions[i:end])
            if forced:
                self.token_block.copy_(self.forced[i:end])
            self.graph.replay()
            self.generated[i:end].copy_(self.ids)
            previous = self.ids[-1]
            if collect_logits:
                traces.extend(x.clone() for x in self.logits)
        return self.generated, traces
