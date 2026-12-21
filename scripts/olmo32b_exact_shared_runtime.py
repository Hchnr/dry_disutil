"""Prepare the qualified shared-row artifact for serialized exact graph inference."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from olmo32b_single_split_decoder import ActiveBatch
from olmo32b_split_decoder_graph import Graph, forward_attribute
from open_olmo32b_cached_packed_gain import cache_gains


class ExactSharedRuntime:
    """Capture only supported request shapes using the resident, read-only weights."""

    @torch.inference_mode()
    def __init__(self, model):
        self.head = model.lm_head
        self.attribute = forward_attribute(self.head)
        self.native_head = getattr(self.head, self.attribute)
        self.device = self.head.weight.device
        if self.head.training or self.head.weight.dtype != torch.bfloat16:
            raise ValueError("The readout captures require qualified BF16 inference weights")
        cache_gains(model)
        self.blocks = ActiveBatch(model)
        self.gains = self.head.dense_anchor()
        with torch.cuda.device(self.device):
            self.caller = torch.cuda.current_stream(self.device)
            capture_stream = torch.cuda.Stream(device=self.device)
            capture_stream.wait_stream(self.caller)
            with patch.object(self.head, "dense_anchor", return_value=self.gains):
                self.readouts = {
                    batch: Graph(self.native_head, ((batch, 1, 5120),), self.head.weight, capture_stream)
                    for batch in (1, 2)
                }
            self.caller.wait_stream(capture_stream)

    @property
    def counts(self):
        return (*self.blocks.counts, *(graph.calls for graph in self.readouts.values()))

    def graph_head(self, batch, hidden):
        if (hidden.shape == (batch, 1, 5120) and hidden.is_contiguous() and hidden.device == self.device
                and hidden.dtype == torch.bfloat16):
            return self.readouts[batch].run(hidden).clone()
        return self.native_head(hidden)

    @contextmanager
    def active(self, batch, *, readout):
        if readout and torch.cuda.current_stream(self.device) != self.caller:
            raise ValueError("The readout graph requires its original serialized CUDA stream")
        with ExitStack() as scope:
            scope.enter_context(self.blocks.active(batch, use_split=True))
            if readout and batch in self.readouts:
                scope.enter_context(patch.object(self.head, self.attribute, lambda h: self.graph_head(batch, h)))
            yield
