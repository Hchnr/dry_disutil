"""Use the same compact Q/K weights for fast prompt processing and decoding."""

from contextlib import contextmanager

from .compact_projection_graph import CompactProjectionGraphs
from .compact_projection_prefill import CompactPrefillRows


class CompactProjectionRuntime:
    """Opt in on one CUDA stream while keeping the model's native generation entry."""

    def __init__(self, model):
        self.decoder = CompactProjectionGraphs(model)
        # Save graph replay as the prefill wrapper's single-token fallback.
        with self.decoder.active():
            self.prefill = CompactPrefillRows(model)

    @contextmanager
    def active(self):
        """Use fused restoration for prompts and graph replay for batch-one decoding."""
        with self.decoder.active(), self.prefill.active():
            yield
