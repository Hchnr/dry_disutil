"""Combine native multi-token row restoration with exact single-token Q/K replay."""

from contextlib import contextmanager

from .compact_projection_pair_graph import CompactQKPairGraphs
from .compact_projection_prefill import CompactPrefillRows


class CompactPairPrefill:
    """Use the existing restoration kernel without changing the native model entry."""

    def __init__(self, model, batch):
        self.decode = CompactQKPairGraphs(model, batch)
        with self.decode.active():
            self.rows = CompactPrefillRows(model)

    @contextmanager
    def active(self, *, restore=True):
        with self.decode.active():
            if restore:
                with self.rows.active():
                    yield
            else:
                yield
