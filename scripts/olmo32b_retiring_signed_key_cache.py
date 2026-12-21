"""Remove finished batch rows without breaking the signed KV append path."""

from functools import partial

import torch
from olmo32b_bounded_sliding_reserve import RebasedSlidingLayer
from olmo32b_geometric_full_reserve import DEFAULT_FULL_SPAN, GeometricallyBoundedSignedKeyCache


def allocate_row(source, row, capacity):
    live = source.shape[2]
    target = source.new_empty((1, source.shape[1], capacity, source.shape[3]))
    target[:, :, :live].copy_(source.narrow(0, row, 1))
    return target


def select_rows(layers, indices):
    populated = [layer for layer in layers if layer.is_initialized and layer.keys.numel()]
    single = indices.ndim == 1 and indices.numel() == 1 and indices.dtype in (torch.int32, torch.int64)
    if single:
        row = int(indices.item())
        for layer in populated:
            if not -layer.keys.shape[0] <= row < layer.keys.shape[0]:
                raise IndexError(f"Batch index {row} is outside {layer.keys.shape[0]} cache rows")
    for layer in populated:
        updater = layer.update
        if (single and isinstance(updater, RebasedSlidingLayer) and updater.enabled
                and hasattr(updater, "packed") and layer.keys is updater.published_keys
                and layer.values is updater.published_values):
            batch = layer.keys.shape[0]
            if batch > 1:
                live = layer.keys.shape[2]
                capacity = live + updater.capacity - updater.slot
                packed = allocate_row(layer.keys, row % batch, capacity)
                values = allocate_row(layer.values, row % batch, capacity)
                updater.packed, updater.values = packed, values
                updater.capacity, updater.slot = capacity, live
                updater.publish(0, live)
            continue
        layer.batch_select_indices(indices)
        if isinstance(updater, RebasedSlidingLayer) and hasattr(updater, "packed"):
            updater.enabled = False
            del updater.packed, updater.values, updater.published_keys, updater.published_values


class RetiringSignedKeyCache(GeometricallyBoundedSignedKeyCache):
    """Keep DynamicCache's type and use an arena-aware single-survivor selection."""

    def create(self, prefix_length, continuation, *, span, full_span=DEFAULT_FULL_SPAN):
        cache = super().create(prefix_length, continuation, span=span, full_span=full_span)
        cache.batch_select_indices = partial(select_rows, cache.layers)
        return cache
