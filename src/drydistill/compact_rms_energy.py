"""Preserve compact Q/K compensation coordinates through BF16 RMSNorm."""

import torch
from torch import nn
from torch.nn import functional as F

from .query_compact import CompactProjection


class DistributedRmsProjection(nn.Module):
    """Scatter the existing PCA outputs into distinct zero-gain coordinates.

    Keep the projected values in BF16. The normalizer's FP32 square reduction
    can then use all their energy without rounding the square root of their
    combined energy back to a single BF16 coordinate.
    """

    def __init__(self, original, gain):
        super().__init__()
        if not isinstance(original, CompactProjection) or not original.rank or original.diagonal:
            raise ValueError("Distributed RMS requires a pure nonzero PCA compensation projection")
        if original.out_features != gain.numel():
            raise ValueError("The normalization gain must match the full projection extent")
        omitted = torch.ones(original.out_features, device=gain.device, dtype=torch.bool)
        omitted[original.keep] = False
        extra = omitted.nonzero(as_tuple=True)[0][:original.rank]
        if len(extra) != original.rank or torch.count_nonzero(gain[omitted]):
            raise ValueError("Each PCA row requires a distinct zero-gain coordinate")
        coordinates = torch.cat((original.keep, extra))
        self.register_buffer("coordinates", coordinates, persistent=False)
        self.weight = original.weight
        self.out_features = original.out_features

    def forward(self, hidden):
        thin = F.linear(hidden, self.weight)
        full = thin.new_zeros((*thin.shape[:-1], self.out_features))
        return full.index_copy_(-1, self.coordinates, thin)
