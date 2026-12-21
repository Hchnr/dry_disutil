"""Store approximate compact K padding in the native parameter's backing allocation."""

import torch

from .olmo3_b2_padded_k import ALIGNMENT, CompactOlmo3PaddedKPrefillPairs, _PaddedKPair
from .olmo3_b2_rms_scalar_write import _ScalarWritePair
from .query_compact import CompactProjection


@torch.inference_mode()
def prepare_compact_k_backing(model):
    """Move fresh CUDA compact parameters before any derived tensor views or graphs exist."""

    if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
        raise ValueError("Require a fresh evaluation OLMo 3 CUDA checkpoint")
    layers = tuple(layer.self_attn.k_proj for layer in model.model.layers)
    expected = [module.weight.untyped_storage().data_ptr() for module in layers
                if isinstance(module, CompactProjection) and module.diagonal and module.rank == 9]
    if len(expected) != len(layers) or len(set(expected)) != len(layers):
        raise ValueError("Need one independent original compact K storage per layer")
    for module in layers:
        param = module.weight
        if (param.dtype != torch.bfloat16 or not param.is_contiguous() or param.storage_offset()
                or param.untyped_storage().nbytes() != param.nbytes):
            raise ValueError("Run before preparing graph-owned or aliased compact parameters")
    buffers, audit = [], []
    for module in layers:
        param = module.weight
        native_rows, width = param.shape
        thin_rows = native_rows - 1
        padded_rows = thin_rows + (-thin_rows % ALIGNMENT)
        old_bytes = param.untyped_storage().nbytes()
        old_pointer = param.data_ptr()
        if padded_rows > thin_rows:
            storage = param.new_zeros((padded_rows, width))
            storage[:native_rows].copy_(param)
            native_view = storage[:native_rows]
            difference = int((param.view(torch.int16) != native_view.view(torch.int16)).count_nonzero())
            if difference:
                raise ValueError("Native compact K weights changed while preparing padded backing")
            # The native diagonal row remains at thin_rows, in an unread padded GEMM output.
            param.set_(native_view)
            padded = storage
        else:
            difference = 0
            padded = param[:padded_rows]
        audit.append({"native_rows": native_rows, "gemm_original_rows": thin_rows, "padded_rows": padded_rows,
                      "native_element_diff_bf16": difference,
                      "original_storage_pointer_changed": param.data_ptr() != old_pointer,
                      "original_storage_pointer": old_pointer, "shared_storage_pointer": param.data_ptr(),
                      "original_storage_bytes": old_bytes, "new_storage_bytes": param.untyped_storage().nbytes(),
                      "param_and_runtime_share_storage": param.untyped_storage().data_ptr() == padded.untyped_storage().data_ptr(),
                      "extra_zero_coordinates_nonzero": int(padded[native_rows:].count_nonzero()),
                      "diagonal_inside_unused_output": padded_rows >= native_rows,
                      "runtime_bytes_outside_parameter_storage": 0})
        buffers.append(padded)
    return tuple(buffers), audit


class _AliasedKPair(_PaddedKPair):
    def __init__(self, attention, padded, *, short_rank, paired_prefill):
        _ScalarWritePair.__init__(self, attention, short_rank=short_rank, paired_prefill=paired_prefill)
        native = attention.k_proj.weight
        if (native.data_ptr() != padded.data_ptr() or not padded.is_contiguous()
                or padded.shape[0] != (self.weights[1].shape[0] + (-self.weights[1].shape[0] % ALIGNMENT))):
            raise ValueError("The padded GEMM must share the original compact storage")
        self.padded_k = padded


class CompactOlmo3AliasedKPrefillPairs(CompactOlmo3PaddedKPrefillPairs):
    """Use the same approximation with no separate resident padded K copies."""

    @torch.inference_mode()
    def __init__(self, model, backing, *, short_rank=True, paired_prefill=True):
        if (model.training or model.device.type != "cuda" or model.config.model_type != "olmo3"
                or not short_rank or not paired_prefill):
            raise ValueError("Expected the same explicit approximate OLMo B2 evaluation")
        self.pairs = [_AliasedKPair(layer.self_attn, pad, short_rank=short_rank, paired_prefill=paired_prefill)
                      for layer, pad in zip(model.model.layers, backing, strict=True)]
        if any((pair.input_width, pair.width) != (4096, 4096) for pair in self.pairs):
            raise ValueError("Require registered compact OLMo projection geometry")
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False

    def allocation(self):
        return {"resident_total_k_bytes": sum(pair.padded_k.untyped_storage().nbytes() for pair in self.pairs),
                "resident_unshared_padded_k_bytes": 0,
                "extra_bytes_over_native_parameters": sum(
                    pair.padded_k.untyped_storage().nbytes() - pair.modules[1].weight.nbytes for pair in self.pairs)}
