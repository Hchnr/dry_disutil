"""Store only live post-RoPE key and value coordinates in an OLMo cache."""

from transformers import DynamicCache

from .value_compact import value_indices


def key_cache_indices(dropped):
    """A rotary plane can leave the cache only if both of its gains are zero."""
    paired = dropped & dropped.roll(dropped.shape[-1] // 2, dims=-1)
    return (~paired).flatten().nonzero(as_tuple=True)[0]


def pack(tensor, keep):
    if keep is None:
        return tensor
    return tensor.transpose(1, 2).flatten(-2).index_select(-1, keep.to(tensor.device)).unsqueeze(1)


def unpack(tensor, keep, channels):
    if keep is None:
        return tensor
    heads, head_dim = channels
    full = tensor.new_zeros((tensor.shape[0], tensor.shape[2], heads * head_dim))
    full.index_copy_(-1, keep.to(tensor.device), tensor.squeeze(1))
    return full.unflatten(-1, channels).transpose(1, 2).contiguous()


class CompactDynamicCache(DynamicCache):
    """Keep the standard attention interface using temporary dense head tensors."""

    def __init__(self, model):
        config = model.config
        if config.model_type != "olmo3":
            raise ValueError("Expected OLMo rotary pairing")
        super().__init__(config=config)
        heads = config.num_key_value_heads
        head_dim = model.model.layers[0].self_attn.head_dim
        if head_dim % 2:
            raise ValueError("RoPE requires even head dimensions")
        self.channels = (heads, head_dim)
        self.key_indices = []
        self.value_indices = []
        value_plan = getattr(config, "compact_value", [None] * config.num_hidden_layers)
        for layer, ranks in zip(model.model.layers, value_plan, strict=True):
            gain = layer.self_attn.k_norm.weight.detach()
            keys = key_cache_indices(gain.view(heads, head_dim) == 0)
            values = value_indices(ranks, head_dim).to(gain.device) if ranks is not None else None
            self.key_indices.append(keys if keys.numel() < heads * head_dim else None)
            self.value_indices.append(values if values is not None and values.numel() < heads * head_dim else None)

    def update_packed(self, key_states, value_states, layer_idx, *args, **kwargs):
        ki = self.key_indices[layer_idx]
        vi = self.value_indices[layer_idx]
        return super().update(pack(key_states, ki), pack(value_states, vi), layer_idx, *args, **kwargs)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        ki = self.key_indices[layer_idx]
        vi = self.value_indices[layer_idx]
        k, v = self.update_packed(key_states, value_states, layer_idx, *args, **kwargs)
        return unpack(k, ki, self.channels), unpack(v, vi, self.channels)

    def early_initialization(self, *args, **kwargs):
        raise NotImplementedError("Compact cache uses lazy initialization")


def kv_bytes(cache):
    tensors = [tensor for layer in cache.layers for tensor in (layer.keys, layer.values) if tensor is not None]
    storages = {(tensor.device, tensor.untyped_storage().data_ptr()): tensor.untyped_storage() for tensor in tensors}
    return {
        "logical": sum(tensor.numel() * tensor.element_size() for tensor in tensors),
        "storage": sum(storage.nbytes() for storage in storages.values()),
    }
