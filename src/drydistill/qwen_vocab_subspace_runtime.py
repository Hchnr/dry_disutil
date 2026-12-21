"""Optional batch-one Qwen vocabulary and native-cache decode CUDA graphs."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import embedding, linear


@triton.jit
def _merge_vocabulary(dense, reduced, rows, out, full: tl.constexpr, logical: tl.constexpr, block: tl.constexpr):
    col = tl.program_id(0) * block + tl.arange(0, block)
    physical = tl.load(rows + col, mask=col < logical, other=0)
    exact = physical < full
    a = tl.load(dense + physical, mask=(col < logical) & exact, other=0)
    b = tl.load(reduced + physical - full, mask=(col < logical) & ~exact, other=0)
    tl.store(out + col, tl.where(exact, a, b), mask=col < logical)


class SingleTokenSubspaceInput(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.weight = original.weight

    def forward(self, input_ids):
        if input_ids.shape != (1, 1):
            return self.original(input_ids)
        module = self.original
        row = module.logical_rows.index_select(0, input_ids.reshape(1))
        full = module.weight.size(0)
        stored = embedding(row.clamp_max(full - 1), module.weight)
        factors = embedding((row - full).clamp_min(0), module.coefficients)
        restored = linear(factors, module.basis.T)
        return torch.where(row[:, None] < full, stored, restored).unsqueeze(0)


class LastOnlySubspaceOutput(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.weight = original.weight

    def forward(self, hidden):
        if hidden.shape != (1, 1, self.weight.size(1)):
            return self.original(hidden)
        module = self.original
        dense = linear(hidden, module.weight)
        # These GEMMs retain their original BF16 intermediate and result.
        reduced = linear(linear(hidden, module.basis), module.coefficients)
        size = module.logical_rows.numel()
        out = dense.new_empty((1, 1, size))
        block = 1024
        _merge_vocabulary[(triton.cdiv(size, block),)](dense, reduced, module.logical_rows, out, dense.size(-1), size, block)
        return out


class CapturedLastOnlyOutput(nn.Module):
    """Capture the last-logit head and return ordinary, independently owned outputs."""

    @torch.inference_mode()
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.weight = original.weight
        self.hidden = self.weight.new_zeros((1, 1, self.weight.size(1)))
        side = torch.cuda.Stream(device=self.weight.device)
        side.wait_stream(torch.cuda.current_stream(self.weight.device))
        with torch.cuda.stream(side):
            original(self.hidden)
        torch.cuda.current_stream(self.weight.device).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.logits = original(self.hidden)

    def forward(self, hidden):
        if hidden.shape != self.hidden.shape:
            return self.original(hidden)
        self.hidden.copy_(hidden)
        self.graph.replay()
        return self.logits.clone()


def cache_tensors(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def without_eos(logits, eos):
    scores = logits[:, -1].float()
    scores[:, eos] = -torch.inf
    return scores.argmax(-1, keepdim=True)


class CapturedDynamicDecode:
    """Replay one unpadded batch-one continuation at its original native KV shapes."""

    @torch.inference_mode()
    def __init__(self, model, prefix, num_steps):
        self.model = model
        self.length = prefix.size(1)
        self.num_steps = num_steps
        self.eos = model.config.eos_token_id
        prefill = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        cache = prefill.past_key_values
        self.seed_tensors = cache_tensors(cache)
        self.first = without_eos(prefill.logits, self.eos).clone()
        self.forced = prefix.new_zeros((num_steps, 1, 1))
        self.greedy = prefix.new_zeros((), dtype=torch.bool)
        self.outputs = prefill.logits.new_empty((num_steps, 1, 1, prefill.logits.size(-1)))
        self.decoded = self.forced.clone()
        side = torch.cuda.Stream(device=prefix.device)
        side.wait_stream(torch.cuda.current_stream(prefix.device))
        # A real warmup initializes all relevant PyTorch/SDPA/Triton paths.
        with torch.cuda.stream(side):
            tmp = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
            token = without_eos(tmp.logits, self.eos)
            for _ in range(num_steps):
                tmp = model(input_ids=token, past_key_values=tmp.past_key_values, use_cache=True, logits_to_keep=1)
                token = without_eos(tmp.logits, self.eos)
            del tmp
        torch.cuda.current_stream(prefix.device).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            token = self.first
            for i in range(num_steps):
                inputs = torch.where(self.greedy, token, self.forced[i])
                result = model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                self.outputs[i].copy_(result.logits)
                token = without_eos(result.logits, self.eos)
                self.decoded[i].copy_(token)
        self.final_cache = cache
        if self.final_cache.get_seq_length() != self.length + num_steps:
            raise ValueError("The captured original DynamicCache did not advance by the fixed sequence length")

    def replay(self, prefill, first, suffix):
        if prefill.past_key_values.get_seq_length() != self.length:
            raise ValueError("Decode CUDA graph requires the exact registered input length")
        for stored, observed in zip(self.seed_tensors, cache_tensors(prefill.past_key_values), strict=True):
            for a, b in zip(stored, observed, strict=True):
                if a.size() != b.size() or a.stride() != b.stride():
                    raise ValueError("The original native KV shape and stride must match graph capture")
                a.copy_(b)
        self.first.copy_(first)
        self.greedy.fill_(suffix is None)
        if suffix is not None:
            self.forced.copy_(suffix)
        self.graph.replay()
        return self.outputs, self.decoded
