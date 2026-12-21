"""Batched, greedy Olmo3 inference with fixed KV storage and a captured decode step.

The prefill is right padded. Each row owns a cache slot with its own valid
length. This fast path supports only short contexts (no sliding-window
boundary); compare it to the stock Transformers forward before scoring.
"""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding, apply_rotary_pos_emb

from .olmo_rope import olmo_layer_rope, olmo_sliding_rotary_config

_layer_rope = ContextVar("olmo_decoder_layer_rope", default=False)


@contextmanager
def decoder_layer_rope():
    """Opt in when constructing a short-context decoder for a separate run."""
    token = _layer_rope.set(True)
    try:
        yield
    finally:
        _layer_rope.reset(token)


def rotary_tables(model, embeddings, positions, layered):
    rotary = model.model.rotary_emb
    if layered and "sliding_attention" in model.config.rope_parameters:
        return (
            rotary(embeddings, positions, layer_type="full_attention"),
            rotary(embeddings, positions, layer_type="sliding_attention"),
        )
    full = rotary(embeddings, positions)
    config = olmo_sliding_rotary_config(model.config) if layered else None
    if config is None:
        return full, None
    local = Olmo3RotaryEmbedding(config, device=embeddings.device)
    return full, local(embeddings, positions)


class Decoder:
    def __init__(self, model, batch=24, context=896, graph=True):
        from flash_attn import flash_attn_with_kvcache

        self.attend = flash_attn_with_kvcache
        self.model = model
        self.device = next(model.parameters()).device
        self.batch = batch
        self.context = context
        self.graph = None
        cfg = model.config
        if cfg.model_type != "olmo3" or context > cfg.sliding_window or context > cfg.max_position_embeddings:
            raise ValueError("requires short-context Olmo3")
        heads = cfg.num_key_value_heads
        dim = cfg.hidden_size // cfg.num_attention_heads
        self.cache = [
            torch.empty((2, batch, context, heads, dim), device=self.device, dtype=model.dtype)
            for _ in model.model.layers
        ]
        self.token = torch.zeros((batch, 1), device=self.device, dtype=torch.long)
        self.position = torch.zeros(batch, device=self.device, dtype=torch.int32)
        self.slots = torch.arange(batch, device=self.device, dtype=torch.int32)
        pos = torch.arange(context, device=self.device)[None]
        self.layer_rope = _layer_rope.get()
        self.rope, self.local_rope = rotary_tables(
            model, model.model.embed_tokens(self.token[:1]), pos, self.layer_rope
        )
        if graph:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream(self.device).wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s):
                self.output = self._step()

    def forward(self, ids, slot, start, last=None):
        x = self.model.model.embed_tokens(ids)
        b, t = ids.shape
        pos = start[:, None] + torch.arange(t, device=self.device)
        full = tuple(v[0][pos] for v in self.rope)
        local = tuple(v[0][pos] for v in self.local_rope) if self.local_rope is not None else full
        for layer, kv in zip(self.model.model.layers, self.cache, strict=True):
            attn = layer.self_attn
            cos, sin = (
                local if self.local_rope is not None and attn.attention_type == "sliding_attention" else full
            )
            shape = (b, t, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(x)).view(shape)
            k = attn.k_norm(attn.k_proj(x)).view(shape)
            v = attn.v_proj(x).view(shape)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            out = self.attend(
                q,
                kv[0],
                kv[1],
                k,
                v,
                cache_seqlens=start,
                cache_batch_idx=slot,
                causal=True,
                softmax_scale=attn.scaling,
            )
            x = x + layer.post_attention_layernorm(attn.o_proj(out.reshape(b, t, -1)))
            x = x + layer.post_feedforward_layernorm(layer.mlp(x))
        if last is not None:
            x = x[torch.arange(b, device=self.device), last]
        else:
            x = x[:, -1]
        return self.model.lm_head(self.model.model.norm(x))

    def _step(self):
        return self.forward(self.token, self.slots, self.position).argmax(-1)

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        if self.graph is None:
            out = self._step()
        else:
            self.graph.replay()
            out = self.output
        return out.tolist()

    def prefill(self, seq, slots):
        lengths = [len(x) for x in seq]
        upto = max(lengths)
        if not min(lengths) or upto > self.context:
            raise ValueError("invalid prompt length")
        ids = torch.tensor([s + [0] * (upto - len(s)) for s in seq], device=self.device)
        where = torch.tensor(slots, device=self.device, dtype=torch.int32)
        last = torch.tensor(lengths, device=self.device) - 1
        return self.forward(ids, where, torch.zeros_like(where), last)

    def verify(self, example):
        """Check prefill and one incremental step against SDPA with the selected RoPE policy."""
        with olmo_layer_rope(self.model, enabled=self.layer_rope):
            return self._verify(example)

    def _verify(self, example):
        ids = torch.tensor(example, device=self.device)[None, :]
        a = self.model(ids, use_cache=False, logits_to_keep=1).logits[0, 0].float()
        b = self.prefill([example], [0])[0].float()
        nxt = int(b.argmax())
        c = (
            self.model(torch.cat([ids, ids.new_tensor([[nxt]])], dim=1), use_cache=False, logits_to_keep=1)
            .logits[0, 0]
            .float()
        )
        offset = torch.tensor([len(example)], device=self.device, dtype=torch.int32)
        d = self.forward(ids.new_tensor([[nxt]]), self.slots[:1], offset)[0].float()
        err = [float((m - n).norm() / m.norm()) for m, n in ((a, b), (c, d))]
        if not all(0 <= v < 0.06 for v in err):
            # BF16 kernels can differ between one full forward and two cached
            # calls, even in stock Transformers. Compare identical cache usage
            # before attributing a discrepancy to this decoder.
            ref = self.model(ids, use_cache=True, logits_to_keep=1)
            cached = (
                self.model(
                    ids.new_tensor([[nxt]]),
                    past_key_values=ref.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
                .logits[0, 0]
                .float()
            )
            paired = [err[0], float((cached - d).norm() / cached.norm())]
            stock_change = float((cached - c).norm() / c.norm())
            if not all(0 <= v < 0.06 for v in paired) or stock_change < 0.06 or cached.argmax() != d.argmax():
                raise ValueError(f"Decode verification failed: full={err}, cached={paired}")
            return {
                "relative_logits": paired,
                "top1": [bool(a.argmax() == b.argmax()), True],
                "full_prefix_relative_logits": err,
                "stock_cached_vs_full": stock_change,
                "reference": "Transformers SDPA, both paths cached",
            }
        return {"relative_logits": err, "top1": [bool(m.argmax() == n.argmax()) for m, n in ((a, b), (c, d))]}

    def generate(self, items, stops, tokenizer, handler):
        """items are (row, token IDs, new token budget); yield finished rows."""
        todo = deque(items)
        active = [None] * self.batch
        x = [0] * self.batch
        length = [0] * self.batch
        while todo or any(active):
            idle = [i for i, item in enumerate(active) if item is None]
            if todo and len(idle) >= max(1, self.batch // 5):
                while idle and todo:
                    slots = idle[: min(len(todo), 8)]
                    del idle[: len(slots)]
                    seq = []
                    for i in slots:
                        row, ids, limit = todo.popleft()
                        if len(ids) + limit > self.context:
                            raise ValueError((row["id"], len(ids), limit))
                        active[i] = (row, [], limit)
                        length[i] = len(ids)
                        seq.append(ids)
                    for i, tok in zip(slots, self.prefill(seq, slots).argmax(-1).tolist(), strict=True):
                        x[i] = tok
            for i, entry in enumerate(active):
                if entry is None:
                    continue
                row, generated, limit = entry
                eos = x[i] in stops
                if not eos:
                    generated.append(x[i])
                if not eos and len(generated) < limit and len(generated) % 16:
                    continue
                text = tokenizer.decode(generated, skip_special_tokens=False)
                early = handler(row, text)
                if early or eos or len(generated) == limit:
                    yield row, text, len(generated), ("eos" if eos else "stop" if early else "length")
                    active[i] = None
                    length[i] = 0
                    x[i] = 0
            if any(active):
                x = self.step(x, length)
                length = [n + 1 if active[i] else 0 for i, n in enumerate(length)]
