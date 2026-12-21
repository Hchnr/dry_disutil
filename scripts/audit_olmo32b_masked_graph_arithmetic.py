"""Locate the first changed BF16 arithmetic boundary in masked graph replay."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_shared_sliding_bias as experiment
import torch
from olmo32b_folded_masked_sdpa import FoldedSlidingAttention, folded_masked_sdpa, ready
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from olmo32b_shared_sliding_bias import SharedSlidingBias, efficient_masked_sdpa, prepare_bias
from transformers.models.olmo3 import modeling_olmo3 as olmo


def difference(a, b):
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


class Boundaries(FoldedSlidingAttention):
    def __init__(self, model, blocks):
        super().__init__(model)
        self.blocks = blocks
        self.rows = []

    def apply(self, attention, default, hidden_states, position_embeddings, attention_mask, past_key_values=None,
              **kwargs):
        i = attention.layer_idx
        if not ready(hidden_states, attention_mask, past_key_values, i):
            return default(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
        block = self.blocks[i]
        shape = hidden_states.shape[:-1]
        head_shape = (*shape, -1, attention.head_dim)
        query = attention.q_norm(attention.q_proj(hidden_states)).view(head_shape).transpose(1, 2)
        key = attention.k_norm(attention.k_proj(hidden_states)).view(head_shape).transpose(1, 2)
        value = attention.v_proj(hidden_states).view(head_shape).transpose(1, 2)
        query, key = olmo.apply_rotary_pos_emb(query, key, *position_embeddings)
        gq, gk, gv = block.before.run(hidden_states, *position_embeddings)
        cached_k, cached_v = past_key_values.update(key, value, i)
        context = folded_masked_sdpa(query, cached_k, cached_v, attention_mask, scale=attention.scaling)
        exact_context = efficient_masked_sdpa(query, cached_k, cached_v, prepare_bias(attention_mask, key.shape[1]),
                                             scale=attention.scaling)
        context = context.reshape(*shape, -1).contiguous()
        eager_post = block.after_attention(hidden_states, context)
        graph_post = block.after.run(hidden_states, context)
        self.rows.append({"layer": i, "query": difference(query, gq), "key": difference(key, gk),
                          "value": difference(value, gv), "bias_attention": difference(context, exact_context.reshape_as(context)),
                          "after_attention": difference(eager_post, graph_post)})
        return attention.o_proj(context), None


@torch.inference_mode()
def run(device, output):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    base, shared, graph = experiment.base, experiment.shared, experiment.graph
    plan = base.read(experiment.previous.OUT / "protocol.json")
    prefix = torch.tensor(plan["cases"][experiment.PRIMARY]["ids"], device=device)
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    rows, comparisons = [], {}
    with shared.olmo_layer_rope(model):
        runtime = graph.ExactSharedRuntime(model)
        split = runtime.blocks.split[1]
        native = FoldedSlidingAttention(model)
        prepared = SharedSlidingBias(model)
        probe = Boundaries(model, split.blocks)
        layout = FusedSignedKeyCache(model)

        def request(context, steps):
            forward = model.forward
            cache = layout.create(prefix.shape[1], 23)

            def wrapped(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return forward(*args, **kwargs)

            saved = []
            with patch.object(model, "forward", wrapped), runtime.active(1, readout=True), context:
                tokens = prefix
                previous = None
                for step in range(steps):
                    current = model(input_ids=tokens, past_key_values=previous, use_cache=True, logits_to_keep=1)
                    previous = current.past_key_values
                    saved.append(current.logits.clone())
                    tokens = current.logits[:, -1].argmax(-1, keepdim=True)
            for layer in cache.layers:
                layer.__dict__.pop("update", None)
            return saved

        real = request(native.active(), 24)
        for label, scope in (("direct", prepared.active()), ("graph", prepared.active(split))):
            candidate = request(scope, 24)
            comparisons[label] = [difference(a, b) for a, b in zip(real, candidate, strict=True)]
            print(label, comparisons[label], flush=True)
        request(probe.active(), 9)
        rows = probe.rows
    sources = (Path(__file__), Path("scripts/olmo32b_shared_sliding_bias.py"), experiment.previous.OUT / "protocol.json")
    shared.save(output, {"device": str(device), "same_hidden": rows, "logits_changed_bf16": comparisons,
                         "source_sha256": {str(p): shared.sha256(p) for p in sources}})
    print("Changed layer boundaries", {field: sum(row[field] for row in rows) for field in rows[0] if field != "layer"},
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--output", type=Path, default=experiment.OUT / "graph_arithmetic.json")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (experiment.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"), args.output)
