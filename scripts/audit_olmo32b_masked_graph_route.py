"""Separate projection and post-attention replay on original long BF16 inputs."""

import argparse
import fcntl
from functools import partial
from pathlib import Path
from unittest.mock import patch

import audit_olmo32b_masked_graph_arithmetic as local
import bench_olmo32b_shared_sliding_bias as experiment
import torch
from olmo32b_folded_masked_sdpa import ready
from olmo32b_fused_signed_key_cache import FusedSignedKeyCache
from olmo32b_shared_sliding_bias import SharedSlidingBias
from olmo32b_split_decoder_graph import POSITION
from transformers.models.olmo3 import modeling_olmo3 as olmo


class SplitAudit(SharedSlidingBias):
    def __init__(self, model):
        super().__init__(model)
        self.projection_replay = False
        self.post_replay = False
        self.clone_replays = False

    def apply_block(self, block, shape, default, hidden_states, attention_mask=None, position_ids=None,
                    past_key_values=None, use_cache=False, position_embeddings=None, **kwargs):
        attention = block.attention
        if (not block.matches(hidden_states, shape) or position_embeddings is None
                or not all(block.matches(position, POSITION) for position in position_embeddings)
                or not ready(hidden_states, attention_mask, past_key_values, attention.layer_idx)):
            return default(hidden_states, attention_mask, position_ids, past_key_values, use_cache,
                           position_embeddings, **kwargs)
        if self.projection_replay:
            q, k, v = block.before.run(hidden_states, *position_embeddings)
            if self.clone_replays:
                q, k, v = q.clone(), k.clone(), v.clone()
        else:
            head_shape = (*shape[:-1], -1, attention.head_dim)
            q = attention.q_norm(attention.q_proj(hidden_states)).view(head_shape).transpose(1, 2)
            k = attention.k_norm(attention.k_proj(hidden_states)).view(head_shape).transpose(1, 2)
            v = attention.v_proj(hidden_states).view(head_shape).transpose(1, 2)
            q, k = olmo.apply_rotary_pos_emb(q, k, *position_embeddings)
        context = self.attend(attention, q, k, v, past_key_values, attention_mask).reshape(shape).contiguous()
        if self.post_replay:
            result = block.after.run(hidden_states, context)
            return result.clone() if self.clone_replays else result
        return block.after_attention(hidden_states, context)


@torch.inference_mode()
def run(device, output):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    base, shared, graph = experiment.base, experiment.shared, experiment.graph
    plan = base.read(experiment.previous.OUT / "protocol.json")
    prefix = torch.tensor(plan["cases"][experiment.PRIMARY]["ids"], device=device)
    model = graph.release.load_candidate(graph.PACKAGE, [device, device])
    report = {}
    with shared.olmo_layer_rope(model):
        address_counts = {}
        runtime = graph.ExactSharedRuntime(model)
        split = runtime.blocks.split[1]
        prepared = SharedSlidingBias(model)
        split_audit = SplitAudit(model)
        layout = FusedSignedKeyCache(model)
        for name, values in (("before", [b.before.output[0] for b in split.blocks]),
                             ("after", [b.after.output for b in split.blocks])):
            address_counts[name] = len({x.data_ptr() for x in values})

        def request(context, steps):
            before = model.forward
            cache = layout.create(prefix.shape[1], 23)
            layer_trace, captured = {}, {}

            def wrapped(*args, **kwargs):
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = cache
                return before(*args, **kwargs)

            def layer_output(index, module, args, kwargs, value):
                if value.shape[1] == 1 and index not in layer_trace:
                    incoming = kwargs.get("hidden_states")
                    if incoming is None:
                        incoming = args[0]
                    layer_trace[index] = (incoming.clone(), value.clone())

            hooks = [layer.register_forward_hook(partial(layer_output, i), with_kwargs=True)
                     for i, layer in enumerate(model.model.layers)]
            try:
                with patch.object(model, "forward", wrapped), runtime.active(1, readout=True), context:
                    tokens, previous = prefix, None
                    for step in range(steps):
                        current = model(input_ids=tokens, past_key_values=previous, use_cache=True, logits_to_keep=1)
                        previous = current.past_key_values
                        captured[step] = current.logits.clone()
                        tokens = current.logits[:, -1].argmax(-1, keepdim=True)
            finally:
                for hook in hooks:
                    hook.remove()
                for layer in cache.layers:
                    layer.__dict__.pop("update", None)
            return layer_trace, captured

        target, scores = request(prepared.active(), 4)
        for name, before, after, clone in (("inline_native", False, False, False), ("projection", True, False, False),
                                           ("post", False, True, False), ("both", True, True, False),
                                           ("both_cloned", True, True, True)):
            split_audit.projection_replay = before
            split_audit.post_replay = after
            split_audit.clone_replays = clone
            actual, new = request(split_audit.active(split), 4)
            layer_counts = {i: [local.difference(a, b) for a, b in zip(target[i], actual[i], strict=True)]
                            for i in sorted(target)}
            report[name] = {"logits": [local.difference(scores[i], new[i]) for i in scores],
                            "layer_inputs_outputs": layer_counts, "first": next(
                                (i for i, d in layer_counts.items() if any(d)), None),
                            "token_ids": [int(new[i][0, 0].argmax()) for i in new]}
            print(name, report[name]["logits"], "first layer", report[name]["first"], flush=True)
            shared.save(output, {"device": str(device), "cuda_graph_output_addresses": address_counts,
                                 "routes": report, "reference_ids": [int(scores[i][0, 0].argmax()) for i in scores],
                                 "source_sha256": {str(p): shared.sha256(p) for p in
                                    (Path(__file__), Path("scripts/olmo32b_shared_sliding_bias.py"))}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--output", type=Path, default=experiment.OUT / "graph_routes.json")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (experiment.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"), args.output)
