"""Locate the first observed body divergence on archived B1/B4 failures."""

import argparse
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, write_json


CROSSOVER = archive.REPORT / "layout_crossover.json"
LOCK = archive.REPORT / "body_trace_runtime_protocol.json"
RESULT = archive.REPORT / "body_trace.json"


def freeze(gpu):
    if LOCK.exists():
        data = prior.pinned(LOCK)
        if data["gpu"] != gpu:
            raise ValueError("The body trace must run on one registered GPU")
        return data
    crossed = prior.pinned(CROSSOVER)
    b1_archive = prior.pinned(archive.RESULT)
    lost = {row["id"] for row in b1_archive["candidates"] if row["source"] == "screen_b4_to_b1"}
    first = {}
    for change in crossed["changes"]:
        case = change["id"]
        winners = change["top_ids_h1L1_h1L4_h4L1_h4L4"]
        if case in lost and winners[0] != winners[-1]:
            first[case] = min(first.get(case, change["offset"]), change["offset"])
    sources = [Path(__file__), CROSSOVER, archive.RESULT, prior.LOCK]
    first_attempt = archive.REPORT / "body_trace_protocol.json"
    if first_attempt.exists():
        sources.append(first_attempt)
    data = {"pins": {str(path): sha(path) for path in sources}, "gpu": gpu,
            "targets": first, "scope": "Earliest differing forced-prefix token for each archived B4-correct/B1-wrong "
            "case. Natural archived prompt IDs and all preceding tokens are identical. Preserve original sibling lanes "
            "and prefill padding, append probe termination after the observations. Compare valid prompt positions at "
            "prefill and the selected decode token, instrumenting the first three blocks and later block outputs."}
    write_json(LOCK, data)
    return data


class Trace:
    def __init__(self, lane, prompt_tokens, pivot):
        self.lane = lane
        self.prompt_tokens = prompt_tokens
        self.pivot = pivot
        self.offset = 0
        self.samples = {0: OrderedDict(), pivot: OrderedDict()}

    def record(self, name, value):
        if self.offset not in self.samples:
            return
        if not isinstance(value, torch.Tensor) or value.ndim < 2:
            raise ValueError(f"Expected a per-token tensor at {name}")
        width = self.prompt_tokens if self.offset == 0 else 1
        lane = self.lane if value.shape[0] > 1 else 0
        view = value[lane, -width:]
        self.samples[self.offset][name] = view.detach().clone()

    def after(self, name):
        return lambda _mod, _args, output: self.record(name, output)

    def before(self, name):
        return lambda _mod, args: self.record(name, args[0])

    def layer_input(self, layer, args, kwargs):
        self.record("layer00.input", args[0] if args else kwargs["hidden_states"])
        if self.offset in self.samples:
            positions = kwargs.get("position_ids")
            if positions is not None:
                lane = self.lane if positions.shape[0] > 1 else 0
                width = self.prompt_tokens if self.offset == 0 else 1
                self.samples[self.offset]["positions"] = positions[lane, -width:].detach().clone()
            embedding_pair = kwargs.get("position_embeddings")
            if embedding_pair is not None:
                self.record("layer00.rope_cos", embedding_pair[0])
                self.record("layer00.rope_sin", embedding_pair[1])

    def lm_head_step(self, _mod, _args, _out):
        self.offset += 1


def save_hook(stack, handle):
    stack.callback(handle.remove)


def capture(net, config, rows, lane, pivot, ids):
    tracer = Trace(lane, len(rows[lane]["input_ids"]), pivot)
    clipped = [q | {"target": q["target"][:pivot + 1] + q["target"][-1:]}
               if len(q["target"]) > pivot + 1 else q for q in rows]
    model = net.model
    with ExitStack() as hooks:
        save_hook(hooks, model.embed_tokens.register_forward_hook(tracer.after("embedding")))
        save_hook(hooks, model.layers[0].register_forward_pre_hook(tracer.layer_input, with_kwargs=True))
        for i, layer in enumerate(model.layers):
            if i < 3:
                for operation in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm"):
                    module = getattr(layer.self_attn, operation)
                    save_hook(hooks, module.register_forward_hook(tracer.after(f"layer{i:02}.{operation}")))
                save_hook(hooks, layer.self_attn.o_proj.register_forward_pre_hook(tracer.before(f"layer{i:02}.attention_core")))
                save_hook(hooks, layer.self_attn.o_proj.register_forward_hook(tracer.after(f"layer{i:02}.o_proj")))
                save_hook(hooks, layer.post_attention_layernorm.register_forward_hook(tracer.after(f"layer{i:02}.attention_norm")))
                save_hook(hooks, layer.mlp.register_forward_hook(tracer.after(f"layer{i:02}.mlp")))
            save_hook(hooks, layer.register_forward_hook(tracer.after(f"layer{i:02}.output")))
        save_hook(hooks, model.norm.register_forward_hook(tracer.after("final_norm")))
        save_hook(hooks, net.lm_head.register_forward_hook(tracer.lm_head_step))
        prior.replay_batch(net, config, clipped, ids)
    if not all(tracer.samples.values()) or tracer.offset <= pivot:
        raise ValueError("Instrumented native forward missed a requested offset")
    return tracer.samples


@torch.inference_mode()
def audit(device):
    config = prior.freeze()
    data = freeze(device.index)
    if RESULT.exists():
        return prior.pinned(RESULT)
    if not data["targets"]:
        answer = {"pins": {str(LOCK): sha(LOCK)}, "gpu": device.index, "cases": []}
        write_json(RESULT, answer)
        return answer
    net, _ = prior.model(config | {"models": archive.existing_models(config)}, archive.CURRENT, device)
    ids = torch.tensor(config["edited"], device=device)
    lookup = {row["id"]: (batch["rows"], lane) for batch in config["calibration"]
              for lane, row in enumerate(batch["rows"]) if row["kind"] != "filler"}
    cases = []
    for case_id, offset in data["targets"].items():
        rows, lane = lookup[case_id]
        single = capture(net, config, [rows[lane]], 0, offset, ids)
        batch = capture(net, config, rows, lane, offset, ids)
        measured = {}
        for point in (0, offset):
            if single[point].keys() != batch[point].keys():
                raise ValueError("B1 and B4 executions exposed divergent hook stages")
            stages = {}
            for name, a in single[point].items():
                b = batch[point][name]
                if a.shape != b.shape:
                    raise ValueError(f"Logical prefix alignment broke at {name}")
                d = a.float() - b.float()
                stages[name] = {"changed": int(d.count_nonzero()), "values": a.numel(),
                                "rms": float(d.square().mean().sqrt()), "max_abs": float(d.abs().max())}
            first = next((name for name, diff in stages.items() if diff["changed"]), None)
            measured[str(point)] = {"first_changed_stage": first, "stages": stages}
        entry = {"id": case_id, "first_winner_divergence": offset, "prefill_and_pivot": measured}
        cases.append(entry)
        print(case_id, {point: v["first_changed_stage"] for point, v in measured.items()}, flush=True)
    output = {"pins": {str(LOCK): sha(LOCK)}, "gpu": device.index, "cases": cases}
    write_json(RESULT, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    options = parser.parse_args()
    with prior.gpu_lease(options.gpu) as device:
        audit(device)
