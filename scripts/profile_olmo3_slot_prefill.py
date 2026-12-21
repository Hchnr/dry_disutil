"""Attribute the short-budget OLMo 3 slot-prefill gap on the deployed paths."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import bench_olmo3_ragged_slot_delivery as benchmark
import torch
from transformers.models.olmo3 import modeling_olmo3

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import HeadMajorDecoder, _DirectPrefillLayer
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

REPORT = Path("reports/query_compact/olmo3_ragged_slot_delivery")


class Profile:
    def __init__(self, service):
        self.service = service
        self.running_qk = 0
        self.events = defaultdict(list)

    @contextmanager
    def mark(self, name):
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        try:
            yield
        finally:
            b.record()
            self.events[name].append((a, b))

    def call(self, name, original):
        def wrapper(*args, **kwargs):
            qk = name == "qk_projection"
            self.running_qk += qk
            try:
                with self.mark(name):
                    return original(*args, **kwargs)
            finally:
                self.running_qk -= qk
        return wrapper

    @contextmanager
    def active(self):
        def linear(*args, **kwargs):
            if self.running_qk:
                with self.mark("qk_native_gemm"):
                    return native_linear(*args, **kwargs)
            return native_linear(*args, **kwargs)

        native_linear = torch.nn.functional.linear
        model = self.service.model
        with ExitStack() as scope:
            def patch_call(obj, key, group):
                scope.enter_context(patch.object(obj, key, self.call(group, getattr(obj, key))))

            for block in model.model.layers:
                a = block.self_attn
                for name, group in (("q_proj", "qk_projection"), ("k_proj", "qk_projection"),
                                    ("q_norm", "qk_rms"), ("k_norm", "qk_rms"),
                                    ("v_proj", "value_projection"), ("o_proj", "attention_output")):
                    patch_call(getattr(a, name), "forward", group)
                patch_call(block.mlp, "forward", "ffn")
            patch_call(self.service.layers[0][0].__class__, "update", "cache_write")
            patch_call(torch.nn.functional, "scaled_dot_product_attention", "sdpa")
            patch_call(modeling_olmo3, "apply_rotary_pos_emb", "rope")
            patch_call(model.lm_head, "forward", "readout")
            scope.enter_context(patch.object(torch.nn.functional, "linear", linear))
            yield

    def collect(self):
        parts = {name: sum(a.elapsed_time(b) for a, b in events) for name, events in self.events.items()}
        if "qk_projection" in parts:
            parts["qk_non_gemm"] = parts["qk_projection"] - parts["qk_native_gemm"]
        return parts


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    torch.use_deterministic_algorithms(True)
    source = REPORT / f"{args.domain}_restore" / "protocol.json"
    plan = json.loads(source.read_text())
    lengths = sorted({len(row["prompt"]) for row in plan["requests"]})
    chosen_lengths = {lengths[i] for i in (0, 2, 5, 7)}
    prompts = []
    for row in plan["requests"]:
        length = len(row["prompt"])
        if length in chosen_lengths:
            prompts.append((row["id"], torch.tensor([row["prompt"]], device=device, dtype=torch.long)))
            chosen_lengths.remove(length)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save(out / "protocol.json", {"device": str(device), "comparison": str(source),
                                   "comparison_sha256": sha256(source), "script_sha256": sha256(Path(__file__)),
                                   "prompts": [{"id": name, "length": ids.shape[1]} for name, ids in prompts],
                                   "controls": "Original full teacher and exact row-restore student. Same BF16 "
                                               "slot prefill classes and native SDPA as timed deployment. "
                                               "Instrumented NV event sums are diagnostic; clean wall is separate.",
                                   "repeats": 4})
    models = {name: benchmark.load_checkpoint(checkpoint, device) for name, checkpoint in
              (("teacher", benchmark.TEACHER), ("student", benchmark.STUDENT))}
    teacher = StaticDecoder(models["teacher"], benchmark.BATCH, plan["capacity"], packed=False)
    student = HeadMajorDecoder(models["student"], benchmark.BATCH, plan["capacity"], skip_empty=True)
    services = {"teacher": benchmark.SlotService(teacher, benchmark.FlashPrefillLayer),
                "student": benchmark.SlotService(student, _DirectPrefillLayer)}
    family = CompactPrefillRows(models["student"])
    output = {}
    for identity, ids in prompts:
        clean, traced = defaultdict(list), defaultdict(list)
        qk_tokens = []
        for i in range(5):
            order = ("teacher", "student") if i % 2 == 0 else ("student", "teacher")
            for role in order:
                service = services[role]
                with olmo_layer_rope(service.model), family.active() if role == "student" else nullcontext():
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    result = service.prefill(ids, slot=0)
                    selected = int(result.argmax(-1).item())
                    torch.cuda.synchronize(device)
                    wall = 1000 * (perf_counter() - start)
                    if i == 0:
                        continue
                    clean[role].append(wall)
                    trace = Profile(service)
                    with trace.active():
                        actual = service.prefill(ids, slot=0)
                    torch.cuda.synchronize(device)
                    if int(actual.argmax(-1).item()) != selected or not benchmark.bitwise(
                            result.contiguous(), actual.contiguous()):
                        raise ValueError(f"Instrumentation changed logits for {identity}, {role}")
                    qk_tokens.append((role, selected))
                    traced[role].append(trace.collect())
        row = {"prompt_length": ids.shape[1], "clean_wall_ms": clean, "instrumented_events_ms": traced,
               "verification_ids": qk_tokens}
        row["median_event_ms"] = {
            role: {name: median(i[name] for i in rows) for name in rows[0]}
            for role, rows in traced.items()
        }
        output[identity] = row
        save(out / "profile.json", output)
        print(args.domain, ids.shape[1],
              {name: round(median(each), 3) for name, each in clean.items()}, row["median_event_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(benchmark.DATA), required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
