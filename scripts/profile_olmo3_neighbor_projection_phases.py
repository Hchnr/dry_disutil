"""Trace native Q/K, cache, and FFN stages for the first five mixed requests."""

import json
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_wave as wave
import torch

from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary, _DensePair
from drydistill.olmo3_slot_prefill_rotary import CompactOlmo3SlotPrefillRotary, _SlotPair
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder


@contextmanager
def markers(model, layer):
    qk = {
        getattr(a, n).weight.data_ptr()
        for b in model.model.layers
        for a in [b.self_attn]
        for n in ("q_proj", "k_proj")
    }

    def wrap(original, group):
        @wraps(original)
        def run(*args, **kwargs):
            with torch.cuda.nvtx.range(group(*args, **kwargs) if callable(group) else group):
                return original(*args, **kwargs)

        return run

    update = layer.update

    @wraps(update)
    def cache(*args, **kwargs):
        with torch.cuda.nvtx.range("phase.kv"), patch.object(
            torch.Tensor, "contiguous", wrap(torch.Tensor.contiguous, "phase.kv_contiguous")
        ):
            return update(*args, **kwargs)

    with ExitStack() as stack:
        for block in model.model.layers:
            stack.enter_context(patch.object(block.mlp, "forward", wrap(block.mlp.forward, "phase.ffn")))
        stack.enter_context(
            patch.object(
                torch.nn.functional,
                "linear",
                wrap(
                    torch.nn.functional.linear,
                    lambda a, w, *b, **kw: "phase.qk_gemm" if w.data_ptr() in qk else "phase.other_linear",
                ),
            )
        )
        stack.enter_context(
            patch.object(
                torch.nn.functional,
                "scaled_dot_product_attention",
                wrap(torch.nn.functional.scaled_dot_product_attention, "phase.sdpa"),
            )
        )
        stack.enter_context(patch.object(layer, "update", cache))
        stack.enter_context(patch.object(_SlotPair, "normalized", wrap(_SlotPair.normalized, "phase.qk")))
        stack.enter_context(patch.object(_DensePair, "project_q", wrap(_DensePair.project_q, "phase.qk")))
        yield


@torch.inference_mode()
def run(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    owner = torch.cuda.current_stream(device)
    plan, catalog = bounded.ready(args)
    prior = Path("reports/query_compact/olmo3_slot_prefill_wave") / args.domain / "protocol.json"
    trims = json.loads(prior.read_text())["mixed_prefix_trim_by_request"]
    args.output.mkdir(exist_ok=False, parents=True)
    teacher = serving.load_checkpoint(serving.TEACHER, device)
    student = serving.load_checkpoint(serving.STUDENT, device)
    with olmo_layer_rope(teacher), olmo_layer_rope(student):
        old = StaticDecoder(teacher, serving.BATCH, plan["capacity"], packed=False)
        small = fusion.SameDecode(student, serving.BATCH, plan["capacity"])
        d = serving.SlotService(old, serving.FlashPrefillLayer)
        s = serving.SlotService(small, _DirectPrefillLayer)
        s.compact_prefill = CompactOlmo3SlotPrefillRotary(student)
        dispatch, _ = bounded.attach(args, plan, catalog, s)
        examples = {
            len(r["prompt"]): torch.tensor([r["prompt"]], device=device) for r in reversed(plan["requests"])
        }
        banks = {
            "teacher": wave.make_bank(owner, owner, examples, DenseOlmo3SlotPrefillRotary, d, None),
            "student": wave.make_bank(owner, owner, examples, CompactOlmo3SlotPrefillRotary, s, dispatch),
        }
        jobs = sorted(
            (
                (torch.tensor([r["prompt"][trims[i] :]], device=device), i)
                for i, r in enumerate(plan["requests"][: serving.BATCH])
            ),
            key=lambda x: x[0].shape[1],
        )
        for bank in banks.values():
            for x, i in jobs[:5]:
                bank(x, i).argmax(-1).item()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for x, i in jobs[:5]:
            for role, model, layer in (
                ("teacher", teacher, serving.FlashPrefillLayer),
                ("student", student, _DirectPrefillLayer),
            ):
                n = x.shape[1]
                with (
                    markers(model, layer),
                    torch.cuda.nvtx.range(f"item.{role}.{n}.{'graph' if n in examples else 'eager'}"),
                ):
                    y = banks[role](x, i).argmax(-1).item()
                print(role, n, y, flush=True)
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    for n in ("registry", "binary", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    run(p.parse_args())
