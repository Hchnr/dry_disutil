"""Validate short-first immediate delivery on the mixed-length queue against FIFO."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_wave as wave
import numpy as np
import torch
from bench_olmo3_slot_prefill_matched_dense import DenseCacheAudit

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_prefill_priority import SerialSlotPrefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

ARMS = ("teacher_fifo", "teacher_priority", "student_fifo", "student_priority")


def freeze(args):
    plan, catalog = bounded.ready(args)
    previous = json.loads((args.baseline / "protocol.json").read_text())
    receipt = json.loads((args.baseline / "outcome.json").read_text())
    if (not receipt["exact"] or previous["requests"] != plan["requests"] or previous["capacity"] != plan["capacity"]
            or any(sha256(args.baseline / k) != v for k, v in receipt["pins"].items())):
        raise ValueError("The mixed-length baseline and its prior exact receipt are required")
    trims = previous["mixed_prefix_trim_by_request"]
    requests = [dict(row, prompt=row["prompt"][i:]) for i, row in zip(trims, plan["requests"], strict=True)]
    plan["mixed_prefix_trim_by_request"] = trims
    plan["timing_orders"] = [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)]
    plan["scope"] += (" The same one-pool graph bank serves both FIFO and short-first admission within each model. "
                      "Each selected request delivers a CPU-visible token before submission of the next. The mixed "
                      "panel, FIFO slot allocation, eager fallback, decode and model kernels are unchanged.")
    plan["sha256"] |= {str(p): sha256(p) for p in (
        Path(__file__), Path(wave.__file__), args.baseline / "protocol.json", args.baseline / "outcome.json",
        Path("src/drydistill/olmo3_slot_prefill_priority.py"), Path("src/drydistill/olmo3_slot_prefill_pool.py"),
        args.registry / "qualification.json",
    )}
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan)
    return plan, catalog, requests


def summarize(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = (("student_priority", "student_fifo"), ("teacher_priority", "teacher_fifo"),
             ("student_priority", "teacher_priority"))
    stats = {}
    for key in wave.METRICS:
        values = {arm: [row["arms"][arm][key] for row in rows] for arm in ARMS}
        stats[key] = {"median": {arm: median(v) for arm, v in values.items()},
                      "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                          [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                          for a, b in pairs}}
    return stats


@torch.inference_mode()
def run(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    plan, catalog, requests = freeze(args)
    examples = {len(r["prompt"]): torch.tensor([r["prompt"]], device=device) for r in reversed(plan["requests"])}
    inputs = [torch.tensor([r["prompt"]], device=device) for r in requests]
    teacher = serving.load_checkpoint(serving.TEACHER, device)
    student = serving.load_checkpoint(serving.STUDENT, device)
    counts = [sum(p.numel() for p in model.parameters()) for model in (teacher, student)]
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("The qualified teacher/student did not load")
    with ExitStack() as live:
        for model in (teacher, student):
            live.enter_context(olmo_layer_rope(model))
        dense = StaticDecoder(teacher, serving.BATCH, plan["capacity"], packed=False)
        thin = fusion.SameDecode(student, serving.BATCH, plan["capacity"])
        services = {"teacher": serving.SlotService(dense, serving.FlashPrefillLayer),
                    "student": serving.SlotService(thin, _DirectPrefillLayer)}
        services["student"].compact_prefill = epilogue.CompactOlmo3SlotPrefillRotary(student)
        dispatch, _ = bounded.attach(args, plan, catalog, services["student"])
        owner = torch.cuda.current_stream(device)
        methods, proofs, expected = {}, {}, {}
        for role, service in services.items():
            dense_role = role == "teacher"
            runtime = DenseOlmo3SlotPrefillRotary if dense_role else epilogue.CompactOlmo3SlotPrefillRotary
            bank = wave.make_bank(owner, owner, examples, runtime, service, None if dense_role else dispatch)
            fifo = methods[f"{role}_fifo"] = SerialSlotPrefill(bank, short_first=False)
            priority = methods[f"{role}_priority"] = SerialSlotPrefill(bank, short_first=True)
            memory = {}
            audit = DenseCacheAudit if dense_role else fusion.SlotCacheAudit
            original = audit(service, requests, inputs, memory, verify=False)
            reference = wave.run_queue(service, fifo, requests, inputs, audit=original)
            verified = audit(service, requests, inputs, memory, verify=True)
            candidate = wave.run_queue(service, priority, requests, inputs, audit=verified)
            count = wave.match(reference, candidate)
            if memory or original.counts != verified.counts or reference[0]["arrival_routes"] != candidate[0]["arrival_routes"]:
                raise ValueError("Priority changed slots or effective cache coverage")
            expected[role] = candidate[0]["output_ids"]
            proofs[role] = {"exact_logits": count, "exact_ids": candidate[0]["delivered"], "cache": verified.counts}
            save(args.output / "parity.json", proofs)
            print(role, "exact full queue", count, candidate[0]["delivered"], flush=True)

        rows = []
        for order in plan["timing_orders"]:
            arms = {}
            for arm in order:
                role = arm.split("_")[0]
                record, _ = wave.run_queue(services[role], methods[arm], requests, inputs)
                if record["output_ids"] != expected[role]:
                    raise ValueError("Timing changed delivered IDs")
                arms[arm] = record
            rows.append({"order": order, "arms": arms})
            save(args.output / "rounds.json", rows)
            print(len(rows), {a: [round(r[k], 2) for k in ("first_wave_first_ms", "first_wave_median_ms", "total_ms")]
                             for a, r in arms.items()}, flush=True)
        save(args.output / "result.json", summarize(rows))
        names = ("protocol.json", "dispatch.json", "parity.json", "rounds.json", "result.json")
        save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                           "pins": {k: sha256(args.output / k) for k in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    run(parser.parse_args())
