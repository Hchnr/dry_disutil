"""Resume frozen paired timings after a verified full-queue parity phase."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from shutil import copy2

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_pool as pooled
import bench_olmo3_slot_prefill_wave as wave
import bench_olmo3_slot_shared_rms_rope as bench
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_prefill_priority import SerialSlotPrefill
from drydistill.olmo3_slot_prefill_rotary import CompactOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder


def audited_prefix(args):
    path = args.resume_from
    plan = json.loads((path / "protocol.json").read_text())
    parity = json.loads((path / "parity.json").read_text())
    rows = json.loads((path / "rounds.json").read_text())
    if any(sha256(Path(k)) != v for k, v in plan["sha256"].items()):
        raise ValueError("The original frozen program, checkpoint or binary changed")
    if set(parity) != {"teacher", "student"} or not 0 < len(rows) < len(plan["timing_orders"]):
        raise ValueError("Expected complete parity followed by an interrupted timing sweep")
    for witnesses in parity.values():
        if set(witnesses) != {"fused", "primed"} or any(
            p["exact_logits"] != 67_386_816 or p["exact_ids"] != 672 or
            any(x["rows"] != 16 for x in p["cache"].values()) for p in witnesses.values()
        ):
            raise ValueError("The previous run did not complete exact verification")
    for i, row in enumerate(rows):
        if row["order"] != plan["timing_orders"][i] or set(row["arms"]) != set(bench.ARMS):
            raise ValueError("A saved timing round does not follow the frozen sequence")
    return plan, rows


@torch.inference_mode()
def resume(args):
    previous, rows = audited_prefix(args)
    plan, catalog, requests = bench.freeze(args)
    current = json.loads((args.output / "protocol.json").read_text())
    if current != previous:
        raise ValueError("The new resume process needs precisely the original frozen scope")
    files = ("protocol.json", "graph_setup.json", "dispatch.json", "parity.json", "rounds.json")
    saved = {str(args.resume_from / f): sha256(args.resume_from / f) for f in files}
    save(args.output / "resume.json", {"preceding_complete_rounds": len(rows), "previous_sha256": saved,
                                      "resume_sha256": sha256(Path(__file__)),
                                      "scope": "Same graph setup after process interruption; all arms receive a new "
                                               "warm run, delivery parity against the archived prefix, and each "
                                               "remaining paired round in the original order."})
    for name in ("parity.json", "graph_setup.json"):
        copy2(args.resume_from / name, args.output / name)
    save(args.output / "rounds.json", rows)

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    inputs = [torch.tensor([row["prompt"]], device=device) for row in requests]
    known = set(plan["prior_graph_lengths"])
    extended = known | set(plan["additional_graph_lengths"])
    teacher = serving.load_checkpoint(serving.TEACHER, device)
    student = serving.load_checkpoint(serving.STUDENT, device)
    models = {"teacher": teacher, "student": student}
    counts = [sum(p.numel() for p in m.parameters()) for m in models.values()]
    if counts != [7_298_011_136, 6_925_971_456]:
        raise ValueError("The qualified teacher/student did not load")
    with ExitStack() as live:
        for model in models.values():
            live.enter_context(olmo_layer_rope(model))
        d = StaticDecoder(teacher, serving.BATCH, plan["capacity"], packed=False)
        s = fusion.SameDecode(student, serving.BATCH, plan["capacity"])
        services = {"teacher": serving.SlotService(d, serving.FlashPrefillLayer),
                    "student": serving.SlotService(s, _DirectPrefillLayer)}
        services["student"].compact_prefill = CompactOlmo3SlotPrefillRotary(student)
        dispatch, _ = bounded.attach(args, plan, {"plans": catalog}, services["student"])
        setups, methods = {}, {}
        expected_projection = sum(len(catalog.get(str(x.shape[1]), {})) for x in inputs if x.shape[1] not in known)
        for role, service in services.items():
            dense = role == "teacher"
            ctor = DenseOlmo3SlotPrefillRotary if dense else CompactOlmo3SlotPrefillRotary
            kernel = SharedRMSRoPE(args.rms_binary, device, cooperative=plan["shared_layout"][role] == "cta")
            if not kernel.supported:
                raise ValueError("The resumed engine cannot execute the pinned native epilogue")
            for mode in bench.MODES:
                runtime = (SharedSlotPrefillRotary(service.model, kernel, dense=dense) if mode == "fused"
                           else ctor(service.model))
                lengths = extended if mode == "primed" else known
                builder = partial(bench.make_bank, service, runtime, None if dense else dispatch,
                                  lengths, plan["synthetic_prime_id"])
                bank, info = pooled.build(device, builder, lambda bank: {bank.pool})
                arm = f"{role}_{mode}"
                setups[arm] = info | {"captured_lengths": sorted(lengths)}
                methods[arm] = (runtime, lengths, SerialSlotPrefill(bank, short_first=True))
        save(args.output / "resume_graph_setup.json", setups)

        def measure(arm):
            role, mode = arm.split("_")
            runtime, lengths, method = methods[arm]
            start, fused_start = dispatch.used, getattr(runtime, "fused_calls", 0)
            result, _ = wave.run_queue(services[role], method, requests, inputs)
            used, fused = dispatch.used - start, getattr(runtime, "fused_calls", 0) - fused_start
            misses = sum(x.shape[1] not in lengths for x in inputs)
            reference = rows[0]["arms"][arm]
            if (result["output_ids"] != reference["output_ids"] or result["arrival_routes"] != {
                    int(k): v for k, v in reference["arrival_routes"].items()}
                    or used != (expected_projection if role == "student" and mode != "primed" else 0)
                    or fused != (misses * len(runtime.pairs) if mode == "fused" else 0)):
                raise ValueError("The timing resume changed actual delivery or the configured fast paths")
            return result | {"graph_prefills": len(inputs) - misses, "eager_projection_calls": used,
                             "eager_fused_layers": fused}

        for arm in bench.ARMS:
            measure(arm)
        print("Warm resume verified every arm's real IDs and routing", flush=True)
        for order in plan["timing_orders"][len(rows):]:
            arms = {arm: measure(arm) for arm in order}
            rows.append({"order": order, "arms": arms})
            save(args.output / "rounds.json", rows)
            print(len(rows), {a: round(r["first_wave_median_ms"], 2) for a, r in arms.items()}, flush=True)
        save(args.output / "result.json", bench.summary(rows))
        files = (*files, "result.json", "resume.json", "resume_graph_setup.json")
        save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                           "pins": {name: sha256(args.output / name) for name in files}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    for name in ("binary", "rms-binary", "registry", "neighbors", "resume-from", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--dense-layout", choices=("warp", "cta"), default="cta")
    p.add_argument("--compact-layout", choices=("warp", "cta"), default="cta")
    p.add_argument("--rounds", type=int, default=6)
    resume(p.parse_args())
