"""Extend exact compact projection schedules to neighboring eager prefill lengths."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_prefill_wave as wave
import bench_olmo3_slot_projection_dispatch as registry
import numpy as np
import torch

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.head_major_decode import _DirectPrefillLayer
from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_prefill_priority import SerialSlotPrefill
from drydistill.olmo3_slot_projection_dispatch import ProjectionPlan
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder

ARMS = ("teacher", "student_original", "student_neighbor")
REPORT = Path("reports/query_compact/olmo3_slot_prefill_wave")


def verify_receipt(path, filename):
    receipt = json.loads((path / filename).read_text())
    pins = receipt["sha256"] if "sha256" in receipt else receipt["pins"]
    if any(sha256(path / name) != digest for name, digest in pins.items()):
        raise ValueError(f"Result inputs changed in {path}")


def frozen(args):
    plan, parent = bounded.ready(args)
    prior = REPORT / args.domain
    verify_receipt(prior, "outcome.json")
    old = json.loads((prior / "protocol.json").read_text())
    if old["requests"] != plan["requests"] or old["capacity"] != plan["capacity"]:
        raise ValueError("Expected the same previously checked delivery queue")
    lengths = {len(row["prompt"]) for row in plan["requests"]}
    trims = old["mixed_prefix_trim_by_request"]
    mixed = [dict(row, prompt=row["prompt"][i:]) for i, row in zip(trims, plan["requests"], strict=True)]
    parents = {len(row["prompt"]) - 1: len(row["prompt"])
               for i, row in zip(trims, plan["requests"], strict=True) if i == 1}
    if len(parents) != 4 or not lengths.isdisjoint(parents) or sum(trims) != 8:
        raise ValueError("Expected four neighboring shapes outside the known graph bank")
    qualify = {n: [dict(row, prompt=row["prompt"][1:]) for row in plan["qualification"]
                   if len(row["prompt"]) == old_length] for n, old_length in parents.items()}
    used = {row["id"] for row in mixed}
    if any(len(pair) != 2 or used.intersection(row["id"] for row in pair) for pair in qualify.values()):
        raise ValueError("Neighbor qualification must use separate real documents")
    sources = (Path(__file__), Path(wave.__file__), Path("src/drydistill/olmo3_slot_prefill_priority.py"),
               prior / "protocol.json", prior / "outcome.json", args.registry / "qualification.json")
    plan["sha256"] |= {str(path): sha256(path) for path in sources}
    plan["parent_shapes"] = parents
    plan["neighbor_qualification_documents"] = {n: [row["id"] for row in pair] for n, pair in qualify.items()}
    plan["mixed_prefix_trim_by_request"] = trims
    plan["prior_graph_lengths"] = sorted(lengths)
    plan["scope"] += (" Neighboring lengths remain eager misses in both arms. Try only the parent shape's existing "
                      "bounded projection plan if it is compatible with the neighbor's observed native dispatch. "
                      "Retest native BF16 on disjoint selection and held-out text plus a wide-range randomized "
                      "input. Require at least a five percent local saving and preserve the complete eager fallback. "
                      "No graph, weights, request order, or decode change on the measured path.")
    return plan, parent, mixed, qualify


@torch.inference_mode()
def qualify(args):
    plan, parent, _, selected = frozen(args)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    model = serving.load_checkpoint(serving.STUDENT, device)
    runtime = epilogue.CompactOlmo3SlotPrefillRotary(model)
    weights = registry.projection_weights(runtime)
    names = {w.data_ptr(): name for name, w in weights.items()}
    kernel = BoundedSlotProjectionKernel(args.binary, device, bounded.CAPACITY_BYTES)
    rng = torch.Generator(device=device).manual_seed(registry.SEED)
    service = SimpleNamespace(prefill=lambda ids, _: model(ids, use_cache=True, logits_to_keep=1))
    plans, evidence = {}, {}
    with olmo_layer_rope(model):
        for n, pair in sorted(selected.items()):
            inherited = parent["plans"][str(plan["parent_shapes"][n])]
            inputs = [torch.tensor([row["prompt"]], device=device) for row in pair]
            first, launches = registry.collect(service, runtime, inputs[0], names, profile=True)
            random = torch.randn((1, n, 4096), device=device, dtype=torch.bfloat16, generator=rng)
            exponents = torch.randint(-6, 7, (1, n, 1), device=device, generator=rng)
            random.mul_(torch.exp2(exponents.float()).to(torch.bfloat16))
            proofs, candidates = {}, {}
            for label, (hidden, native) in first.items():
                trial = {"outcome": "no_parent", "elements": native.numel(), "native": launches[label]}
                proofs[label] = trial
                if label not in inherited:
                    continue
                candidate = ProjectionPlan(**inherited[label])
                trial.update(plan=asdict(candidate), outcome="native_dispatch_changed")
                if candidate not in registry.designs(launches[label]):
                    continue
                weight = weights[label]
                trial["different_selection"] = registry.check(kernel.project(hidden, weight, candidate), native)
                trial["different_random"] = registry.check(kernel.project(random, weight, candidate),
                                                            torch.nn.functional.linear(random, weight))
                if trial["different_selection"] or trial["different_random"]:
                    trial["outcome"] = "inexact"
                    continue
                trial["timing"] = registry.local_times(lambda x=hidden, w=weight: torch.nn.functional.linear(x, w),
                                                       lambda x=hidden, w=weight, p=candidate: kernel.project(x, w, p))
                trial["outcome"] = "slow"
                if trial["timing"]["relative_pct"] <= -100 * registry.MIN_SPEEDUP:
                    candidates[label] = candidate
            del first, random
            holdout, _ = registry.collect(service, runtime, inputs[1], names)
            plans[n] = {}
            for label, candidate in candidates.items():
                hidden, native = holdout[label]
                differences = registry.check(kernel.project(hidden, weights[label], candidate), native)
                proofs[label].update(different_holdout=differences, outcome="inexact_holdout" if differences else "admitted")
                if not differences:
                    plans[n][label] = asdict(candidate)
            del holdout
            outcomes = Counter(row["outcome"] for row in proofs.values())
            evidence[n] = {"parent": plan["parent_shapes"][n], "outcomes": outcomes, "comparisons": proofs}
            save(args.output / "registration.json", evidence)
            print(n, dict(outcomes), flush=True)
    save(args.output / "registry.json", {"plans": plans})
    names = ("protocol.json", "registration.json", "registry.json")
    save(args.output / "qualification.json", {"sha256": {name: sha256(args.output / name) for name in names}})


def summary(rows):
    rng = np.random.default_rng(serving.SEED)
    pairs = (("student_original", "teacher"), ("student_neighbor", "teacher"),
             ("student_neighbor", "student_original"))
    out = {}
    for key in wave.METRICS:
        values = {arm: [row["arms"][arm][key] for row in rows] for arm in ARMS}
        out[key] = {"median": {arm: median(v) for arm, v in values.items()},
                    "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                        [100 * (x / y - 1) for x, y in zip(values[a], values[b], strict=True)], rng)
                        for a, b in pairs}}
    return out


@torch.inference_mode()
def measure(args):
    plan, parent, requests, _ = frozen(args)
    verify_receipt(args.neighbors, "qualification.json")
    sibling = json.loads((args.neighbors / "protocol.json").read_text())
    if (sibling["requests"] != plan["requests"] or sibling["sha256"] != plan["sha256"]
            or sibling["mixed_prefix_trim_by_request"] != plan["mixed_prefix_trim_by_request"]):
        raise ValueError("The neighboring projection registry must match the frozen runtime inputs")
    extra = json.loads((args.neighbors / "registry.json").read_text())["plans"]
    if set(extra) != {str(n) for n in plan["parent_shapes"]}:
        raise ValueError("The local registry changed the known lengths")
    plan["sha256"][str(args.neighbors / "qualification.json")] = sha256(args.neighbors / "qualification.json")
    plan["timing_orders"] = [ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)] for i in range(args.rounds)]
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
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
        compact = fusion.SameDecode(student, serving.BATCH, plan["capacity"])
        t_service = serving.SlotService(dense, serving.FlashPrefillLayer)
        s_service = serving.SlotService(compact, _DirectPrefillLayer)
        s_service.compact_prefill = epilogue.CompactOlmo3SlotPrefillRotary(student)
        dispatch, _ = bounded.attach(args, plan, {"plans": parent["plans"] | extra}, s_service)
        extended = dispatch.phases
        known = {key: value for key, value in extended.items() if key[1] in examples}
        owner = torch.cuda.current_stream(device)
        t_bank = wave.make_bank(owner, owner, examples, DenseOlmo3SlotPrefillRotary, t_service, None)
        with patch.object(dispatch, "phases", known):
            s_bank = wave.make_bank(owner, owner, examples, epilogue.CompactOlmo3SlotPrefillRotary, s_service, dispatch)
        t_method, s_method = (SerialSlotPrefill(bank, short_first=True) for bank in (t_bank, s_bank))
        expected_calls = sum(len(extra.get(str(x.shape[1]), {})) for x in inputs)
        if expected_calls == 0:
            raise ValueError("No neighboring projection was qualified for live delivery")

        def run(arm, observer=None):
            methods = (t_service, t_method) if arm == "teacher" else (s_service, s_method)
            before = dispatch.used
            with patch.object(dispatch, "phases", extended if arm == "student_neighbor" else known):
                result, logits = wave.run_queue(*methods, requests, inputs, audit=observer)
            used = dispatch.used - before
            if used != (expected_calls if arm == "student_neighbor" else 0):
                raise ValueError("Unexpected live neighboring-projection coverage")
            result.update(neighbor_eager_projections=used, graph_prefills=sum(x.shape[1] in examples for x in inputs),
                          projection_workspace_bytes=dispatch.kernel.workspace.nbytes)
            return result, logits

        memory = {}
        old = fusion.SlotCacheAudit(s_service, requests, inputs, memory, verify=False)
        original = run("student_original", old)
        new = fusion.SlotCacheAudit(s_service, requests, inputs, memory, verify=True)
        candidate = run("student_neighbor", new)
        count = wave.match(original, candidate)
        if memory or old.counts != new.counts or original[0]["arrival_routes"] != candidate[0]["arrival_routes"]:
            raise ValueError("A neighboring plan changed cache coverage or request assignment")
        expected_student = original[0]["output_ids"]
        earlier = json.loads((REPORT / args.domain / "rounds.json").read_text())
        expected_teacher = earlier["mixed"][0]["arms"]["teacher_short"]["output_ids"]
        save(args.output / "parity.json", {"exact_student_logits": count, "exact_student_ids": candidate[0]["delivered"],
                                           "cache": new.counts, "neighbor_eager_projections": expected_calls})
        print("Native vs neighbor exact", count, candidate[0]["delivered"], expected_calls, flush=True)
        rows = []
        for order in plan["timing_orders"]:
            arms = {}
            for arm in order:
                arms[arm], _ = run(arm)
                expected = expected_teacher if arm == "teacher" else expected_student
                if arms[arm]["output_ids"] != expected:
                    raise ValueError("A measured path changed actual delivery")
            rows.append({"order": order, "arms": arms})
            save(args.output / "rounds.json", rows)
            print(len(rows), {a: round(r["first_wave_median_ms"], 2) for a, r in arms.items()}, flush=True)
        save(args.output / "result.json", summary(rows))
        names = ("protocol.json", "dispatch.json", "parity.json", "rounds.json", "result.json")
        save(args.output / "outcome.json", {"exact": True, "parameters": counts,
                                           "pins": {name: sha256(args.output / name) for name in names}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(bounded.DATA), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--neighbors", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if not args.qualify and args.neighbors is None:
        parser.error("Measurement requires --neighbors")
    (qualify if args.qualify else measure)(args)
