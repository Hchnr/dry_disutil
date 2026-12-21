"""Try more parallel short projection tiles without changing admitted native reductions."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_rank384_projection_transfer as transfer
import bench_olmo3_rank384_short_projection_queue as earlier
import bench_olmo3_rank384_unique_prefill as original
import bench_olmo3_slot_projection_dispatch as registry
import bench_olmo_paired_parent_real_attention as matched
import numpy as np
import pynvml
import torch
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, trace

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary
from drydistill.olmo3_slot_projection_dispatch import ProjectionPlan
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope

SOURCE = Path("reports/query_compact/olmo3_rank384_short_projection_queue")
HELD = Path("reports/query_compact/olmo3_rank384_direct_fold_queue")
TILES = ((64, 64), (64, 128), (128, 64))
ARMS = ("teacher_cta", "student_registered", "student_small")


def freeze(args):
    source, held = SOURCE / args.domain, HELD / args.domain
    for path in (source, held):
        outcome = original.read(path / "outcome.json")
        if not outcome["exact"] or any(sha256(path / f) != h for f, h in outcome["pins"].items()):
            raise ValueError("Expected the qualified short geometry and held-original parity archives")
    earlier_scope, hold = (original.read(x / "protocol.json") for x in (source, held))
    assert earlier_scope["models"] == hold["models"]
    n = sorted(earlier_scope["registered_lengths"])[:2]
    qualified = original.read(source / "qualification.json")["lengths"]
    base = {str(k): qualified[str(k)]["adaptive"] for k in n}
    if any(x["kind"] != "parallel" for v in base.values() for x in v.values()):
        raise ValueError("This short-tile combination is restricted to independently folded planes")
    calibrations = {str(k): earlier_scope["calibration"][str(k)] for k in n}
    docs = [q for q in hold["queue"] if len(q["prompt"]) in n]
    if len(docs) != 4 or {q["id"] for q in docs}.intersection(x["id"] for x in calibrations.values()):
        raise ValueError("Expected two independently held documents for each short length")
    pins = {str(f): sha256(f) for f in (Path(__file__), Path("scripts/olmo3_slot_small_projection.cu"),
                                        Path(registry.__file__), source / "qualification.json",
                                        source / "protocol.json", held / "protocol.json", held / "outcome.json",
                                        args.binary, args.rms)}
    p = {"domain": args.domain, "gpu": args.gpu, "docs": docs, "qualification": calibrations,
         "native_launches": {str(k): {name: v["native"] for name, v in qualified[str(k)]["trials"].items()} for k in n},
         "baseline": base, "models": hold["models"], "pins": pins,
         "orders": [list(ARMS[i % 3:] + ARMS[:i % 3]) for i in range(6)],
         "scope": "Same native K split, tensor instruction and ordered fold. Compare smaller M/N tiling against "
                  "already registered projection or native fallback on independent activities, then check two distinct "
                  "held prompts per shape against each physical weight's full native outputs and cache."}
    file = args.output / "protocol.json"
    if file.exists():
        if original.read(file) != p:
            raise ValueError("Small-tile protocol changed")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save(file, p)
    return p


def qualify(args, p, device, rms, exclusive):
    w = transfer.checked_weight(matched.CANDIDATE, p["models"]["student"], device)
    runtime = Rank8SlotPrefillRotary(w.model, rms)
    model = SimpleNamespace(prefill=lambda ids, _: w.model(ids, use_cache=True, logits_to_keep=1))
    weights = registry.projection_weights(runtime)
    names = {v.data_ptr(): name for name, v in weights.items()}
    kernel = BoundedSlotProjectionKernel(args.binary, device, transfer.CAP)
    rng = torch.Generator(device=device).manual_seed(registry.SEED + 31)
    result = {}
    with olmo_layer_rope(w.model):
        for size, doc in p["qualification"].items():
            exclusive()
            ids = torch.tensor([doc["prompt"]], device=device)
            frames, _ = registry.collect(model, runtime, ids, names)
            random = torch.randn((1, int(size), 4096), generator=rng, device=device, dtype=torch.bfloat16)
            random *= torch.exp2(torch.randint(-7, 8, (1, int(size), 1), generator=rng, device=device).float())
            qualified = {}
            evidence = {}
            for name, (hidden, native) in frames.items():
                old = p["baseline"][size].get(name)
                recorded = ProjectionPlan(**old["plan"]) if old else None
                old_plan = (recorded,) if recorded else registry.designs(p["native_launches"][size][name])
                variants = sorted({replace(plan, tile_m=m, tile_n=n) for plan in old_plan for m, n in TILES},
                                  key=lambda x: tuple(asdict(x).values()))
                if not variants:
                    continue
                weight = weights[name]
                control = (partial(kernel.project, hidden, weight, recorded) if recorded
                           else partial(torch.nn.functional.linear, hidden, weight))
                native_random = torch.nn.functional.linear(random, weight)
                tried, accepted = [], []
                for proposal in variants:
                    project = partial(kernel.project, hidden, weight, proposal)
                    bad = registry.check(project(), native)
                    row = {"plan": asdict(proposal), "different_real": bad}
                    tried.append(row)
                    if bad:
                        continue
                    bad = registry.check(kernel.project(random, weight, proposal), native_random)
                    row["different_random"] = bad
                    if bad:
                        continue
                    times = registry.local_times(control, project)
                    row["existing_route_pair"] = times
                    if times["relative_pct"] <= -5:
                        accepted.append((times["candidate_us"], proposal))
                evidence[name] = tried
                if accepted:
                    best = min(accepted, key=lambda item: item[0])[1]
                    qualified[name] = {"kind": "parallel", "plan": asdict(best)}
            result[size] = {"selected": qualified, "trials": evidence}
            exclusive()
            save(args.output / "qualification.json", {"protocol_sha256": sha256(args.output / "protocol.json"),
                                                     "sizes": result})
            print(args.domain, size, len(qualified), "improve existing exact dispatch", flush=True)


def serve(args, p, device, rms, exclusive):
    path = args.output / "qualification.json"
    receipt = original.read(path)
    if receipt["protocol_sha256"] != sha256(args.output / "protocol.json"):
        raise ValueError("Short retile selection used another physical scope")
    selection = {n: v["selected"] for n, v in receipt["sizes"].items()}
    if not any(selection.values()):
        save(args.output / "outcome.json", {"exact_candidates": 0, "qualification_sha256": sha256(path)})
        return
    roles = {"teacher": "teacher", "student": matched.CANDIDATE}
    models = {r: transfer.checked_weight(k, p["models"][r], device) for r, k in roles.items()}
    kernel = BoundedSlotProjectionKernel(args.binary, device, transfer.CAP)
    cpu_docs = [(torch.tensor([r["prompt"]], dtype=torch.long, pin_memory=True),
                 torch.tensor(r["continuation"], device=device).reshape(original.STEPS - 1, 1, 1)) for r in p["docs"]]
    with ExitStack() as live:
        for w in models.values():
            live.enter_context(olmo_layer_rope(w.model))
        dense = SharedSlotPrefillRotary(models["teacher"].model, rms, dense=True)
        compact = Rank8SlotPrefillRotary(models["student"].model, rms)
        base = earlier.Dispatch(compact, p["baseline"], {"parallel": kernel})
        small = earlier.Dispatch(compact, {n: v | selection[n] for n, v in p["baseline"].items()}, {"parallel": kernel})
        widths = {w.data_ptr(): w.shape[0] for w in base.weights.values()}
        kernel.reserve(max(kernel.workspace_elements(n, widths[pointer], plan)
                           for route in (base, small) for (pointer, n), (_, plan) in route.choices.items()))
        scopes = {"teacher_cta": dense.active, "student_registered": partial(transfer.active, compact, base),
                  "student_small": partial(transfer.active, compact, small)}
        cases, proofs = {}, {}
        for n in (int(x) for x in p["qualification"]):
            seed = torch.ones((1, n), dtype=torch.long, pin_memory=True)
            ids = matched.prior.common.upload(seed, device)
            stages = {role: matched.Graph(w, seed, seed) for role, w in models.items()}
            cases[n] = {a: original.Variant(stages[a.split("_")[0]], ids, f) for a, f in scopes.items()}
        for i, (cpu, suffix) in enumerate(cpu_docs):
            n = cpu.shape[1]
            ids = matched.prior.common.upload(cpu, device)
            proofs[i] = {}
            for role, weight in models.items():
                for mode, fixed in (("fixed", suffix), ("free", None)):
                    weight.install(False)
                    native = matched.prior.native_trace(weight.model, ids, fixed)
                    weight.install(True)
                    for arm in (x for x in ARMS if x.startswith(role + "_")):
                        g = cases[n][arm]
                        proof = parity_trace(native, trace(weight.model, g.prefill, g.decode, cpu, fixed))
                        proofs[i].setdefault(arm, {})[mode] = proof
                        if not matched.proof_ok(proof, 1, n):
                            save(args.output / "failed_parity.json", proofs)
                            raise ValueError("The short-tile held activation changed native outputs or effective cache")
            save(args.output / "parity.json", proofs)
            exclusive()
        rows = []
        for order in p["orders"]:
            arms = {}
            for arm in order:
                exclusive()
                records = []
                for i, (cpu, suffix) in enumerate(cpu_docs):
                    r = cases[cpu.shape[1]][arm].measure(cpu, suffix)
                    if r["ids"] != proofs[i][arm]["fixed"]["old_ids"]:
                        raise ValueError("Real measured delivery changed")
                    records.append(r)
                exclusive()
                arms[arm] = {"records": records, "ttft_sum_ms": sum(v["ttft_ms"] for v in records),
                             "request_sum_ms": sum(v["wall_ms"] for v in records)}
            rows.append({"order": order, "arms": arms})
            save(args.output / "rounds.json", rows)
    rng = np.random.default_rng(serving.SEED)
    result = {}
    for key in ("ttft_sum_ms", "request_sum_ms"):
        times = {a: [r["arms"][a][key] for r in rows] for a in ARMS}
        result[key] = {"median": {a: median(v) for a, v in times.items()},
                       "paired": {f"student_small_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(times["student_small"], times[b], strict=True)], rng)
                           for b in ARMS[:2]}}
    save(args.output / "result.json", result)
    names = ("protocol.json", "qualification.json", "parity.json", "rounds.json", "result.json")
    save(args.output / "outcome.json", {"exact": True, "workspace_bytes": kernel.workspace.nbytes,
                                       "pins": {f: sha256(args.output / f) for f in names}})


@torch.inference_mode()
def run(args):
    p = freeze(args)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.empty(1, device=device)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    owner = [r.pid for r in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]

    def exclusive():
        if len(owner) != 1 or [r.pid for r in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)] != owner:
            raise RuntimeError("Small-tile measurements require an exclusive H100 context")

    try:
        exclusive()
        rms = SharedRMSRoPE(args.rms, device, cooperative=True)
        (qualify if args.qualify else serve)(args, p, device, rms, exclusive)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("pg19", "c4"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--rms", type=Path, required=True)
    parser.add_argument("--qualify", action="store_true")
    run(parser.parse_args())
