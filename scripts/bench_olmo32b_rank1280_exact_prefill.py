"""Register zero-copy padded Q/K GEMMs and time the accepted B1 deployment."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
import gzip
import os
from pathlib import Path
import shutil
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import bench_olmo32b_rank1280_b1_split_graph as accepted
import bench_olmo32b_spectral_vector_split as serial
from drydistill import compact_gqa_prefill_epilogue as epilogue
from olmo32b_vector_split_projection import VectorSplit


resident, audit, pg = accepted.resident, accepted.audit, accepted.pg
compatibility = accepted.compatibility
SOURCE = accepted.REPORT
REPORT = SOURCE.with_name("runtime_exact_prefill_b1")
BINARY = audit.experiment.base.ROOT / "spectral_vector_split/vector_split.so"
ARMS = ("teacher_a", "teacher_b", "student_a", "student_b", "student_prefill")
CYCLE = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*CYCLE, *(tuple(reversed(x)) for x in CYCLE)) * 2
POLICY = {"random_seed": 7031, "timing_rounds": 5, "graph_replays": 6, "minimum_local_speedup": .05}


class DirectOutput(VectorSplit):
    def project(self, hidden, weight, n, tile, parts, store):
        if store == 1:
            return super().project(hidden, weight, n, tile, parts, store)
        width = (n + 7) // 8 * 8
        inner = hidden.shape[-1]
        rows = hidden.numel() // inner
        output = hidden.new_empty((*hidden.shape[:-1], width))
        workspace = torch.empty(((rows + tile - 1) // tile) * ((width + 127) // 128),
                                dtype=torch.int32, device=hidden.device)
        with torch.cuda.device(hidden.device):
            status = self.call(hidden.data_ptr(), weight.data_ptr(), output.data_ptr(), workspace.data_ptr(),
                               rows, width, inner, parts, tile, store,
                               torch.cuda.current_stream(hidden.device).cuda_stream)
        if status:
            raise RuntimeError(f"Direct vector GEMM rejected {rows}×{width}×{inner}: {status}")
        return output


def freeze(output, binary, devices):
    path = output / "protocol.json"
    if path.exists():
        raise ValueError("Preserve the earlier results and choose a fresh report directory")
    old = compatibility.accepted.base.read(SOURCE/"protocol.json")
    frozen = compatibility.accepted.base.read(compatibility.REPORT/"protocol.json")
    if (old["b1"] != frozen["b1"] or old["parameters"] != 30_805_942_528 or
            old["greedy_steps"] != resident.STEPS or len(old["b1"]["ids"]) != 3584):
        raise ValueError("This is the accepted exact rank-1280 B1 fixture")
    sources = (Path(__file__), binary, Path(serial.__file__), Path("scripts/olmo32b_vector_split_projection.py"),
               Path("scripts/olmo32b_vector_split_projection.cu"), Path(epilogue.__file__), SOURCE/"protocol.json",
               SOURCE/"parity.json", SOURCE/"result.json", Path(accepted.__file__),
               Path("scripts/olmo32b_single_split_decoder.py"), Path("scripts/olmo32b_split_decoder_graph.py"),
               Path("src/drydistill/olmo_rope.py"), compatibility.CHECKPOINT/"vocab_branch.json",
               compatibility.CHECKPOINT/"model.safetensors.index.json", pg.SOURCE/"source.json")
    plan = {**old, "devices": list(map(str, devices)), "request_orders": ORDERS, "admission": POLICY,
            "primary": "First host-delivered token on the previously fixed real B1 3,584 + 24 request",
            "controlled_paths": "Teacher native A/A, exact student static-gather/split graph A/A, same student "
                                "with pointwise prefill fusion and registered shape-matched split-K Q/K GEMM.",
            "registration": "Only the native single-launch align1 odd-width family. Compare all BF16 logical columns "
                            "on real layer input and independent seeded input. Choose fastest passing variant at 5% "
                            "minimum local improvement. Vector variant leaves aligned trailing columns unread.",
            "source_sha256": {str(p): audit.experiment.shared.sha256(p) for p in sources}}
    audit.dump(path, plan)
    return plan


def register(student, prefix, output, binary):
    weights = serial.PackedWeights(binary)
    direct = DirectOutput(binary)
    modules, frames, dispatch, first = serial.capture_real_inputs(student, prefix, output)
    archive = output / "native_trace.json"
    with archive.open("rb") as raw, gzip.open(archive.with_suffix(".json.gz"), "wb", compresslevel=2) as compressed:
        shutil.copyfileobj(raw, compressed)
    archive.unlink()
    registry, rows, random = {}, [], {}
    for name, module in modules.items():
        h, ref = frames[name]
        w = module.weight[:-1] if module.diagonal else module.weight
        n = w.shape[0]
        actual = dispatch[name]
        row = {"name": name, "width": n, "dispatch": actual, "variants": {}}
        rows.append(row)
        match = serial.NATIVE.search(actual[0]["name"]) if len(actual) == 1 else None
        if match is None or n % 2 == 0 or not actual[0]["grid"]:
            continue
        tile, parts = int(match.group(1)), actual[0]["grid"][2]
        row.update(tile=tile, split_k=parts)
        with torch.cuda.device(w.device):
            if w.device not in random:
                g = torch.Generator(device=w.device).manual_seed(POLICY["random_seed"])
                random[w.device] = torch.randn(h.shape, device=w.device, dtype=torch.bfloat16, generator=g)
            independent = random[w.device]
            independent_ref = F.linear(independent, w)
            packed = direct.packed(module.weight, n)
            candidates = []
            for label, backend, layout, store in (("scalar", direct, w, 1),
                                                  ("vector_copy", weights.backend, packed, 8),
                                                  ("vector_direct", direct, packed, 8)):
                def project(x, b=backend, a=layout, s=store):
                    return b.project(x, a, n, tile, parts, s)

                errors = {"actual": serial.bit_errors(ref, project(h)[..., :n]),
                          "independent": serial.bit_errors(independent_ref, project(independent)[..., :n])}
                entry = row["variants"][label] = {"errors": errors}
                if any(e["different"] for e in errors.values()):
                    continue
                entry["timing"] = serial.measure(lambda: F.linear(h, w), lambda: project(h), POLICY)
                if entry["timing"]["relative_pct"] <= -100*POLICY["minimum_local_speedup"]:
                    candidates.append((entry["timing"]["alternative_us"], label, backend, store))
            if candidates:
                _, row["selected"], backend, store = min(candidates)
                if store == 8:
                    weights.install(module, packed)
                registry[module.weight.data_ptr()] = (module, n, tile, parts, backend, store)
    audit.dump(output/"projection_registration.json", {"registered": len(registry), "rows": rows,"first_ids": first,
                                                           "physical_padding_bytes": weights.padding_bytes})
    print("Exact real-input geometry registered", len(registry), "of", len(rows), flush=True)
    return weights, registry


def summary(rounds, plan):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    report = {}
    for metric in resident.MEASURES:
        rows = [r["arms"] for r in rounds]
        measures = {name: [r[name][metric] for r in rows] for name in ARMS}
        for group in ("teacher", "student"):
            measures[group] = [(a+b)/2 for a,b in zip(measures[group+"_a"], measures[group+"_b"], strict=True)]
        comparisons = {}
        for a,b in (("teacher_a", "teacher_b"), ("student_a", "student_b"),
                    ("student_prefill", "teacher"), ("student_prefill", "student")):
            delta = [100*(x/y-1) for x,y in zip(measures[a],measures[b],strict=True)]
            comparisons[f"{a}_vs_{b}"] = resident.bootstrap_percent(delta, rng, plan["draws"])
        report[metric] = {"median_ms": {k:median(v) for k,v in measures.items()}, "comparisons":comparisons,
                          "aa_pass": all(max(map(abs, comparisons[f"{g}_a_vs_{g}_b"]["ci95_pct"]))
                                         <= plan["aa_bound_pct"] for g in ("teacher","student"))}
    return report


@torch.inference_mode()
def run(output, binary, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(output, binary, devices)
    start = perf_counter()
    student = pg.anchors.load(compatibility.CHECKPOINT, devices)
    print("Accepted rank-1280 weights resident", flush=True)
    with patch.object(resident, "SPLIT", (32,)):
        teacher = resident.allocate(pg.SOURCE, devices)
    physical = audit.spectral.previous.control.physical_receipt({"student":student,"teacher":teacher}, devices)
    physical["strict_load_seconds"] = perf_counter()-start
    audit.dump(output/"residency.json", physical)
    print("Both physical endpoints resident", flush=True)
    if any(physical["models"][k]["parameters"] != plan[key] for k,key in
           (("student","parameters"), ("teacher","teacher_parameters"))):
        raise ValueError("The strict-loaded parameter count changed")
    prefix = torch.tensor([plan["b1"]["ids"]],device=devices[0])
    with audit.experiment.shared.olmo_layer_rope(student), audit.experiment.shared.olmo_layer_rope(teacher):
        start = perf_counter()
        weights, registry = register(student,prefix,output,binary)
        if not registry:
            raise ValueError("No exact rank-1280 projection passed the local speed gate")
        elapsed_registration = perf_counter()-start
        start = perf_counter()
        before = resident.resident(devices)
        runtime = accepted.b1.ActiveBatch(student)
        fused = epilogue.CompactGQAPrefillEpilogue(student, runtime.gather[1].runtime)
        resident.synchronize(devices)
        audit.dump(output/"setup.json", {"registration_seconds":elapsed_registration,
                                         "runtime_setup_seconds":perf_counter()-start,
                                         "registered":len(registry),"weight_padding_bytes":weights.padding_bytes,
                                         "cuda_allocated_delta_bytes": [b-a for a,b in zip(before,resident.resident(devices),strict=True)]})
        calls = 0

        def linear(hidden, weight):
            nonlocal calls
            spec = registry.get(weight.data_ptr()) if tuple(hidden.shape) == (1,3584,5120) else None
            if spec is None:
                return F.linear(hidden, weight)
            module,n,tile,parts,backend,store = spec
            backed = weights.backings[module] if store == 8 else weight
            calls += 1
            return backend.project(hidden,backed,n,tile,parts,store)

        def request(arm, exact=False):
            is_student = arm.startswith("student")
            accelerated = arm == "student_prefill"
            start_calls, start_fused = calls, fused.calls
            with patch.object(runtime,"prefill",fused) if accelerated else nullcontext():
                previous = runtime.counts
                with ExitStack() as contexts:
                    if accelerated:
                        contexts.enter_context(patch.object(epilogue,"F",SimpleNamespace(linear=linear)))
                    if is_student:
                        contexts.enter_context(runtime.active(1,use_split=True))
                    row, state = resident.stream(student if is_student else teacher,prefix,devices,audit=exact)
                counts = tuple(b-a for a,b in zip(previous,runtime.counts,strict=True))
            expected = (64,0,0,1472,1472,0,0) if is_student else (0,)*7
            if (counts != expected or calls-start_calls != (len(registry) if accelerated else 0) or
                    fused.calls-start_fused != (64 if accelerated else 0) or row["first_eos_step_by_row"] != [None]):
                raise ValueError(f"Invalid physical path coverage in {arm}: {counts}")
            row.update(calls=counts, registered_prefill_projections=calls-start_calls)
            return row,state

        native = resident.stream(student,prefix,devices,audit=True)
        student_a = request("student_a",exact=True)
        proofs = {"student_a_vs_native":compatibility.exact_only(native,student_a)}
        student_ids = student_a[0]["delivered"]
        del native
        for arm in ("student_b","student_prefill"):
            proofs[arm] = compatibility.exact_only(student_a,request(arm,exact=True))
        del student_a
        teacher_a = request("teacher_a",exact=True)
        proofs["teacher_b"] = compatibility.exact_only(teacher_a,request("teacher_b",exact=True))
        teacher_ids = teacher_a[0]["delivered"]
        del teacher_a
        audit.dump(output/"parity.json",proofs)
        print("Full BF16 logits, effective KV and all delivered IDs checked", flush=True)

        def timed(arm):
            row,_ = request(arm)
            if row["delivered"] != (student_ids if arm.startswith("student") else teacher_ids):
                raise ValueError("Timing observed a changed greedy sequence")
            return row

        audit.dump(output/"warmups.json",{arm:timed(arm) for arm in ARMS})
        rounds = []
        for order in ORDERS:
            rows = {arm:timed(arm) for arm in order}
            rounds.append({"order":order,"arms":rows})
            audit.dump(output/"rounds.json",rounds)
            print(len(rounds),{arm:round(row["ttft_ms"],2) for arm,row in rows.items()},flush=True)
        audit.dump(output/"result.json",summary(rounds,plan))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=REPORT)
    cli.add_argument("--binary",type=Path,default=BINARY)
    opts = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    opts.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for gpu in (5,6):
            lease = locks.enter_context((audit.experiment.base.ROOT.parent/f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(opts.output,opts.binary,[torch.device("cuda:5"),torch.device("cuda:6")])
