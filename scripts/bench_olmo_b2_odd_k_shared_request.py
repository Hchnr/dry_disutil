"""Measure the exact 15-layer odd-K replacement with an in-block teacher A/A control."""

import argparse
import fcntl
import gc
import itertools
import json
import random
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic, perf_counter, time_ns
from unittest.mock import patch

import bench_olmo_b2_odd_k_dispatch_family as all_layers
import confirm_olmo_b2_shared_pad64_fresh as sampling
import numpy as np
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.qwen_vocab_subspace_runtime import without_eos

bench = all_layers.bench
decode, anchor, matched, long = bench.decode, bench.anchor, bench.matched, bench.long
ROOT = all_layers.ROOT / "shared_request"
LOCK = ROOT / "protocol.json"
GPU = 5
SEED = 202612192109
LABELS = ("teacher_a", "teacher_b", "old_student", "all15_student")
STAGES = ("first_batch_wall_ms", "full_wall_ms", "increment_wall_ms",
          "first_batch_cuda_ms", "full_cuda_ms", "increment_cuda_ms")


def freeze(binary):
    if LOCK.exists():
        plan = json.loads(LOCK.read_text())
        for p, digest in plan["sources"].items():
            if sha256(Path(p)) != digest:
                raise ValueError(f"Frozen shared request input changed: {p}")
        if str(binary) != plan["engine"]:
            raise ValueError("The K engine binary differs from the frozen binary")
        return plan

    source = all_layers.freeze(binary)
    exact_receipt = all_layers.ROOT / "serial_cutlass_gpu5/result.json"
    exact = json.loads(exact_receipt.read_text())
    if (exact["protocol_sha256"] != sha256(all_layers.LOCK) or not exact["real_projection_gate"]
            or not exact["local_speed_gate"] or not exact["bitwise_gate"] or len(source["layer_plan"]) != 15):
        raise ValueError("The shared request trial requires the frozen exact 15-layer engine")
    previous_fresh = sampling.freeze()
    origin = sampling.padded.freeze()
    exclusions = {f"approx_previous_{k}": v for k,v in previous_fresh["cases"].items()}
    exclusions |= {f"exact_previous_{k}": v for k,v in source["cases"].items()}
    with patch.object(sampling, "NAMESPACE", "olmo-exact-15-odd-k-shared-request-v1"):
        cases, archived = sampling.select(origin | {"documents": origin["documents"] | exclusions})
    orders = [list(order) for order in itertools.permutations(LABELS)]
    random.Random(SEED).shuffle(orders)
    files = (Path(__file__), Path(sampling.__file__), sampling.LOCK, sampling.padded.LOCK,
             Path(all_layers.__file__), all_layers.LOCK, exact_receipt, binary,
             Path(anchor.__file__), Path(decode.__file__), sampling.prior.C4_LOCK, sampling.prior.PG_MANIFEST,
             sampling.current.PG)
    plan = {"sources": source["source_sha256"] | archived | {str(p): sha256(p) for p in files},
            "engine": str(binary), "cases": cases, "models": source["models"], "layer_plan": source["layer_plan"],
            "policy": source["policy"], "readiness": source["readiness"],
            "scope": "Shared-load full-request engineering comparison. Always keep the original low-interference "
                     "decision separate from the A/A falsification and descriptive latency results.",
            "comparators": {"teacher_a": "Original dense teacher with native attached prefill and bulk decode graph.",
                            "teacher_b": "The identical physical teacher object and the identical graph as teacher_a.",
                            "old_student": "The exact signed prefill and native-order decode mean student.",
                            "all15_student": "Same student plus the registered 15 odd-K prefill replacements."},
            "run": "Check forced, swapped, and free full BF16 logits, delivered IDs, and occupied KV on each same "
                   "weight before measuring. Then time each model's actual greedy continuation for 31 increments "
                   "after the two first IDs. Both roles use the same stop masking, graph scopes, CPU prompt input, "
                   "active lengths, and first-batch and bulk host delivery boundaries.",
            "orders": orders, "warmup_orders": [orders[-1], orders[-2]],
            "bootstrap_seed": SEED + 1, "bootstrap_replicates": 10000, "moving_block_size": 4,
            "aa_margin_percent": 5.,
            "aa_test": "For first-batch and full request separately, ordinary and four-block moving bootstrap "
                       "95% A/A ratio intervals must both lie within ±5% for descriptive control qualification. "
                       "Separately report whether A/A rejects zero for either interval. Report every measured "
                       "block without load filtering.",
            "descriptive_reference_upper_pct": 5., "stages": list(STAGES)}
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, plan)
    return plan


class Candidate(bench.REFERENCE):
    engine = None
    dispatch_specs = None

    @contextmanager
    def active(self):
        weights = {id(self.pairs[i].weights[1]): spec for i, spec in self.dispatch_specs.items()}
        with super().active(), self.engine.active(weights):
            yield


def make_graphs(teacher, student, cpu, mirror, plan):
    out = {"teacher": anchor.HandoffGraph(teacher, cpu, mirror, plan["policy"], attached=True)}
    for role, factory in (("original", bench.REFERENCE), ("grouped", Candidate)):
        with patch.object(anchor, "CompactOlmo3B2Pairs", factory):
            out[role] = anchor.HandoffGraph(student, cpu, mirror, plan["policy"], attached=True)
    return out


def measure(graph, cpu):
    device = graph.model.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    memory = torch.cuda.memory_allocated(device)
    begin, first, finish = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    begin.record()
    start = perf_counter()
    prefill = graph.prefill(cpu)
    token = without_eos(prefill.logits, graph.model.config.eos_token_id)
    first.record()
    first_ids = token.flatten().tolist()
    first_done = perf_counter()
    _, tail = graph.decode.replay(prefill, token, None)
    finish.record()
    ids = first_ids + tail.flatten().tolist()
    done = perf_counter()
    return {"first_batch_wall_ms": (first_done - start) * 1000, "full_wall_ms": (done - start) * 1000,
            "increment_wall_ms": (done - first_done) * 1000, "first_batch_cuda_ms": begin.elapsed_time(first),
            "full_cuda_ms": begin.elapsed_time(finish), "increment_cuda_ms": first.elapsed_time(finish),
            "request_peak_extra_bytes": torch.cuda.max_memory_allocated(device) - memory, "ids": ids}


def summarize(rows, plan):
    count, n = len(rows), plan["bootstrap_replicates"]
    generator = np.random.default_rng(plan["bootstrap_seed"])
    indices = generator.integers(count, size=(n, count))
    length = plan["moving_block_size"]
    starts = generator.integers(count, size=(n, (count + length - 1) // length))
    moving = ((starts[..., None] + np.arange(length)) % count).reshape(n, -1)[:, :count]
    result = {}
    for field in STAGES:
        samples = {r: np.array([b["requests"][r][field] for b in rows]) for r in LABELS}
        samples["teacher_mean"] = (samples["teacher_a"] + samples["teacher_b"]) * .5
        compared = {}
        for a,b in (("teacher_b", "teacher_a"), ("old_student", "teacher_mean"),
                    ("all15_student", "teacher_mean"), ("all15_student", "old_student")):
            delta = samples[a] - samples[b]
            ratio = 100 * delta / samples[b]
            ci = np.quantile(np.median(ratio[indices], axis=1), [.025, .975])
            followed = np.quantile(np.median(ratio[moving], axis=1), [.025, .975])
            compared[f"{a}_vs_{b}"] = {"paired_median_pct": float(np.median(ratio)),
                                        "ci95_pct": ci.tolist(), "moving_ci95_pct": followed.tolist(),
                                        "mean_delta_ms": float(delta.mean()),
                                        "mean_delta_ci95_ms": np.quantile(delta[indices].mean(1), [.025, .975]).tolist()}
        aa = compared["teacher_b_vs_teacher_a"]
        margin = plan["aa_margin_percent"]
        qualified = all(-margin <= x[0] <= x[1] <= margin for x in (aa["ci95_pct"], aa["moving_ci95_pct"]))
        control_drift = any(x[1] < 0 or x[0] > 0 for x in (aa["ci95_pct"], aa["moving_ci95_pct"]))
        whole = compared["all15_student_vs_teacher_mean"]
        result[field] = {"median_ms": {a: float(np.median(v)) for a,v in samples.items()},
                         "paired": compared, "aa_within_margin": qualified,
                         "aa_drift_detected": control_drift,
                         "descriptive_teacher_upper_within_5pct": max(
                             whole["ci95_pct"][1], whole["moving_ci95_pct"][1]
                         ) <= plan["descriptive_reference_upper_pct"]}
    return result


def timing(graphs, cpu, proof, plan, out):
    roles = {"teacher_a": "teacher", "teacher_b": "teacher", "old_student": "original", "all15_student": "grouped"}
    rows = []
    fields = "timestamp,index,memory.free,utilization.gpu,utilization.memory,power.draw,clocks.sm"
    gpu_csv = out / "gpu.csv"
    raw = out / "rounds.jsonl"
    with gpu_csv.open("x") as gpu_log, raw.open("x") as file, subprocess.Popen(
        ["stdbuf", "-oL", "nvidia-smi", "-i", str(GPU), "--format=csv,noheader,nounits",
         f"--query-gpu={fields}", "-l", "1"], stdout=gpu_log, stderr=subprocess.STDOUT, text=True
    ) as observer, long.process_samples(GPU, out / "nvml_process_samples.jsonl"):
        try:
            for i, order in enumerate(plan["warmup_orders"] + plan["orders"]):
                row = {"order": order, "round_started_epoch_ns": time_ns(), "requests": {}}
                for label in order:
                    role = roles[label]
                    t = monotonic()
                    request = measure(graphs[role], cpu)
                    if request["ids"] != proof[role]["free_reentered"]["old_ids"]:
                        raise ValueError("A timed free continuation diverged from its same-weight exact proof")
                    row["requests"][label] = request | {"start_monotonic":t, "end_monotonic":monotonic()}
                row["round_finished_epoch_ns"] = time_ns()
                if i >= len(plan["warmup_orders"]):
                    rows.append(row)
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                    file.flush()
                    if len(rows) % 8 == 0:
                        print("completed true shared blocks", len(rows), flush=True)
        finally:
            observer.terminate()
    return summarize(rows, plan) | {"raw_sha256": {str(f.name): sha256(f) for f in
                                                     (gpu_csv, raw, out / "nvml_process_samples.jsonl")}}


@torch.inference_mode()
def run(plan, binary):
    old, current = long.old, long.current
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{GPU}.lease")
    with lease.open("r+") as fd, patch.object(old, "GPU", GPU):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = ROOT / "result.json"
        if result.is_file():
            raise FileExistsError(result)
        with patch.object(old, "LOCK", LOCK):
            ready = old.readiness(ROOT / "readiness.json", plan["readiness"])
        if ready["minimum_free_mib"] < plan["readiness"]["minimum_free_mib"] or any(
                row["name"] != "NVIDIA H100 80GB HBM3" for row in ready["samples"]):
            raise RuntimeError("The shared comparison still requires the original H100 and free capacity")
        old.validate(old.freeze())
        device = torch.device(f"cuda:{GPU}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        role = old.ROLES[1]
        teacher = current.Weight("teacher", plan["models"]["teacher"], device)
        student = current.Weight(role, plan["models"][role], device)
        Candidate.engine = bench.SegmentReplay(binary)
        Candidate.dispatch_specs = {int(i): tuple(spec) for i, spec in plan["layer_plan"].items()}
        archive = {"protocol_sha256": sha256(LOCK), "formal_low_interference_qualified": ready["eligible"],
                   "shared_comparisons": {}}
        with ExitStack() as ctx, decode.use_signed_rotary_restore():
            ctx.enter_context(olmo_layer_rope(teacher.model))
            ctx.enter_context(olmo_layer_rope(student.model))
            for cohort, case in plan["cases"].items():
                out = ROOT / cohort
                out.mkdir(exist_ok=False)
                cpu, suffix = current.tensor_inputs(case, 2, device)
                mirror = cpu.flip(0).contiguous().pin_memory()
                graphs = make_graphs(teacher,student,cpu,mirror,plan)
                exact, proof = matched.proof(graphs,cpu,suffix,case["length"])
                row = {"bitwise_gate": exact, "proof": proof,
                       "capture": {k: g.creation for k,g in graphs.items()},
                       "before_timing": old.snapshot(), "processes_before_timing": old.processes()}
                archive["shared_comparisons"][cohort] = row
                save(result, archive)
                print(cohort, "exact", exact, flush=True)
                if exact:
                    row["timed"] = timing(graphs, cpu, proof, plan, out)
                    row["after_timing"] = old.snapshot()
                    row["processes_after_timing"] = old.processes()
                    save(result, archive)
                    print(cohort, {k: row["timed"][k] for k in ("first_batch_wall_ms", "full_wall_ms")}, flush=True)
                del graphs
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--binary", type=Path,
                     default=Path("/tmp/dry_disutil_20261218/olmo_odd_k_segments/segment_replay.so"))
    args = cli.parse_args()
    locked = freeze(args.binary)
    print("shared request lock", sha256(LOCK), flush=True)
    if args.action == "run":
        run(locked, args.binary)
