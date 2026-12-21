"""Run complete native requests on the newest qualified 32B checkpoint."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import bench_olmo32b_packed_gain_runtime as packed
import bench_olmo32b_static_refit_teacher_runtime as placed
import olmo32b_exact_shared_output_rows as release
from olmo32b_exact_shared_runtime import ExactSharedRuntime


base, shared, native = release.base, release.shared, packed.native
OUTPUT = release.REPORT / "split_request_runtime"
PACKAGE = release.OUT / release.ROLE
COMMON = release.REPORT.parent
PG19 = COMMON / "joint_anchor_complement/sequential_gains/pg19_b1_and_shrink_split_decoder/protocol.json"
C4 = COMMON / "balanced_local_basis/spectral_partition/split_decoder_graph/protocol.json"
ARMS = ("teacher_a", "teacher_b", "native_a", "native_b", "split", "split_head")
ROTATED = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = (*ROTATED, *(tuple(reversed(row)) for row in ROTATED))


def freeze(out, devices):
    qualified = release.REPORT / "outcome.json"
    manifest_path = PACKAGE / release.MANIFEST
    manifest = base.read(manifest_path)
    if base.read(qualified) != {"selected": release.ROLE, "independent_pass": True,
                                "original_utility": "pass", "finished": True}:
        raise ValueError("The runtime task requires the fully qualified physical checkpoint")
    if manifest["physical_parameters"] != release.TARGET or native.STEPS != 24:
        raise ValueError("Unexpected physical budget or number of actual host deliveries")
    tokenizers = (PACKAGE / "tokenizer.json", base.SOURCE / "tokenizer.json")
    if shared.sha256(tokenizers[0]) != shared.sha256(tokenizers[1]):
        raise ValueError("The teacher and student use different logical token IDs")
    pg, = base.read(PG19)["requests"]
    c4 = base.read(C4)["case"]
    cases = {"pg19_b1_3584": {"ids": [pg["ids"]], "documents": [pg["document"]]},
             "c4_b2_1280": {"ids": c4["ids"], "documents": c4["documents"]}}
    if [list(map(len, item["ids"])) for item in cases.values()] != [[3584], [1280, 1280]]:
        raise ValueError("A previously frozen real prompt changed shape")
    sources = (Path(__file__), Path("scripts/olmo32b_exact_shared_runtime.py"), Path(release.__file__),
               Path(packed.__file__), Path(native.__file__), Path(placed.__file__),
               Path("scripts/open_olmo32b_cached_packed_gain.py"),
               Path("scripts/olmo32b_single_split_decoder.py"), Path("scripts/olmo32b_split_decoder_graph.py"),
               Path("src/drydistill/compact_gqa_prefill_epilogue.py"), Path("src/drydistill/olmo_rope.py"),
               qualified, release.REPORT / "final_exact_score_audit.json", manifest_path, PG19, C4,
               base.SOURCE / "source.json", base.SOURCE / release.first.INDEX, *tokenizers)
    plan = {"checkpoint": str(PACKAGE), "physical_parameters": release.TARGET, "teacher": str(base.SOURCE),
            "teacher_parameters": 32_233_522_176, "devices": list(map(str, devices)), "split_after_layer": 32,
            "cases": cases, "steps": native.STEPS, "orders": [list(v) for v in ORDERS], "draws": 20000,
            "seed": 20261220, "aa_bound_pct": 5, "primary": "request_ms", "precision": "deterministic BF16 SDPA",
            "scope": "Packed native paths are exact reference. Resident timing compares full teacher A/A, "
                     "same student native with once-expanded gains A/A, exact split decoder and same split decoder "
                     "with an additional exact output-head capture. Run 24 actual greedy host deliveries per lane.",
            "source_sha256": {str(path): shared.sha256(path) for path in sources}}
    lock = out / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan or (out / "outcome.json").exists():
            raise ValueError("Use a fresh path for a different or complete runtime experiment")
    else:
        shared.save(lock, plan)
    return plan


def counts_for(batch, arm):
    layers, outputs = 64, native.STEPS
    pair = (outputs - 1) * layers
    if arm not in ("split", "split_head"):
        return (0,) * 9
    return (layers, 0, 0, *(pair if batch == n else 0 for n in (1, 1, 2, 2)),
            *(outputs if arm == "split_head" and batch == n else 0 for n in (1, 2)))


def summary(rows, plan):
    rng = np.random.default_rng(plan["seed"])
    result = {}
    for metric in native.MEASURES:
        values = [{arm: row["arms"][arm][metric] for arm in ARMS} for row in rows]
        for row in values:
            for group in ("teacher", "native"):
                row[group] = (row[group + "_a"] + row[group + "_b"]) / 2
        pairs = (("teacher_a", "teacher_b"), ("native_a", "native_b"), ("split", "native"),
                 ("split", "teacher"), ("split_head", "native"), ("split_head", "teacher"),
                 ("split_head", "split"))
        contrasts = {f"{left}_vs_{right}": native.bootstrap_percent(
            [100 * (row[left] / row[right] - 1) for row in values], rng, plan["draws"]) for left, right in pairs}
        result[metric] = {"median_ms": {key: median(row[key] for row in values) for key in values[0]},
                          "paired_percent": contrasts, "aa_pass": all(
                              max(map(abs, contrasts[f"{g}_a_vs_{g}_b"]["ci95_pct"])) <= plan["aa_bound_pct"]
                              for g in ("teacher", "native"))}
    return result


@torch.inference_mode()
def run(out, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(out, devices)
    started = perf_counter()
    student = release.load_candidate(PACKAGE, devices)
    print("Qualified exact shared-row checkpoint loaded", flush=True)
    with patch.object(native, "SPLIT", (32,)):
        teacher = native.allocate(base.SOURCE, devices)
    receipt = placed.physical_receipt({"student": student, "teacher": teacher}, devices)
    receipt["total_load_seconds"] = perf_counter() - started
    for name, key in (("student", "physical_parameters"), ("teacher", "teacher_parameters")):
        if receipt["models"][name]["parameters"] != plan[key]:
            raise ValueError("Runtime physical parameter budget changed")
    shared.save(out / "residency.json", receipt)
    parity, rounds, results = {}, {}, {}
    requests = {key: torch.tensor(item["ids"], device=devices[0]) for key, item in plan["cases"].items()}
    with shared.olmo_layer_rope(student), shared.olmo_layer_rope(teacher):
        packed_ref = {key: (packed.full_prompt_logits(student, prefix), native.stream(student, prefix, devices, audit=True))
                      for key, prefix in requests.items()}
        before, start = native.resident(devices), perf_counter()
        runtime = ExactSharedRuntime(student)
        native.synchronize(devices)
        shared.save(out / "setup.json", {"seconds": perf_counter() - start, "added_cuda_allocated_by_device": {
            str(d): second - first for d, first, second in zip(devices, before, native.resident(devices), strict=True)}})

        def request(arm, prefix, audit=False):
            model = teacher if arm.startswith("teacher") else student
            batch = prefix.shape[0]
            counts = runtime.counts
            context = runtime.active(batch, readout=arm == "split_head") if arm in ("split", "split_head") else nullcontext()
            with context:
                result = native.stream(model, prefix, devices, audit=audit)
            changes = tuple(a - b for a, b in zip(runtime.counts, counts, strict=True))
            if changes != counts_for(batch, arm):
                shared.save(out / "coverage_failure.json", {"arm": arm, "actual": changes,
                                                            "required": counts_for(batch, arm)})
                raise ValueError("A timed request did not use its frozen kernel path")
            result[0]["dispatch"] = changes
            return result

        for key, prefix in requests.items():
            prompt_gold, stream_gold = packed_ref.pop(key)
            proof = {}
            for arm in ("native_a", "split", "split_head"):
                context = runtime.active(prefix.shape[0], readout=arm == "split_head") if arm != "native_a" else nullcontext()
                with context:
                    prompt_probe = packed.full_prompt_logits(student, prefix)
                if prompt_gold != prompt_probe:
                    raise ValueError(f"Full logical prefill logits changed for {key}, {arm}")
                captured = request(arm, prefix, audit=True)
                proof[arm] = native.check_exact(stream_gold, captured) | {"full_prefill_logits": prompt_probe}
                del captured
            teacher_a = request("teacher_a", prefix, audit=True)
            teacher_b = request("teacher_b", prefix, audit=True)
            proof["teacher_aa"] = native.check_exact(teacher_a, teacher_b)
            expected = {"teacher": teacher_a[0]["delivered"], "student": stream_gold[0]["delivered"]}
            del teacher_a, teacher_b, stream_gold
            parity[key] = proof
            shared.save(out / "parity.json", parity)
            print(key, "full native prefill, request logits, all layers KV and deliveries bitwise exact", flush=True)
            for arm in ARMS:
                request(arm, prefix)
            rows = []
            for order in ORDERS:
                trial = {}
                for arm in order:
                    row, _ = request(arm, prefix)
                    if row["delivered"] != expected["teacher" if arm.startswith("teacher") else "student"]:
                        raise ValueError("A timed request changed greedy IDs")
                    trial[arm] = row
                rows.append({"order": order, "arms": trial})
                print(key, len(rows), {arm: round(v["request_ms"], 2) for arm, v in trial.items()}, flush=True)
            rounds[key] = rows
            results[key] = summary(rows, plan)
            shared.save(out / "rounds.json", rounds)
            shared.save(out / "result.json", results)
    shared.save(out / "outcome.json", {"all_shapes_exact": True, "parameters": release.TARGET,
                                       "protocol_sha256": shared.sha256(out / "protocol.json"),
                                       "result_sha256": shared.sha256(out / "result.json"),
                                       "parity_sha256": shared.sha256(out / "parity.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs=2, type=int, default=(5, 6))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.gpus[0] == args.gpus[1] or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use two distinct GPUs and CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as leases:
        for gpu in sorted(args.gpus):
            lease = leases.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, [torch.device(f"cuda:{g}") for g in args.gpus])
