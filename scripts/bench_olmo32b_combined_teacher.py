"""Test the exact combined 32B runtime directly against the resident full teacher."""

import argparse
import fcntl
import itertools
import os
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median
from time import monotonic

import bench_olmo32b_quartet_resident as resident
import export_olmo32b_quartet_standalone as release
import numpy as np
import torch
from bench_olmo_bpe_native import gpu_snapshot
from tokenizers import Tokenizer

from drydistill.compact_pair_prefill import CompactPairPrefill
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import interval
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

REPORT = resident.REPORT / "combined_teacher"
ARMS = ("teacher_a", "teacher_b", "student_native", "student_combined")
PROMPT_GROUPS = 3
REPEATS = len(resident.ORDERS)
CLASSES = ("c4_b2_1280", "pg19_b1_4608")


def freeze(devices):
    original = resident.REPORT / "protocol.json"
    exact = resident.REPORT / "combined_qk_stream/result.json"
    baseline = resident.info(original)
    if (baseline["placement"] != [str(device) for device in devices]
            or baseline["split_after_layer"] != list(resident.SPLIT)
            or baseline["standalone_sha256"] != sha256(release.DEFAULT_PACKAGE / "standalone.json")
            or any(not resident.info(exact)["cases"][k]["request_ms"]["confirmed_lower"]["prefill_and_decode"]
                   for k in CLASSES)):
        raise ValueError("The placement and evidence must match the preregistered qualified student")
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    requests = {}
    for case in baseline["requests"]:
        source, length, batch = Path(case["source"]), case["length"], len(case["ids"])
        if sha256(source) != case["sha256"]:
            raise ValueError("The published request source changed")
        extras = []
        used = set(case["documents"])
        for row in read_jsonl(source):
            if row["id"] in used:
                continue
            ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
            if len(ids) >= length:
                extras.append({"document": row["id"], "tokens": ids[:length]})
                used.add(row["id"])
                if len(extras) == batch * (PROMPT_GROUPS - 1):
                    break
        if len(extras) != batch * (PROMPT_GROUPS - 1):
            raise ValueError(f"Not enough distinct continuation prompts in {source}")
        groups = [{"documents": case["documents"], "ids": case["ids"]}]
        groups.extend({"documents": [q["document"] for q in block], "ids": [q["tokens"] for q in block]}
                      for start in range(0, len(extras), batch)
                      for block in (extras[start:start + batch],))
        requests[case["name"]] = {"source": str(source), "source_sha256": case["sha256"],
                                  "batch": batch, "context": length, "prompts": groups}
    plan = {"original_protocol_sha256": sha256(original), "same_weight_runtime_sha256": sha256(exact),
            "checkpoint_sha256": baseline["standalone_sha256"], "placement": baseline["placement"],
            "split_after_layer": baseline["split_after_layer"], "requests": requests,
            "arms": ARMS, "orders": [[ARMS[i] for i in order] for order in resident.ORDERS],
            "actual_deliveries": resident.STEPS, "draws": 10_000, "seed": 20261220,
            "schedule": "Include the previous prompt plus the next two complete disjoint prompt groups in each "
                        "source. Cycle the same four balanced positions within each prompt; rotate prompt order "
                        "between rounds. Compare the combined student with same-weight eager and full teacher A/B.",
            "metrics": list(resident.MEASURES),
            "scope": "All roles use native BF16 SDPA and 24 actual host token deliveries. Exact same-weight parity "
                     "for the combined route at every prompt. Sample timing rounds within each fixed prompt and "
                     "preserve the prompt counts. Require teacher A/A CI inside ±5%; assess student CI upper at "
                     "+5% for retention and below 0% for superiority. Inference refers to these prompts.",
            "hashes": {str(path): sha256(path) for path in (Path(__file__), Path(resident.__file__),
                       Path("src/drydistill/compact_pair_prefill.py"),
                       Path("src/drydistill/compact_projection_prefill.py"),
                       Path("src/drydistill/compact_projection_pair_graph.py"))}}
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists():
        raise FileExistsError(lock)
    save(lock, plan)
    return plan


def score_rows(rows, plan):
    rng = np.random.default_rng(plan["seed"])
    groups = [[r["results"] for r in rows if r["prompt"] == i] for i in range(PROMPT_GROUPS)]
    if any(len(g) != REPEATS for g in groups):
        raise ValueError("The fixed prompt-stratified timing design is incomplete")
    draws = np.column_stack([i * REPEATS + rng.integers(REPEATS, size=(plan["draws"], REPEATS))
                             for i in range(PROMPT_GROUPS)])

    def paired(ratio):
        values = 100 * (ratio - 1)
        return {"median_pct": float(np.median(values)), "ci95_pct": interval(np.median(values[draws], axis=1))}

    results = {}
    for metric in resident.MEASURES:
        a, b, eager, combined = (np.asarray([r[arm][metric] for r in itertools.chain.from_iterable(groups)])
                                 for arm in ARMS)
        teacher = (a + b) / 2
        aa = paired(a / b)
        matched = max(abs(upper) for upper in aa["ci95_pct"]) <= 5
        against_teacher = paired(combined / teacher)
        results[metric] = {"teacher_AA": aa, "teacher_comparison_qualified": matched,
                           "combined_vs_teacher": against_teacher, "native_vs_teacher": paired(eager / teacher),
                           "combined_vs_native": paired(combined / eager),
                           "passes_teacher_upper_5pct": matched and against_teacher["ci95_pct"][1] <= 5,
                           "faster_than_teacher": matched and against_teacher["ci95_pct"][1] < 0,
                           "absolute_median_ms": {arm: median(data.tolist()) for arm, data in
                                                  zip(ARMS, (a, b, eager, combined), strict=True)}}
    return results


@torch.inference_mode()
def run(devices):
    plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    free = [torch.cuda.mem_get_info(device)[0] for device in devices]
    if min(free) < 43 * 2**30:
        raise ValueError(f"Insufficient free memory for both physical checkpoints: {free}")
    start = resident.resident(devices)
    teacher = resident.allocate(release.SOURCE, devices)
    after_teacher = resident.resident(devices)
    student = resident.allocate(release.DEFAULT_PACKAGE, devices, compact=True)
    after_student = resident.resident(devices)
    save(REPORT / "memory.json", {"gpu_free_before_load": free,
                                 "teacher_allocated": [b - a for a, b in zip(start, after_teacher, strict=True)],
                                 "student_allocated": [b - a for a, b in zip(after_teacher, after_student, strict=True)],
                                 "devices": [gpu_snapshot(device) for device in devices]})
    completed = {}
    with olmo_layer_rope(teacher), olmo_layer_rope(student):
        for name in CLASSES:
            request = plan["requests"][name]
            prompts = [torch.tensor(q["ids"], device=devices[0]) for q in request["prompts"]]
            before = resident.resident(devices)
            began = monotonic()
            runtime = CompactPairPrefill(student, request["batch"])
            resident.synchronize(devices)
            setup = {"wall_ms": 1000 * (monotonic() - began), "extra_bytes":
                     [b - a for a, b in zip(before, resident.resident(devices), strict=True)]}
            golden, gates = [], []
            for prompt in prompts:
                teacher_check, _ = resident.stream(teacher, prompt, devices)
                native = resident.stream(student, prompt, devices, audit=True)
                before_replays = runtime.decode.replays
                with runtime.active():
                    optimized = resident.stream(student, prompt, devices, audit=True)
                proof = resident.check_exact(native, optimized)
                proof["combined"] = proof.pop("cached")
                proof["replays"] = runtime.decode.replays - before_replays
                if proof["replays"] != (resident.STEPS - 1) * len(student.model.layers):
                    raise ValueError("Matched combined route did not exercise all active decode graphs")
                golden.append((teacher_check["delivered"], native[0]["delivered"]))
                gates.append(proof)
                del native, optimized
            save(REPORT / f"{name}_exactness.json", {"setup": setup, "proofs": gates})
            print("Matched combined parity", name, len(gates), flush=True)
            rows = []
            for round_no, order in enumerate(plan["orders"]):
                for shift in range(PROMPT_GROUPS):
                    i = (shift + round_no) % PROMPT_GROUPS
                    record = {}
                    for arm in order:
                        model = teacher if arm.startswith("teacher_") else student
                        with runtime.active() if arm == "student_combined" else nullcontext():
                            record[arm], _ = resident.stream(model, prompts[i], devices)
                        if record[arm]["delivered"] != golden[i][int(model is student)]:
                            raise ValueError(f"The measured canonical sequence changed for {arm} at prompt {i}")
                    rows.append({"round": round_no, "prompt": i, "order": order, "results": record})
                    save(REPORT / f"{name}_rounds.json", rows)
                    print("Matched combined round", name, len(rows), flush=True)
            completed[name] = score_rows(rows, plan)
            save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "cases": completed})
            del runtime
            resident.synchronize(devices)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=3, type=int, default=(0, 2, 6))
    args = parser.parse_args()
    if len(set(args.devices)) != 3 or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use three distinct CUDA devices and set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lease = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{index}") for index in args.devices])
