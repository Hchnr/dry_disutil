"""Measure the proven exact vocabulary paths independently of whole-step CUDA capture."""

import argparse
import os
import statistics
import time
from pathlib import Path

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import (CONTEXTS, GENERATED, REPORT, ROUNDS, STATS, WARMUPS, freeze, load, measure,
                                           parity, read, row_storage, wall_token_trace)
from bench_qwen15b_vocab_runtime import interval

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_subspace_runtime import CapturedLastOnlyOutput, LastOnlySubspaceOutput, SingleTokenSubspaceInput

ARMS = ("teacher", "same_body_exact_vocabulary", "native_subspace", "fused_vocabulary", "compiled_vocabulary")
LATENCY_GATE = 5.0
PAIRS = tuple((k, j) for k in ARMS[3:] for j in ARMS[:3]) + ((ARMS[4], ARMS[3]), (ARMS[2], ARMS[1]))
REPORT = REPORT / "exact_vocabulary"


@torch.inference_mode()
def run(args, base, tokens, lock):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != base["configuration"]["cublas_workspace"]:
        raise ValueError("This comparison retains the originally fixed CUDA policy")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    teacher, exact, student = load(base, device)
    original_input, original_head = student.get_input_embeddings(), student.lm_head
    fixed_input = SingleTokenSubspaceInput(original_input)
    fused = LastOnlySubspaceOutput(original_head)
    storage = {name: {"weight_bytes": row_storage(model)[0], "with_buffers_bytes": row_storage(model)[1]}
               for name, model in zip(ARMS[:3], (teacher, exact, student), strict=True)}
    torch.cuda.synchronize(device)
    allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    start = time.perf_counter()
    captured = CapturedLastOnlyOutput(fused)
    torch.cuda.synchronize(device)
    extra = {"capture_wall_ms": 1000 * (time.perf_counter() - start),
             "allocated_bytes": torch.cuda.memory_allocated(device) - allocated,
             "additional_pool_reserved_bytes": torch.cuda.memory_reserved(device) - reserved}
    report = {"protocol_sha256": sha256(lock), "device_start": gpu_snapshot(device), "storage": storage,
              "capture_overhead": extra, "cases": []}

    def choose(arm):
        if arm == ARMS[0]:
            return teacher
        if arm == ARMS[1]:
            return exact
        embed = original_input if arm == ARMS[2] else fixed_input
        output = {ARMS[2]: original_head, ARMS[3]: fused, ARMS[4]: captured}[arm]
        student.set_input_embeddings(embed)
        student.set_output_embeddings(output)
        return student

    compression_ids = base["diagnostic_encoded_lowrank_ids"]
    actual_inputs = torch.tensor(compression_ids, device=device).reshape(-1, 1, 1)
    checks = []
    for token in actual_inputs:
        ref, nxt = original_input(token), fixed_input(token)
        checks.append(bool(ref.view(torch.int16).equal(nxt.view(torch.int16))))
    if not all(checks):
        raise ValueError("Original low-rank input embedding changed")
    report["actual_compressed_single_token_embeddings_bitwise"] = len(checks)
    for lang, words in tokens.items():
        for n in CONTEXTS:
            prefix = torch.tensor([words[:n]], device=device)
            suffix = torch.tensor(words[n:n + GENERATED - 1], device=device).reshape(-1, 1, 1)
            ref = choose(ARMS[2])
            forced = wall_token_trace(ref, prefix, suffix)
            free = wall_token_trace(ref, prefix, None)
            proof = {"native_ones": parity(forced, wall_token_trace(ref, prefix, suffix, True))}
            for role in ARMS[3:]:
                model = choose(role)
                proof[role] = {"forced": parity(forced, wall_token_trace(model, prefix, suffix)),
                               "free": parity(free, wall_token_trace(model, prefix, None))}
            check = (proof["native_ones"], *(row for arm in ARMS[3:] for row in proof[arm].values()))
            passed = all(row["positions"] == row["bitwise_positions"] and row["same_ids"]
                         and row["same_final_cache_layers"] == row["total_cache_layers"] for row in check)
            case = {"language": lang, "context": n, "proof": proof, "exact": passed}
            report["cases"].append(case)
            if not passed:
                save(args.report / "results.json", report)
                raise ValueError("The optimized vocabulary path changed original exact B1 results")
            del forced, free
            # Each of the two routes alternates with both baselines as an intact request.
            rows = []
            for i in range(WARMUPS + ROUNDS):
                direction = ARMS if (i // len(ARMS)) % 2 == 0 else ARMS[::-1]
                offset = (i + len(report["cases"])) % len(direction)
                order = direction[offset:] + direction[:offset]
                row = {"order": order, **{arm: measure(choose(arm), prefix, suffix, None, device) for arm in order}}
                if any(row[a]["ids"] != row[ARMS[2]]["ids"] for a in ARMS[3:]):
                    raise ValueError("A timed fused request changed original predictions")
                if i >= WARMUPS:
                    rows.append(row)
            comparisons = {}
            for a, b in PAIRS:
                comparisons[f"{a}_vs_{b}"] = {}
                for metric in STATS:
                    changes = [100 * (row[a][metric] / row[b][metric] - 1) for row in rows]
                    comparisons[f"{a}_vs_{b}"][metric] = {"percent": statistics.median(changes),
                                                        "ci95": interval(changes, base["bootstrap"])}
            case.update(rows=rows, comparisons=comparisons,
                        medians={arm: {k: statistics.median(r[arm][k] for r in rows) for k in STATS} for arm in ARMS})
            save(args.report / "results.json", report)
            print("Exact vocabulary full request", lang, n,
                  {a: round(v["wall_ms"], 3) for a, v in case["medians"].items()}, flush=True)
    report["device_end"] = gpu_snapshot(device)
    report["request_latency_gate"] = {arm: {
        ref: all(r["comparisons"][f"{arm}_vs_{ref}"]["wall_ms"]["ci95"][1] <= LATENCY_GATE for r in report["cases"])
        for ref in ARMS[:2]} for arm in ARMS[3:]}
    save(args.report / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", default="cuda:7", choices=("cuda:7",))
    args = parser.parse_args()
    base, inputs = freeze(args)
    old = REPORT.parent
    if read(old / "protocol.json") != base:
        raise ValueError("This replay must retain all original bitwise proof and request inputs")
    preregistered = {"original_protocol_sha256": sha256(old / "protocol.json"),
                     "original_failed_whole_decode_proof_sha256": sha256(old / "results.json"),
                     "arms": list(ARMS), "pairs": [list(pair) for pair in PAIRS], "measured_rounds": ROUNDS,
                     "ttft_and_bulk_remaining": True,
                     "additional_control": "fixed single-input and Triton output merge, eager kernel submission",
                     "maximum_paired_request_upper_percent": LATENCY_GATE, "code_sha256": sha256(__file__)}
    lock = args.report / "protocol.json"
    args.report.mkdir(parents=True, exist_ok=True)
    if lock.exists() and read(lock) != preregistered:
        raise ValueError("Changed only-vocabulary replay arms or scoring")
    if not lock.exists():
        save(lock, preregistered)
    if args.action == "run":
        if (args.report / "results.json").exists():
            raise ValueError("Use a fresh path for a new execution")
        run(args, base, inputs, lock)
