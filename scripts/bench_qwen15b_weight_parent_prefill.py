"""Decompose Qwen first-token latency and test one exact, synchronization-free prefill input."""

import argparse
import os
import time
from itertools import permutations
from pathlib import Path
from statistics import median

import torch

from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import parity, row_storage
from bench_qwen15b_vocab_runtime import interval
import bench_qwen15b_weight_parent_runtime as original
from compression_nll import load_checkpoint
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE, prepared_student
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_parent_prefill_input import parent_prefill_embeddings
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_vocab_subspace_runtime import without_eos
from scripts.ifeval_run import verify


OUT = original.BASE / "exact_parent_prefill"
B1 = original.BASE / "exact_parent_long_input"
B2 = original.BASE / "exact_parent_batch2_input"
DEVICE = torch.device("cuda:7")
WORKSPACE = ":4096:8"
ROLES = ("teacher", "student_native_prefill", "student_hinted_prefill")
ORDERS = tuple(permutations(ROLES))
STAGES = ("embedding", "body", "head", "selection")


def freeze():
    base = original.checked()
    b1, b2 = read(B1 / "protocol.json"), read(B2 / "protocol.json")
    if not read(B1 / "result.json")["gate_passed"] or not read(B2 / "result.json")["all_teacher_wall_gates_passed"]:
        raise ValueError("The staged B1 and B2 decode paths did not already qualify")
    table = read(Path(base["student"]["path"]) / "mapping.json")
    rows, exact = table["tail_to_prototype"], table["physical_size"]
    s = b1["archived_case"]
    cases = [{"name": "b1_ru_320", "context": s["context"], "documents": [s["document"]], "ids": [s["ids"][:s["context"]]]}]
    for r in b2["timed_cases"]:
        cases.append({"name": f"b2_{r['name']}", "context": r["context"], "documents": r["documents"],
                      "ids": [t[:r["context"]] for t in r["ids"]]})
    mix, = [r for r in b2["parity_only_cases"] if r["name"] == "c4_ru_mixed"]
    cases.append({"name": "b2_c4_ru_320_mixed", "context": mix["context"], "documents": mix["documents"],
                  "ids": [t[:mix["context"]] for t in mix["ids"]]})
    for c in cases:
        c["low_rank_prefix_counts"] = [sum(rows[i] >= exact for i in line) for line in c["ids"]]
    if not any(cases[-1]["low_rank_prefix_counts"]):
        raise ValueError("A real mixed prefix is required to exercise the native compact bf16 GEMM")
    paths = (Path(__file__), original.LOCK, RECEIPT, B1 / "protocol.json", B1 / "result.json", B2 / "protocol.json", B2 / "result.json",
             original.BASE / "construction.json", Path("scripts/prepare_qwen15b_weight_parent_runtime.py"),
             Path("src/drydistill/qwen_parent_prefill_input.py"), Path("src/drydistill/qwen_parent_residual_kernel.py"),
             Path("src/drydistill/qwen_vocab_subspace.py"))
    result = {"source_sha256": {str(p): sha256(p) for p in paths}, "staged_state_sha256": sha256(STATE), "cases": cases,
              "teacher": base["teacher"], "student": base["student"], "device": str(DEVICE), "bootstrap": base["bootstrap"],
              "workspace": WORKSPACE, "orders": [list(order) for i in range(3) for order in (ORDERS if i % 2 == 0 else ORDERS[::-1])],
              "stage_orders": [list(x) for x in ORDERS], "threshold_ttft_upper_pct": 5,
              "scope": "Preexisting device-side token delivery boundary, same tokenized CPU input is available to all arms. "
                       "The hinted arm includes CPU positions, pinned-index allocation/copy and exact BF16 input inside timing. "
                       "Full native vocab logits, first IDs and occupied 28-layer KV checked before stage and ordinary TTFT timings. "
                       "Stage events diagnose input, transformer body, last-only head, and argmax. Uninstrumented first-delivery "
                       "18 matched rotations form the actual TTFT gate, keeping the same teacher SDPA and dtype."}
    p = OUT / "protocol.json"
    OUT.mkdir(exist_ok=True)
    if p.exists() and read(p) != result:
        raise ValueError("The one fixed prefill experiment changed its inputs or selection")
    if not p.exists():
        save(p, result)
    return result


def deliver(ids):
    return [ids.item()] if ids.numel() == 1 else ids.flatten().tolist()


def input_for(role, net, tokens, host, logical):
    if role == "student_hinted_prefill":
        return parent_prefill_embeddings(net.get_input_embeddings(), tokens, host, logical)
    return net.get_input_embeddings()(tokens)


def plain(role, net, tokens, host, logical):
    if role == "student_hinted_prefill":
        embed = input_for(role, net, tokens, host, logical)
        return net(inputs_embeds=embed, use_cache=True, logits_to_keep=1)
    return net(input_ids=tokens, use_cache=True, logits_to_keep=1)


def staged(role, net, tokens, host, logical, profile):
    stamps = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if profile else None
    host_issue = {}
    if stamps:
        torch.cuda.synchronize(DEVICE)
        t0 = time.perf_counter()
        stamps[0].record()
    embed = input_for(role, net, tokens, host, logical)
    if stamps:
        host_issue["embedding_call_ms"] = 1000 * (time.perf_counter() - t0)
        stamps[1].record()
    body = net.model(inputs_embeds=embed, use_cache=True)
    if stamps:
        stamps[2].record()
    logits = net.lm_head(body.last_hidden_state[:, -1:])
    if stamps:
        stamps[3].record()
    ids = without_eos(logits, net.config.eos_token_id)
    if stamps:
        stamps[4].record()
        exposed = deliver(ids)
        host_issue["total_staged_wall_ms"] = 1000 * (time.perf_counter() - t0)
        return {**host_issue, "device_ms": {name: stamps[i].elapsed_time(stamps[i+1]) for i, name in enumerate(STAGES)},
                "ids": exposed}
    return to_trace(logits, ids, body.past_key_values, tokens.shape)


def to_trace(logits, ids, cache, shape):
    if (logits.shape != (shape[0], 1, 151936) or logits.dtype != torch.bfloat16 or not logits.isfinite().all()
            or ids.shape != (shape[0], 1) or cache.get_seq_length() != shape[1] or len(cache.layers) != 28):
        raise ValueError("The prefill changed full vocabulary, first IDs or occupied batch cache")
    return logits.unsqueeze(0), ids.unsqueeze(0), cache


def time_plain(role, net, tokens, host, logical):
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    initial = torch.cuda.memory_allocated(DEVICE)
    start = time.perf_counter()
    a.record()
    answer = plain(role, net, tokens, host, logical)
    ids = without_eos(answer.logits, net.config.eos_token_id)
    b.record()
    got = deliver(ids)
    return {"ttft_ms": 1000 * (time.perf_counter() - start), "ttft_cuda_ms": a.elapsed_time(b), "ids": got,
            "request_peak_extra_bytes": torch.cuda.max_memory_allocated(DEVICE) - initial}


def match(expected, current):
    t = parity(expected, current)
    return t, t["bitwise_positions"] == 1 and t["same_ids"] and t["same_final_cache_layers"] == 28


@torch.inference_mode()
def run(plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use the existing deterministic workspace")
    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    result = OUT / "result.json"
    if result.exists():
        raise FileExistsError(result)
    path = Path(plan["teacher"]["path"])
    for f, digest in plan["teacher"]["sha256"].items():
        verify(path / f, digest)
    teacher = load_checkpoint(path, DEVICE)
    student = prepared_student(plan["student"], str(DEVICE))
    student.set_output_embeddings(FusedParentResidualOutput(student.get_output_embeddings(), True).eval())
    logical = student.get_input_embeddings().logical_rows.cpu().tolist()
    models = {"teacher": teacher, "student_native_prefill": student, "student_hinted_prefill": student}
    proof, completed = {}, []
    for case in plan["cases"]:
        name, host = case["name"], case["ids"]
        tokens = torch.tensor(host, device=DEVICE)
        def actual(role):
            m = models[role]
            out = plain(role, m, tokens, host, logical)
            return to_trace(out.logits, without_eos(out.logits, m.config.eos_token_id), out.past_key_values, tokens.shape)
        teacher_native, student_native = actual("teacher"), actual("student_native_prefill")
        expected_ids = {role: deliver((teacher_native if role == "teacher" else student_native)[1]) for role in ROLES}
        roles = {}
        for role in ROLES:
            ref = teacher_native if role == "teacher" else student_native
            direct, verified = match(ref, actual(role))
            separated, stage_verified = match(ref, staged(role, models[role], tokens, host, logical, False))
            roles[role] = {"normal_entry": direct, "staged_entry": separated, "passed": verified and stage_verified}
        proof[name] = roles
        save(OUT / "parity_receipt.json", {"protocol_sha256": sha256(OUT / "protocol.json"), "cases": proof})
        if not all(p["passed"] for p in roles.values()):
            save(result, {"protocol_sha256": sha256(OUT / "protocol.json"), "parity": proof, "qualified": False, "cases": completed})
            return
        del teacher_native, student_native, ref

        before = gpu_snapshot(DEVICE)
        stage_rows = []
        for order in plan["stage_orders"]:
            block = {role: staged(role, models[role], tokens, host, logical, True) for role in order}
            if any(block[role]["ids"] != expected_ids[role] for role in ROLES):
                raise ValueError("Instrumented execution delivered different first IDs")
            stage_rows.append({"order": order, "values": block})
        medians = {role: {**{s: median(x["values"][role]["device_ms"][s] for x in stage_rows) for s in STAGES},
                          "host_embedding_call_ms": median(x["values"][role]["embedding_call_ms"] for x in stage_rows)} for role in ROLES}

        timings = []
        for i, order in enumerate([*ORDERS[:2], *plan["orders"]]):
            block = {role: time_plain(role, models[role], tokens, host, logical) for role in order}
            if any(block[role]["ids"] != expected_ids[role] for role in ROLES):
                raise ValueError("Ordinary TTFT timing delivered different first IDs")
            if i >= 2:
                timings.append({"order": list(order), "values": block})

        contrasts = {}
        for a, b in ((ROLES[2], ROLES[1]), (ROLES[2], ROLES[0]), (ROLES[1], ROLES[0])):
            out = {}
            for field in ("ttft_ms", "ttft_cuda_ms"):
                d = [100 * (s["values"][a][field] / s["values"][b][field] - 1) for s in timings]
                out[field] = {"median_pct": median(d), "ci95_pct": interval(d, plan["bootstrap"])}
            contrasts[f"{a}_vs_{b}"] = out
        upper = contrasts[f"{ROLES[2]}_vs_{ROLES[0]}"]["ttft_ms"]["ci95_pct"][1]
        print(name, "parity passed, staged ms", medians, "TTFT peer contrasts", contrasts, flush=True)
        completed.append({"case": name, "before": before, "after": gpu_snapshot(DEVICE), "stage_rows": stage_rows,
                          "diagnostic_medians_ms": medians, "ordinary_rows": timings, "contrasts": contrasts,
                          "teacher_upper_pct": upper, "qualified": upper <= plan["threshold_ttft_upper_pct"]})
        save(OUT / "progress.json", {"protocol_sha256": sha256(OUT / "protocol.json"), "cases": completed})
    save(result, {"protocol_sha256": sha256(OUT / "protocol.json"), "parity": proof, "storage_bytes": {"teacher": row_storage(teacher),
                  "student": row_storage(student)}, "qualified": all(r["qualified"] for r in completed), "cases": completed})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    protocol = freeze()
    if args.action == "run":
        run(protocol)
