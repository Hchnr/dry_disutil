"""Verify and time the fixed-shape B2 input on the admitted Qwen weight-parent entity."""

import argparse
import hashlib
import os
import time
from itertools import permutations
from pathlib import Path
from statistics import median

import torch

from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, parity, row_storage
from bench_qwen15b_late_ffn_exact_batch2 import measure, trace
from bench_qwen15b_vocab_runtime import interval
import bench_qwen15b_weight_parent_runtime as earlier
from compression_nll import load_checkpoint
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE, prepared_student
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_parent_residual_input_batch2_kernel import FusedBatchTwoParentInput
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_vocab_batch2_runtime import BatchTwoSubspaceInput
from scripts.ifeval_run import verify


REPORT = earlier.BASE / "exact_parent_batch2_input"
B1 = earlier.BASE / "exact_parent_long_input"
DEVICE = torch.device("cuda:7")
WORKSPACE = ":4096:8"
ROLES = ("teacher", "fused_output", "fused_input_output")
ORDERS = tuple(permutations(ROLES))
METRICS = ("ttft_ms", "wall_ms", "decode_ms_per_step", "ttft_cuda_ms", "cuda_ms", "request_peak_extra_bytes")


def probe_pairs(rows, exact):
    ids = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"qwen15b-b2-input-parity-v1/{i}".encode()).digest())
    high_ids = [i for i in ids if rows[i] < exact][:64]
    low_ids = [i for i in ids if rows[i] >= exact][:64]
    return {label: [list(x) for x in zip(a[:32], b[32:], strict=True)]
            for label, a, b in (("exact_exact", high_ids, high_ids), ("low_low", low_ids, low_ids),
                                ("exact_low", high_ids, low_ids), ("low_exact", low_ids, high_ids))}


def freeze():
    base = earlier.checked()
    historical = read(earlier.PREVIOUS)
    supplemental = read(B1 / "low_rank_continuation_protocol.json")
    if not read(B1 / "result.json")["gate_passed"] or not read(B1 / "low_rank_continuation_result.json")["passed"]:
        raise ValueError("Existing exact B1 deployment scope did not qualify")
    primary = []
    for record in historical["cases"]:
        if len(set(record["documents"])) != 2 or any(len(r) != record["context"] + GENERATED - 1 for r in record["request_ids"]):
            raise ValueError("Use two distinct unpadded real requests with the original lengths")
        primary.append({"name": f"en_ru_{record['context']}", "context": record["context"],
                        "documents": record["documents"], "ids": record["request_ids"]})
    long_pair, = [r for r in primary if r["context"] == 320]
    a, b = supplemental["cases"]
    extras = [
        {"name": "c4_both_low", "context": 320, "documents": [a["id"], b["id"]], "ids": [a["ids"], b["ids"]]},
        {"name": "c4_ru_mixed", "context": 320, "documents": [a["id"], long_pair["documents"][1]],
         "ids": [a["ids"], long_pair["ids"][1]]},
    ]
    model = read(Path(base["student"]["path"]) / "mapping.json")
    logical, exact = model["tail_to_prototype"], model["physical_size"]
    if [logical[r[320]] >= exact for r in extras[0]["ids"]] != [True, True] or [
            logical[r[320]] >= exact for r in extras[1]["ids"]] != [True, False]:
        raise ValueError("The real forced C4 cases do not exercise the preregistered B2 compaction counts")
    sources = (Path(__file__), earlier.LOCK, earlier.PREVIOUS, RECEIPT, B1 / "result.json", B1 / "low_rank_continuation_protocol.json",
               B1 / "low_rank_continuation_result.json", earlier.BASE / "construction.json",
               earlier.BASE / "general_quality/quality_gate_decisions.json", Path("scripts/prepare_qwen15b_weight_parent_runtime.py"),
               Path("scripts/bench_qwen15b_compiled_subspace.py"), Path("scripts/bench_qwen15b_late_ffn_exact_batch2.py"),
               Path("src/drydistill/qwen_parent_residual_input_batch2_kernel.py"), Path("src/drydistill/qwen_parent_residual_kernel.py"),
               Path("src/drydistill/qwen_vocab_batch2_runtime.py"))
    result = {"source_sha256": {str(p): sha256(p) for p in sources}, "staged_native_state_sha256": sha256(STATE),
              "timed_cases": primary, "parity_only_cases": extras, "input_probes": probe_pairs(logical, exact),
              "student": base["student"], "teacher": base["teacher"], "device": str(DEVICE), "bootstrap": base["bootstrap"],
              "orders": [list(order) for repeat in range(3) for order in (ORDERS if repeat % 2 == 0 else ORDERS[::-1])],
              "deterministic_algorithms": True, "cublas_workspace_config": WORKSPACE, "steps": GENERATED,
              "threshold_teacher_wall_upper_pct": 5,
              "method": "Two distinct simultaneous native unpadded requests. At each context length, common deterministic BF16 SDPA "
                        "and DynamicCache. Compare student with fused output alone versus the same model adding fixed B2 input. "
                        "Native teacher uses the same request, timing, first-two-ID delivery and remaining paired-ID delivery. "
                        "Prove complete forced/free logits, IDs and all occupied KV on the same batch before timing either fixed case. "
                        "Extra C4 low-rank and mixed input pairs verify arithmetic with no timing. Teacher-relative full request upper ≤+5%."}
    path = REPORT / "protocol.json"
    REPORT.mkdir(exist_ok=True)
    if path.exists() and read(path) != result:
        raise ValueError("The single B2 deployment protocol changed")
    if not path.exists():
        save(path, result)
    return result


def microbench(handles, inputs):
    rows = []
    names = tuple(handles)
    for repeat in range(9):
        data = {}
        for arm in names if repeat % 2 == 0 else names[::-1]:
            torch.cuda.synchronize(DEVICE)
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            before = time.perf_counter()
            start.record()
            for tokens in inputs:
                handles[arm](tokens)
            end.record()
            end.synchronize()
            data[arm] = {"cuda_us_per_pair": start.elapsed_time(end) * 1000 / len(inputs),
                         "wall_us_per_pair": (time.perf_counter() - before) * 1e6 / len(inputs)}
        if repeat:
            rows.append(data)
    return {"rows": rows, "medians": {arm: {m: median(r[arm][m] for r in rows) for m in rows[0][arm]} for arm in names}}


def exact(a, b):
    return a.dtype == b.dtype == torch.bfloat16 and a.view(torch.int16).equal(b.view(torch.int16))


def case_tokens(case):
    context = case["context"]
    ids = torch.tensor(case["ids"], device=DEVICE)
    return ids[:, :context].contiguous(), ids[:, context:].T.unsqueeze(-1).contiguous()


def valid(t, context):
    logits, ids, cache = t
    return (logits.shape == (GENERATED, 2, 1, 151936) and logits.dtype == torch.bfloat16 and logits.isfinite().all()
            and ids.shape == (GENERATED, 2, 1) and cache.get_seq_length() == context + GENERATED - 1 and len(cache.layers) == 28)


@torch.inference_mode()
def run(plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Missing preregistered deterministic cuBLAS workspace")
    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    res = REPORT / "result.json"
    if res.exists():
        raise FileExistsError(res)
    teacher_path = Path(plan["teacher"]["path"])
    for k, dig in plan["teacher"]["sha256"].items():
        verify(teacher_path / k, dig)
    teacher = load_checkpoint(teacher_path, DEVICE)
    student = prepared_student(plan["student"], str(DEVICE))
    native_input, native_output = student.get_input_embeddings(), student.get_output_embeddings()
    fused_input = FusedBatchTwoParentInput(native_input).eval()
    fused_output = FusedParentResidualOutput(native_output, True).eval()
    storage = {"teacher": row_storage(teacher), "student": row_storage(student)}
    handles = {"native": native_input, "existing_fixed": BatchTwoSubspaceInput(native_input).eval(), "new_fixed": fused_input}
    mapping = native_input.logical_rows.cpu().tolist()
    bound = native_input.weight.size(0)

    def switch(role, native=False):
        if role == "teacher":
            return teacher
        student.set_input_embeddings(fused_input if role == "fused_input_output" and not native else native_input)
        student.set_output_embeddings(native_output if native else fused_output)
        return student

    if row_storage(switch("fused_input_output")) != storage["student"]:
        raise ValueError("The B2 path should retain the same persistent physical weights and derived buffers")
    probes, actual = {}, {}
    for kind, pair_ids in plan["input_probes"].items():
        actual[kind] = [torch.tensor(x, device=DEVICE).reshape(2, 1) for x in pair_ids]
        matches = {k: 0 for k in ("existing_fixed", "new_fixed")}
        for inputs in actual[kind]:
            wanted = native_input(inputs)
            for name in matches:
                matches[name] += exact(wanted, handles[name](inputs))
        probes[kind] = {"pairs": len(pair_ids), "same_bf16_pairs": matches}
    if not all(x["pairs"] == x["same_bf16_pairs"]["new_fixed"] for x in probes.values()):
        save(res, {"protocol_sha256": sha256(REPORT / "protocol.json"), "input_proof": probes, "timed": False})
        return
    trails, outputs = {}, {}
    for case in [*plan["timed_cases"], *plan["parity_only_cases"]]:
        name = case["name"]
        prefix, forced = case_tokens(case)
        roles = ROLES if case in plan["timed_cases"] else ("fused_input_output",)
        trails[name], outputs[name] = {}, {}
        for mode, suffix in (("forced", forced), ("free", None)):
            refs = {"student": trace(switch("fused_output", native=True), prefix, suffix)}
            if "teacher" in roles:
                refs["teacher"] = trace(teacher, prefix, suffix)
            for role in roles:
                src = refs["teacher" if role == "teacher" else "student"]
                got = trace(switch(role), prefix, suffix)
                if not valid(src, case["context"]) or not valid(got, case["context"]):
                    raise ValueError("A full B2 execution lost BF16 vocabulary, outputs, or occupied KV positions")
                metric = parity(src, got)
                force_ids = forced.reshape(GENERATED - 1, 2).tolist() if mode == "forced" else src[1][:-1].reshape(GENERATED - 1, 2).tolist()
                if role != "teacher":
                    counts = [sum(mapping[ids[i]] >= bound for ids in force_ids) for i in range(2)]
                    metric["low_rank_steps_by_request"] = counts
                    metric["jointly_low_rank_steps"] = sum(all(mapping[token] >= bound for token in ids) for ids in force_ids)
                trails[name].setdefault(role, {})[mode] = metric
                if mode == "free":
                    outputs[name][role] = src[1].flatten().tolist()
            del refs, src, got
    parity_passed = all(earlier.check_parity(q) for case in trails.values() for modes in case.values() for q in modes.values())
    evidence = {"protocol_sha256": sha256(REPORT / "protocol.json"), "physical_storage_bytes": storage,
                "input_proof": probes, "full_parity": trails, "full_parity_passed": parity_passed}
    save(REPORT / "parity_receipt.json", evidence)
    if not parity_passed:
        save(res, {**evidence, "timed": False})
        return

    completed = []
    for case in plan["timed_cases"]:
        name = case["name"]
        prefix, _ = case_tokens(case)
        replay = {k: torch.tensor(v[:-2], device=DEVICE).reshape(GENERATED - 1, 2, 1) for k, v in outputs[name].items()}
        timings = []
        start = gpu_snapshot(DEVICE)
        for i, order in enumerate([*ORDERS[:2], *plan["orders"]]):
            block = {}
            for role in order:
                actual_score = measure(switch(role), prefix, replay[role], DEVICE)
                if actual_score["ids"] != outputs[name][role]:
                    raise ValueError("Timing did not deliver the complete pair of exact verified token streams")
                block[role] = actual_score
            if i >= 2:
                timings.append({"order": list(order), "values": block})
                save(REPORT / "timing_progress.json", {"protocol_sha256": evidence["protocol_sha256"],
                                                       "done_contexts": [x["case"] for x in completed], "case": name, "rounds": timings})
                print("B2 exact round", name, len(timings), {k: round(x["wall_ms"], 2) for k, x in block.items()}, flush=True)
        changes = {}
        for a, b in (("fused_input_output", "teacher"), ("fused_output", "teacher"), ("fused_input_output", "fused_output")):
            pairs = {}
            for field in METRICS:
                delta = [100 * (r["values"][a][field] / r["values"][b][field] - 1) for r in timings]
                pairs[field] = {"median_pct": median(delta), "ci95_pct": interval(delta, plan["bootstrap"])}
            changes[f"{a}_vs_{b}"] = pairs
        upper = changes["fused_input_output_vs_teacher"]["wall_ms"]["ci95_pct"][1]
        completed.append({"case": name, "context": case["context"], "rounds": timings, "paired": changes,
                          "teacher_wall_upper_pct": upper, "gate_passed": upper <= plan["threshold_teacher_wall_upper_pct"],
                          "device_before": start, "device_after": gpu_snapshot(DEVICE)})
    isolation = {kind: microbench(handles, ids) for kind, ids in actual.items()}
    data = {**evidence, "timed": True, "cases": completed, "input_microbench": isolation,
            "all_teacher_wall_gates_passed": all(x["gate_passed"] for x in completed)}
    save(res, data)
    print("Qwen B2 exact long/short request gates", {x["case"]: x["teacher_wall_upper_pct"] for x in completed}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    plan = freeze()
    if args.action == "run":
        run(plan)
