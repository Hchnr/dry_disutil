"""Time the composed exact Qwen prefix and decode paths on the four frozen requests."""

import argparse
import os
import time
from itertools import permutations
from pathlib import Path
from statistics import median

import torch

from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, parity, row_storage
from bench_qwen15b_vocab_runtime import interval
from bench_qwen15b_weight_parent_prefill import DEVICE, OUT as PREFILL, WORKSPACE
from bench_qwen15b_weight_parent_runtime import check_parity
from compression_nll import load_checkpoint
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE, prepared_student
from score_qwen15b_vocab_subspace import read
from verify_qwen15b_weight_parent_prefill_and_decode import trajectory

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_parent_prefill_input import parent_prefill_embeddings
from drydistill.qwen_parent_residual_input_batch2_kernel import FusedBatchTwoParentInput
from drydistill.qwen_parent_residual_input_kernel import FusedSingleTokenParentInput
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_vocab_subspace_runtime import without_eos
from scripts.ifeval_run import verify


REPORT = PREFILL / "combined_full_runtime"
LOCK = REPORT / "protocol.json"
ROLES = ("teacher", "student_decode_only", "student_combined")
ORDERS = tuple(permutations(ROLES))
METRICS = ("ttft_ms", "wall_ms", "decode_ms_per_step", "ttft_cuda_ms", "cuda_ms", "request_peak_extra_bytes")


def freeze():
    old = read(PREFILL / "protocol.json")
    old_actual = read(PREFILL / "result.json")
    combined_path = PREFILL / "combined_decode_protocol.json"
    source_proof = PREFILL / "combined_decode_result.json"
    combined, proof = read(combined_path), read(source_proof)
    if (not proof["passed"] or proof["protocol_sha256"] != sha256(combined_path) or not old_actual["qualified"]
            or old_actual["protocol_sha256"] != sha256(PREFILL / "protocol.json") or combined["student"] != old["student"]):
        raise ValueError("The same physical candidate must pass combined exactness and the frozen TTFT test")
    vocab = read(Path(old["student"]["path"]) / "mapping.json")
    rows, size = vocab["tail_to_prototype"], vocab["physical_size"]
    requests = []
    for c in combined["cases"]:
        n, mode = c["context"], "forced" if c["name"] == "b2_c4_ru_320_mixed" else "greedy"
        raw = c["request_ids"]
        if [line[:n] for line in raw] != c["ids"] or any(len(line) != n + GENERATED - 1 for line in raw):
            raise ValueError("The timing must retain the exact archived input and continuation")
        continuation_low = [sum(rows[t] >= size for t in line[n:]) for line in raw] if mode == "forced" else None
        if mode == "forced" and (c["low_rank_prefix_counts"] != [8, 0] or continuation_low != [1, 0]):
            raise ValueError("The real C4/RU mixed timing must feed both low-rank prefix and continuation input")
        requests.append({**c, "timing_mode": mode, "archived_forced_low_rank_counts": continuation_low})
    sources = (Path(__file__), PREFILL / "protocol.json", PREFILL / "result.json", combined_path, source_proof, RECEIPT,
               Path("scripts/prepare_qwen15b_weight_parent_runtime.py"), Path("scripts/verify_qwen15b_weight_parent_prefill_and_decode.py"),
               Path("src/drydistill/qwen_parent_prefill_input.py"), Path("src/drydistill/qwen_parent_residual_input_kernel.py"),
               Path("src/drydistill/qwen_parent_residual_input_batch2_kernel.py"), Path("src/drydistill/qwen_parent_residual_kernel.py"))
    plan = {"source_sha256": {str(p): sha256(p) for p in sources}, "staged_state_sha256": sha256(STATE), "device": str(DEVICE),
            "workspace": WORKSPACE, "teacher": old["teacher"], "student": old["student"], "cases": requests,
            "bootstrap": old["bootstrap"], "steps": GENERATED, "teacher_request_upper_threshold_pct": 5,
            "orders": [list(order) for i in range(3) for order in (ORDERS if i % 2 == 0 else ORDERS[::-1])],
            "method": "Deterministic native BF16 SDPA and DynamicCache. Teacher uses normal dense logic. Two same-weight student arms "
                      "share the verified B1/B2 single-step input plus fused full logits. Student combined also computes exact hinted "
                      "prefill inside the measured request. All roles deliver first ID(s), then the remaining 31 predicted outputs "
                      "together. Existing real EN/RU cases replay each arm's verified greedy inputs; mixed C4/RU uses its common original "
                      "fixed actual continuation to include a genuine low-rank continuation. Preserve all predicted IDs and paired boundaries."}
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and read(LOCK) != plan:
        raise ValueError("The one composed deployment timing protocol changed")
    if not LOCK.exists():
        save(LOCK, plan)
    return plan


def first_ids(ids):
    return [ids.item()] if ids.numel() == 1 else ids.flatten().tolist()


def measure(model, prefix, forced, host, vocab=None, logical=None):
    start, first_event, last = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    torch.cuda.synchronize(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    initial = torch.cuda.memory_allocated(DEVICE)
    before = time.perf_counter()
    start.record()
    if vocab is None:
        result = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
    else:
        result = model(inputs_embeds=parent_prefill_embeddings(vocab, prefix, host, logical), use_cache=True, logits_to_keep=1)
    eos = model.config.eos_token_id
    first = without_eos(result.logits, eos)
    first_event.record()
    ids = first_ids(first)
    first_ready = time.perf_counter()
    cache, remaining = result.past_key_values, []
    for token in forced:
        result = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        remaining.append(without_eos(result.logits, eos))
    rest = torch.stack(remaining)
    last.record()
    ids += rest.flatten().tolist()
    finish = time.perf_counter()
    return {"ttft_ms": (first_ready - before) * 1000, "wall_ms": (finish - before) * 1000,
            "decode_ms_per_step": (finish - first_ready) * 1000 / len(forced),
            "ttft_cuda_ms": start.elapsed_time(first_event), "cuda_ms": start.elapsed_time(last),
            "request_peak_extra_bytes": torch.cuda.max_memory_allocated(DEVICE) - initial, "ids": ids}


@torch.inference_mode()
def run(plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use the same deterministic CUDA workspace")
    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    result_path = REPORT / "result.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    path = Path(plan["teacher"]["path"])
    for name, hash_value in plan["teacher"]["sha256"].items():
        verify(path / name, hash_value)
    teacher = load_checkpoint(path, DEVICE)
    student = prepared_student(plan["student"], str(DEVICE))
    native_input, native_head = student.get_input_embeddings(), student.get_output_embeddings()
    single = FusedSingleTokenParentInput(native_input).eval()
    batch = FusedBatchTwoParentInput(native_input).eval()
    fused_head = FusedParentResidualOutput(native_head, True).eval()
    stored = {"teacher": row_storage(teacher), "student": row_storage(student)}
    logical = native_input.logical_rows.cpu().tolist()
    exact = native_input.weight.size(0)
    proof = read(PREFILL / "combined_decode_result.json")["cases"]

    def decoded(batch_size):
        student.set_input_embeddings(single if batch_size == 1 else batch)
        student.set_output_embeddings(fused_head)
        return student

    if row_storage(decoded(2)) != stored["student"]:
        raise ValueError("The existing combined path changed persistent physical or derived storage")
    completed = []
    for case in plan["cases"]:
        n = case["context"]
        ids = torch.tensor(case["request_ids"], device=DEVICE)
        batch_size = ids.size(0)
        prefix = ids[:, :n].contiguous()
        actual_forced = ids[:, n:].T.contiguous().unsqueeze(-1) if case["timing_mode"] == "forced" else None
        student.set_input_embeddings(native_input)
        student.set_output_embeddings(native_head)
        reference = trajectory(student, prefix, actual_forced)
        teacher_ref = trajectory(teacher, prefix, actual_forced)
        old_mode = "forced" if actual_forced is not None else "free"
        if reference[1].flatten().tolist() != proof[case["name"]][old_mode]["native_ids"]:
            raise ValueError("The current staged artifact no longer reproduces prior verified native IDs")

        observed = {"teacher": parity(teacher_ref, trajectory(teacher, prefix, actual_forced)),
                    "student_decode_only": parity(reference, trajectory(decoded(batch_size), prefix, actual_forced))}
        embedding = parent_prefill_embeddings(native_input, prefix, case["ids"], logical)
        observed["student_combined"] = parity(reference, trajectory(decoded(batch_size), prefix, actual_forced, embedding))
        if not all(check_parity(p) for p in observed.values()):
            save(result_path, {"protocol_sha256": sha256(LOCK), "timed": False, "failed_case": case["name"], "proof": observed,
                               "completed": completed})
            return

        replay = {r: actual_forced if actual_forced is not None else traced[1][:-1].contiguous()
                  for r, traced in (("teacher", teacher_ref), ("student_decode_only", reference), ("student_combined", reference))}
        delivered = {"teacher": teacher_ref[1].flatten().tolist(),
                     "student_decode_only": reference[1].flatten().tolist(), "student_combined": reference[1].flatten().tolist()}
        near_input = {r: [sum(logical[step[i]] >= exact for step in seq.reshape(-1, batch_size).tolist()) for i in range(batch_size)]
                      for r, seq in replay.items()}
        del reference, teacher_ref, embedding
        rows, gpu_before = [], gpu_snapshot(DEVICE)
        model_by_role = {r: teacher if r == "teacher" else student for r in ROLES}
        for i, order in enumerate([*ORDERS[:2], *plan["orders"]]):
            values = {r: measure(model_by_role[r], prefix, replay[r], case["ids"],
                                 native_input if r == "student_combined" else None, logical) for r in order}
            if any(values[r]["ids"] != delivered[r] for r in values):
                raise ValueError("A timed full request delivered different token IDs")
            if i >= 2:
                rows.append({"order": list(order), "values": values})
                save(REPORT / "progress.json", {"protocol_sha256": sha256(LOCK), "completed": [x["case"] for x in completed],
                                                "case": case["name"], "rows": rows})
                print("Exact composed Qwen", case["name"], len(rows), {k: round(v["wall_ms"], 2) for k, v in values.items()}, flush=True)
        paired = {}
        for a, b in ((ROLES[2], ROLES[0]), (ROLES[2], ROLES[1]), (ROLES[1], ROLES[0])):
            item = {}
            for f in METRICS:
                delta = [100 * (x["values"][a][f] / x["values"][b][f] - 1) for x in rows]
                item[f] = {"median_pct": median(delta), "ci95_pct": interval(delta, plan["bootstrap"])}
            paired[f"{a}_vs_{b}"] = item
        upper = paired[f"{ROLES[2]}_vs_{ROLES[0]}"]["wall_ms"]["ci95_pct"][1]
        first_upper = paired[f"{ROLES[2]}_vs_{ROLES[0]}"]["ttft_ms"]["ci95_pct"][1]
        completed.append({"case": case["name"], "context": n, "batch": batch_size, "timing_mode": case["timing_mode"],
                          "prefix_low_rank_counts": case["low_rank_prefix_counts"], "continuation_ids_mapping_to_student_low_rank": near_input,
                          "proof": observed, "rows": rows, "gpu_before": gpu_before, "gpu_after": gpu_snapshot(DEVICE),
                          "paired": paired, "teacher_wall_upper_pct": upper, "teacher_ttft_upper_pct": first_upper,
                          "full_request_passed": upper <= plan["teacher_request_upper_threshold_pct"],
                          "ttft_passed": first_upper <= plan["teacher_request_upper_threshold_pct"]})
    save(result_path, {"protocol_sha256": sha256(LOCK), "timed": True, "physical_storage_bytes": stored, "cases": completed,
                      "all_full_request_gates_passed": all(x["full_request_passed"] for x in completed),
                      "all_ttft_gates_passed": all(x["ttft_passed"] for x in completed)})
    print("Combined exact requests", {r["case"]: (r["teacher_wall_upper_pct"], r["teacher_ttft_upper_pct"]) for r in completed}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    plan = freeze()
    if args.action == "run":
        run(plan)
