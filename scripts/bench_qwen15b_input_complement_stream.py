"""Measure exact per-token streaming dispatch against a matched teacher and student."""

import time
from itertools import permutations
from pathlib import Path
from statistics import median

import torch

import bench_qwen15b_input_complement_release as previous
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import parity
from bench_qwen15b_vocab_runtime import interval
from bench_qwen15b_weight_parent_runtime import check_parity
from compression_nll import load_checkpoint
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import BatchedInputComplement, load_qwen_input_complement
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_streaming_input import DeliveredQwenInput
from drydistill.qwen_vocab_subspace_runtime import without_eos

REPORT = previous.REPORT / "actual_streaming"
DEVICE = previous.DEVICE
ROLES = ("teacher_a", "teacher_b", "fixed_stream", "delivered_stream")
STEPS, STRESS_STEP = 32, 5
METRICS = ("ttft_ms", "wall_ms", "decode_ms_per_step", "median_intertoken_ms")


def freeze():
    original = read(previous.REPORT / "protocol.json")
    proof = read(previous.REPORT / "exactness.json")
    if not proof["passed"] or proof["protocol_sha256"] != sha256(previous.REPORT / "protocol.json"):
        raise ValueError("The release must already have exact normal and fixed-shape CUDA1 routes")
    sources = (Path(__file__), Path(previous.__file__), previous.REPORT / "protocol.json",
               previous.REPORT / "exactness.json", previous.REPORT / "qwen_input_complement.json",
               Path("src/drydistill/qwen_input_complement.py"), Path("src/drydistill/qwen_streaming_input.py"))
    cases = [{key: case[key] for key in ("name", "context", "ids", "low_rank_prefix_counts")} for case in original["requests"]]
    plan = {"device": str(DEVICE), "student_directory": original["release"], "teacher": original["teacher"],
            "bootstrap": original["bootstrap"], "per_model_actual_stream_steps": STEPS,
            "new_route_scope": "The host takes IDs only from the just-delivered actual greedy step. The next step "
                               "uses that same CUDA ID tensor and its known CPU low-row layout. There are no replayed "
                               "or future IDs in timed cases. Both teacher slots deliver every ID with the same host "
                               "boundary. Student arms differ only in their streaming decode input dispatch.",
            "stress_scope": "Separately on the mixed request, select the highest current non-EOS logit among "
                            "approximated IDs for both streams at the sixth output. Once that output is delivered, "
                            "feed it into the next step, so full proof includes real low-low continuation. "
                            "This constrained decode is for exactness and excluded from latency.",
            "cases": cases, "timing_orders": [list(order) for order in permutations(ROLES)],
            "teacher_AA_bound_pct": 5, "teacher_noninferiority_upper_pct": 5,
            "source_sha256": {str(p): sha256(p) for p in sources}}
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    previous_lock = REPORT / "preregistered_before_eos_fix.json"
    if previous_lock.exists():
        plan["pre_scoring_scalar_eos_compatibility_fix"] = sha256(previous_lock)
    if lock.exists() and read(lock) != plan:
        raise ValueError("The actual streaming benchmark changed after locking")
    if not lock.exists():
        save(lock, plan)
    return plan


def current_prediction(logits, eos, near, stress):
    if not stress:
        return without_eos(logits, eos)
    choices = logits[:, -1].index_select(1, near).float()
    return near[choices.argmax(-1, keepdim=True)]


@torch.inference_mode()
def stream(model, device_prefix, host_prefix, source=None, route=None, near=None, stress=False, audit=False):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    torch.cuda.synchronize(DEVICE)
    current_time = time.perf_counter
    start = current_time()
    events[0].record()
    kwargs = ({"input_ids": device_prefix} if source is None else
              {"inputs_embeds": source.prefill(device_prefix, host_prefix, route.logical_rows)})
    cache, predictions, logits = None, [], []
    deliveries, routing = [], []
    for step in range(STEPS):
        output = model(**kwargs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        ids = current_prediction(output.logits, model.config.eos_token_id, near, stress and step == STRESS_STEP)
        if step == 0:
            events[1].record()
        if step == STEPS - 1:
            events[2].record()
        seen = ids.flatten().tolist()
        deliveries.append(current_time())
        predictions.append(seen)
        if audit:
            if (output.logits.shape != (device_prefix.size(0), 1, 151936)
                    or output.logits.dtype != torch.bfloat16
                    or cache.get_seq_length() != device_prefix.size(1) + step):
                raise ValueError("Native streaming trace changed logits or valid cache shape")
            logits.append(output.logits)
        if step < STEPS - 1:
            if source is not None:
                routing.append(sum(route.logical_rows[i] >= route.exact for i in seen))
            # Only this iteration's actual delivered IDs are present here.
            kwargs = ({"input_ids": ids} if route is None or not isinstance(route, DeliveredQwenInput)
                      else {"inputs_embeds": route(ids, seen)})
    result = {"ttft_ms": 1000 * (deliveries[0] - start), "wall_ms": 1000 * (deliveries[-1] - start),
              "decode_ms_per_step": 1000 * (deliveries[-1] - deliveries[0]) / (STEPS - 1),
              "median_intertoken_ms": 1000 * median(b - a for a, b in zip(deliveries[1:], deliveries[:-1])),
              "ttft_device_ms": events[0].elapsed_time(events[1]), "device_ms": events[0].elapsed_time(events[2]),
              "delivered": predictions, "number_of_approximate_input_rows_by_decode_call": routing}
    if audit:
        trace = torch.stack(logits), torch.tensor(predictions, device=DEVICE).unsqueeze(-1), cache
        return result, trace
    return result


class FixedRouting:
    """Expose the same prefill mapping to the streaming reference."""

    def __init__(self, host_router):
        self.logical_rows = host_router.logical_rows
        self.exact = host_router.exact


def summarize(rows, bootstrap):
    results = {}
    for metric in METRICS:
        data = [{role: row["roles"][role][metric] for role in ROLES} for row in rows]
        variants = {
            "teacher_A_vs_B": [100 * (r["teacher_a"] / r["teacher_b"] - 1) for r in data],
            "delivered_vs_fixed_stream": [100 * (r["delivered_stream"] / r["fixed_stream"] - 1) for r in data],
            "delivered_vs_teacher": [100 * (r["delivered_stream"] / ((r["teacher_a"] + r["teacher_b"]) / 2) - 1) for r in data],
            "fixed_vs_teacher": [100 * (r["fixed_stream"] / ((r["teacher_a"] + r["teacher_b"]) / 2) - 1) for r in data],
        }
        summary = {role: {"median_pct": median(v), "ci95_pct": interval(v, bootstrap)}
                   for role, v in variants.items()}
        aa = summary["teacher_A_vs_B"]["ci95_pct"]
        summary["fair_teacher"] = aa[0] >= -5 and aa[1] <= 5
        summary["delivered_vs_teacher_upper_gate"] = summary["fair_teacher"] and summary["delivered_vs_teacher"]["ci95_pct"][1] <= 5
        results[metric] = summary
    return results


@torch.inference_mode()
def run(plan):
    previous.configure()
    net = load_qwen_input_complement(Path(plan["student_directory"]), str(DEVICE))
    vocab = net.get_input_embeddings()
    fixed = BatchedInputComplement(vocab).eval()
    dispatch = DeliveredQwenInput(vocab)
    fixed_dispatch = FixedRouting(dispatch)
    exact_head = FusedParentResidualOutput(net.get_output_embeddings(), True).eval()
    net.set_input_embeddings(fixed)
    net.set_output_embeddings(exact_head)
    eos = net.config.eos_token_id
    masked = {eos} if isinstance(eos, int) else set(eos or ())
    near = torch.tensor([i for i, x in enumerate(dispatch.logical_rows)
                         if x >= dispatch.exact and i not in masked], device=DEVICE)
    teacher_path = Path(plan["teacher"]["path"])
    check_files(teacher_path, plan["teacher"]["sha256"])
    teacher = load_checkpoint(teacher_path, str(DEVICE))
    comparisons, completed = {}, []
    for spec in plan["cases"]:
        key = spec["name"]
        host = spec["ids"]
        prefix = torch.tensor(host, device=DEVICE)
        ref, student_trace = stream(net, prefix, host, vocab, fixed_dispatch, near, audit=True)
        decoded, decoded_trace = stream(net, prefix, host, vocab, dispatch, near, audit=True)
        teacher_a, a_trace = stream(teacher, prefix, host, audit=True)
        teacher_b, b_trace = stream(teacher, prefix, host, audit=True)
        ordinary = parity(student_trace, decoded_trace)
        teacher_check = parity(a_trace, b_trace)
        del student_trace, decoded_trace, a_trace, b_trace
        if not all(check_parity(x) for x in (ordinary, teacher_check)):
            raise ValueError("Live genuine-greedy exact token, logits, or valid cache check failed")
        note = {"student": ordinary, "teacher_AA": teacher_check,
                "approximate_inputs_by_decode": decoded["number_of_approximate_input_rows_by_decode_call"]}
        if any(x for x in spec["low_rank_prefix_counts"]):
            fixed_out, fixed_trace = stream(net, prefix, host, vocab, fixed_dispatch, near, True, True)
            opt_out, opt_trace = stream(net, prefix, host, vocab, dispatch, near, True, True)
            proof = parity(fixed_trace, opt_trace)
            hits = opt_out["number_of_approximate_input_rows_by_decode_call"]
            if not check_parity(proof) or hits[STRESS_STEP] != prefix.size(0) or hits != fixed_out["number_of_approximate_input_rows_by_decode_call"]:
                raise ValueError("The actual near-constrained step did not exercise matching low-row reconstruction")
            note["forced_by_current_logits_only_stress"] = {"proof": proof, "approximate_inputs_by_decode": hits}
            del fixed_trace, opt_trace
        comparisons[key] = note
        save(REPORT / "exactness.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "cases": comparisons})
        print("Live streamed BF16/greedy/KV exact", key, note["approximate_inputs_by_decode"], flush=True)
        expected = {"fixed_stream": ref["delivered"], "delivered_stream": decoded["delivered"],
                    "teacher_a": teacher_a["delivered"], "teacher_b": teacher_b["delivered"]}
        before = gpu_snapshot(DEVICE)
        rows = []
        orders = plan["timing_orders"]
        for index, order in enumerate([orders[0], orders[-1], *orders]):
            result = {}
            for role in order:
                if role.startswith("teacher"):
                    result[role] = stream(teacher, prefix, host)
                else:
                    runner = dispatch if role == "delivered_stream" else fixed_dispatch
                    result[role] = stream(net, prefix, host, vocab, runner)
                if result[role]["delivered"] != expected[role]:
                    raise ValueError("The streamed experiment changed a genuinely generated ID within its own arm")
            if index >= 2:
                rows.append({"order": order, "roles": result})
                save(REPORT / "progress.json", {"case": key, "rounds": rows,
                                               "protocol_sha256": sha256(REPORT / "protocol.json")})
        stats = summarize(rows, plan["bootstrap"])
        item = {"case": key, "rounds": len(rows), "metrics": stats, "raw": rows, "before": before, "after": gpu_snapshot(DEVICE)}
        completed.append(item)
        print("Actual streamed B2 wall and TTFT", key, stats["wall_ms"], stats["ttft_ms"], flush=True)
        save(REPORT / "timing.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "cases": completed})


if __name__ == "__main__":
    torch.set_num_threads(8)
    run(freeze())
