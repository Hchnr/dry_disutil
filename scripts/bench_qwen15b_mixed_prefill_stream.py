"""Diagnose mixed B2 TTFT and test one exact single-transfer prompt implementation."""

import time
from itertools import permutations
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

import bench_qwen15b_input_complement_release as release
import bench_qwen15b_input_complement_stream as live
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import parity
from bench_qwen15b_weight_parent_runtime import check_parity
from compression_nll import load_checkpoint
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import load_qwen_input_complement
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_streaming_input import DeliveredQwenInput
from drydistill.qwen_streaming_prefill import SingleTransferPrefill
from drydistill.qwen_vocab_subspace_runtime import without_eos

REPORT = live.REPORT.parent / "mixed_stream_prefill"
DEVICE = release.DEVICE
STEPS = 8
ROLES = ("teacher_a", "teacher_b", "two_transfers", "single_transfer")
PHASES = ("embedding", "body", "head", "argmax_delivery")


def freeze():
    old = read(live.REPORT / "protocol.json")
    frozen_sources = (Path(__file__), Path(live.__file__), Path(release.__file__), live.REPORT / "protocol.json",
                      live.REPORT / "exactness.json", release.REPORT / "qwen_input_complement.json",
                      Path("src/drydistill/qwen_input_complement.py"), Path("src/drydistill/qwen_streaming_input.py"),
                      Path("src/drydistill/qwen_streaming_prefill.py"),
                      Path("src/drydistill/qwen_parent_prefill_input.py"), Path("src/drydistill/eval_run.py"))
    plan = {"device": str(DEVICE), "staged_new_requests": old["cases"], "requests": old["cases"],
            "teacher": old["teacher"], "checkpoint": old["student_directory"], "timed_real_greedy_delivery_steps": STEPS,
            "parity_real_greedy_delivery_steps": live.STEPS, "bootstrap": old["bootstrap"],
            "orders": [list(x) for x in permutations(ROLES)],
            "source_sha256": {str(p): sha256(p) for p in frozen_sources},
            "scope": "Both untouched B2 prompt pairs appear in the original order. Record device-event deltas and "
                     "unsynchronized host return time for embedding, body, readout and exact argmax delivery in "
                     "the instrumented staged diagnostic. Independently measure normal full first delivery after "
                     "live greedy forward. Deliver eight actual IDs per stream with identical semantics and no "
                     "archived continuation access. Match full BF16 logits, generated IDs and valid 28-layer cache "
                     "with the original 32-step greedy path. Affinity, precision and allocator shared within "
                     "each four-arm block. Evaluate the original 5% teacher first-token upper bound only when A/A "
                     "has both interval ends inside ±5%.",
            "only_candidate": "Keep the existing Triton exact gather, compact BF16 rank128 math and the same "
                              "supplement. Make the near metadata once in pinned CPU memory, transfer once using "
                              "the request stream, compute the supplement on the same compact BF16 product, and "
                              "write the corrected rows in one index_copy. Original and candidate share fixed "
                              "weights, decoder, readout and already-delivered-token continuation routing."}
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Mixed prompt diagnosis changed after its prospective freeze")
    if not lock.exists():
        save(lock, plan)
    return plan


def stage(model, prefix, host, adapter, logical):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    torch.cuda.synchronize(DEVICE)
    a = [time.perf_counter()]
    events[0].record()
    hidden = (model.get_input_embeddings()(prefix) if adapter is None else adapter.prefill(prefix, host, logical))
    events[1].record()
    a.append(time.perf_counter())
    result = model.model(inputs_embeds=hidden, use_cache=True)
    events[2].record()
    a.append(time.perf_counter())
    logits = model.lm_head(result.last_hidden_state[:, -1:, :])
    events[3].record()
    a.append(time.perf_counter())
    chosen = without_eos(logits, model.config.eos_token_id)
    events[4].record()
    ids = chosen.flatten().tolist()
    a.append(time.perf_counter())
    return {"wall_ms": 1000 * (a[-1] - a[0]), "host_phase_ms": {
              k: 1000 * (p - q) for k, (q, p) in zip(PHASES, zip(a[:-1], a[1:]), strict=True)},
            "device_phase_ms": {k: q.elapsed_time(p) for k, (q, p) in
                                zip(PHASES, zip(events[:-1], events[1:]), strict=True)},
            "ids": ids}, (logits.unsqueeze(0), chosen.unsqueeze(0), result.past_key_values)


def normal_trace(model, prefix, args):
    result = model(**args, use_cache=True, logits_to_keep=1)
    ids = without_eos(result.logits, model.config.eos_token_id)
    return result.logits.unsqueeze(0), ids.unsqueeze(0), result.past_key_values


def exact_first(a, b):
    p = parity(a, b)
    return p["bitwise_positions"] == p["positions"] == 1 and p["same_ids"] and p["same_final_cache_layers"] == 28


def summarize_phases(raw, bootstrap):
    def columns(metric):
        return {r: [row["value"][r][metric] for row in raw] for r in ROLES}
    def format_group(v):
        change = [(c - s) for c, s in zip(v["single_transfer"], v["two_transfers"], strict=True)]
        relative = [100 * (c / ((a + b) / 2) - 1) for a, b, c in
                    zip(v["teacher_a"], v["teacher_b"], v["single_transfer"], strict=True)]
        return {"median_ms": {r: median(x) for r, x in v.items()},
                "single_minus_two_ms": {"median": median(change), "ci95": live.interval(change, bootstrap)},
                "single_vs_teacher_pct": {"median": median(relative), "ci95": live.interval(relative, bootstrap)}}
    result = {"wall": format_group(columns("wall_ms"))}
    for clock in ("device_phase_ms", "host_phase_ms"):
        result[clock] = {phase: format_group({r: [v[phase] for v in x] for r, x in columns(clock).items()})
                         for phase in PHASES}
    return result


def stream_summary(raw, bootstrap):
    results = {}
    for metric in ("ttft_ms", "wall_ms", "decode_ms_per_step"):
        v = [entry["roles"] for entry in raw]
        aa = [100 * (x["teacher_a"][metric] / x["teacher_b"][metric] - 1) for x in v]
        old_pair = [100 * (x["two_transfers"][metric] / ((x["teacher_a"][metric] + x["teacher_b"][metric]) / 2) - 1) for x in v]
        new_pair = [100 * (x["single_transfer"][metric] / ((x["teacher_a"][metric] + x["teacher_b"][metric]) / 2) - 1) for x in v]
        change = [100 * (x["single_transfer"][metric] / x["two_transfers"][metric] - 1) for x in v]
        summarize = lambda q: {"median_pct": median(q), "ci95_pct": live.interval(q, bootstrap)}
        spans = {"teacher_a_vs_b": summarize(aa), "two_transfers_vs_teacher": summarize(old_pair),
                 "single_transfer_vs_teacher": summarize(new_pair), "single_transfer_vs_same_weights": summarize(change)}
        lo, hi = spans["teacher_a_vs_b"]["ci95_pct"]
        spans["teacher_pair_qualified"] = lo >= -5 and hi <= 5
        spans["single_transfer_teacher_upper_gate"] = spans["teacher_pair_qualified"] and spans["single_transfer_vs_teacher"]["ci95_pct"][1] <= 5
        results[metric] = spans
    return results


@torch.inference_mode()
def run(plan):
    release.configure()
    net = load_qwen_input_complement(Path(plan["checkpoint"]), str(DEVICE))
    vocab = net.get_input_embeddings()
    dispatch = DeliveredQwenInput(vocab)
    candidate = SingleTransferPrefill(vocab)
    net.set_output_embeddings(FusedParentResidualOutput(net.get_output_embeddings(), True).eval())
    teacher = release.load_checkpoint(Path(plan["teacher"]["path"]), str(DEVICE))
    check_files(Path(plan["teacher"]["path"]), plan["teacher"]["sha256"])
    outcomes = []
    for case in plan["requests"]:
        key, host = case["name"], case["ids"]
        tokens = torch.tensor(host, device=DEVICE)
        original_embedding = vocab.prefill(tokens, host, dispatch.logical_rows)
        candidate_embedding = candidate.prefill(tokens, host, dispatch.logical_rows)
        if not original_embedding.view(torch.int16).equal(candidate_embedding.view(torch.int16)):
            raise ValueError("Merged low-row prefill changed a BF16 embedding value")
        chosen = {}
        for role, model, adapter in (("teacher", teacher, None), ("original", net, vocab), ("candidate", net, candidate)):
            _, a = stage(model, tokens, host, adapter, dispatch.logical_rows)
            args = ({"input_ids": tokens} if adapter is None else
                    {"inputs_embeds": adapter.prefill(tokens, host, dispatch.logical_rows)})
            b = normal_trace(model, tokens, args)
            if not exact_first(a, b):
                raise ValueError("Stage-instrumented path diverges from the corresponding real first token")
            chosen[role] = a[1].flatten().tolist()
        control, a = live.stream(net, tokens, host, vocab, dispatch, audit=True)
        final, b = live.stream(net, tokens, host, candidate, dispatch, audit=True)
        proof = parity(a, b)
        if not check_parity(proof) or control["delivered"] != final["delivered"]:
            raise ValueError("The merged prompt calculation changed real native streaming semantics")
        del a, b, original_embedding, candidate_embedding
        print("Merged prefill bitwise full stream", case["name"], proof["bitwise_positions"], flush=True)
        orders = plan["orders"]
        phase_rows, normal_rows = [], []
        start = gpu_snapshot(DEVICE)
        for j, order in enumerate([orders[0], orders[-1], *orders]):
            value = {}
            for role in order:
                arm = "teacher" if role.startswith("teacher") else "original" if role == "two_transfers" else "candidate"
                model = teacher if arm == "teacher" else net
                adapter = None if arm == "teacher" else vocab if arm == "original" else candidate
                value[role], _ = stage(model, tokens, host, adapter, dispatch.logical_rows)
                if value[role]["ids"] != chosen[arm]:
                    raise ValueError("The timed prefill stage changed greedy first IDs")
            if j >= 2:
                phase_rows.append({"order": order, "value": value})
        diagnostic = summarize_phases(phase_rows, plan["bootstrap"])
        save(REPORT / f"{key}_stages.json", {"protocol_sha256": sha256(REPORT / "protocol.json"),
                                            "case": key, "rounds": len(phase_rows), "summary": diagnostic, "raw": phase_rows})
        print("Mixed prompt staged profile", case["name"], diagnostic, flush=True)
        with patch.object(live, "STEPS", STEPS):
            expected_teacher = live.stream(teacher, tokens, host)["delivered"]
            expected_student = control["delivered"][:STEPS]
            for j, order in enumerate([orders[0], orders[-1], *orders]):
                value = {}
                for role in order:
                    if role.startswith("teacher"):
                        value[role] = live.stream(teacher, tokens, host)
                        want = expected_teacher
                    else:
                        ad = vocab if role == "two_transfers" else candidate
                        value[role] = live.stream(net, tokens, host, ad, dispatch)
                        want = expected_student
                    if value[role]["delivered"] != want:
                        raise ValueError("A normal streamed request changed its actual generated IDs")
                if j >= 2:
                    normal_rows.append({"order": order, "roles": value})
                    save(REPORT / "progress.json", {"case": key, "rounds": len(normal_rows)})
        timing = stream_summary(normal_rows, plan["bootstrap"])
        outcomes.append({"case": key, "rounds": len(normal_rows), "metrics": timing, "raw": normal_rows,
                         "exact_live_32_step": proof, "actual_32_step_approximate_decode_counts": control["number_of_approximate_input_rows_by_decode_call"],
                         "gpu_before": start, "gpu_after": gpu_snapshot(DEVICE)})
        save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "cases": outcomes})
        print("Real streamed normal-request timing", case["name"], timing["ttft_ms"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(8)
    run(freeze())
