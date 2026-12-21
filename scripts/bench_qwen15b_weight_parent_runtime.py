"""Measure the admitted Qwen weight-parent checkpoint with a fused logical head."""

import argparse
from hashlib import sha256 as tensor_hash
from itertools import permutations
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, measure, parity, row_storage, wall_token_trace
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from score_qwen15b_vocab_subspace import model_for, read
from score_qwen15b_weight_parent_tail_natural import restore

from drydistill import qwen_weight_parent_tail_residual as decode
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_packed_tail_residual import AMPLITUDE_DIVISOR
from drydistill.qwen_vocab_subspace_runtime import CapturedLastOnlyOutput
from scripts.ifeval_run import verify

BASE = Path("reports/query_compact/qwen15b_weight_parent_tail_residual")
PREVIOUS = BASE.with_name("qwen15b_rank128_script_repair") / "exact_native_runtime/protocol.json"
REPORT = BASE / "exact_parent_runtime"
LOCK, RESULT = REPORT / "protocol.json", REPORT / "result.json"
ROLES = ("teacher", "native", "fused")
ORDERS = tuple(permutations(ROLES))
SCALE_SHA256 = "2528591c35da697f6e97cbab9e8a5e204bf33923ae0d50d0d82b25e2c7065a3e"


def freeze():
    if LOCK.exists():
        return checked()
    original = read(PREVIOUS)
    strict = BASE / "strict_prior_natural/decision.json"
    if read(strict)["strict_all_ten_pass"] is not True:
        raise ValueError("The registered entity did not pass strict natural-text quality")
    cases = []
    for case in original["cases"]:
        context = case["context"]
        index = 0 if context == 64 else 1
        if len(case["request_ids"][index]) != context + GENERATED - 1:
            raise ValueError("Wrong size for the originally archived request window")
        cases.append({"context": context, "document": case["documents"][index],
                      "ids": case["request_ids"][index]})
    receipt = BASE / "construction.json"
    sources = [Path(__file__), PREVIOUS, strict, receipt, BASE / "plan.json",
               Path("scripts/bench_qwen15b_compiled_subspace.py"),
               Path("src/drydistill/qwen_parent_residual_kernel.py"),
               Path("src/drydistill/qwen_morphology_tail_residual.py"),
               Path("src/drydistill/qwen_weight_parent_tail_residual.py"),
               Path("src/drydistill/qwen_vocab_subspace_runtime.py")]
    protocol = {
        "sources_sha256": {str(path): sha256(path) for path in sources}, "cases": cases,
        "student": read(receipt), "teacher": original["models"]["teacher"], "bootstrap": original["bootstrap"],
        "orders": [list(order) for round_index in range(3) for order in (ORDERS if round_index % 2 == 0 else ORDERS[::-1])],
        "execution": "All arms use native BF16 SDPA, DynamicCache, full logical vocabulary and optionally the "
                     "same last-output graph wrapper. The fused student changes only logical parent residual "
                     "expansion. Check forced and free trajectories before any timing.",
        "fused_multiply_add": True,
        "native_coefficient_scale_f32_sha256": SCALE_SHA256,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    save(LOCK, protocol)
    return protocol


def checked():
    protocol = read(LOCK)
    for path, digest in protocol["sources_sha256"].items():
        verify(Path(path), digest)
    return protocol


def load_student(receipt, device):
    folder = Path(receipt["path"])
    for filename, digest in receipt["files"].items():
        verify(folder / filename, digest)
    arrays = load_file(folder / "vocabulary.safetensors")
    decoded, _, _, _ = decode.decode_weight_parent(arrays["coefficients"], arrays["basis"])
    c, b = decoded.float(), arrays["basis"].float()
    gram = b @ b.T
    products = c @ gram
    energy = products * c
    scale = energy.sum(-1).clamp_min(1e-20).sqrt() / AMPLITUDE_DIVISOR
    if tensor_hash(scale.numpy().tobytes()).hexdigest() != SCALE_SHA256:
        raise ValueError("The runtime scale does not match the native artifact bitwise")

    def exact_scale(coefficients, basis):
        if (not coefficients.view(torch.int16).equal(decoded.view(torch.int16))
            or not basis.view(torch.int16).equal(arrays["basis"].view(torch.int16))):
            raise ValueError("The native scale was requested with different physical factors")
        return scale

    raw = model_for(SimpleNamespace(work=folder.parent, device=device), folder.name)
    with patch.object(decode, "coefficient_scale", exact_scale):
        return restore(raw)


def selected(model, output):
    model.set_output_embeddings(output)
    return model


def check_parity(result):
    return (result["positions"] == result["bitwise_positions"] == GENERATED
            and result["same_ids"] and result["same_final_cache_layers"] == result["total_cache_layers"] == 28)


@torch.inference_mode()
def run(device):
    plan = checked()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    teacher_id = plan["teacher"]
    path = Path(teacher_id["path"])
    for filename, digest in teacher_id["sha256"].items():
        verify(path / filename, digest)
    teacher = load_checkpoint(path, device)
    student = load_student(plan["student"], device)
    if (sum(x.numel() for x in teacher.parameters()) != teacher_id["parameters"]
        or sum(x.numel() for x in student.parameters()) != plan["student"]["parameters"]):
        raise ValueError("Benchmark loaded a different model size")
    models = {"teacher": teacher, "native": student, "fused": student}
    dense, native = teacher.get_output_embeddings(), student.get_output_embeddings()
    optimized = FusedParentResidualOutput(native, plan["fused_multiply_add"])
    originals = {"teacher": dense, "native": native, "fused": native}
    implementations = {"teacher": dense, "native": native, "fused": optimized}
    graphs = {role: CapturedLastOnlyOutput(head) for role, head in implementations.items()}
    observations = []
    for case in plan["cases"]:
        n = case["context"]
        prefix = torch.tensor(case["ids"][:n], device=device)[None]
        forced = torch.tensor(case["ids"][n:], device=device).reshape(-1, 1, 1)
        proof, greedy, reference_ids = {}, {}, {}
        for role in ROLES:
            proof[role] = {}
            for mode, inputs in (("forced", forced), ("free", None)):
                expected = wall_token_trace(selected(models[role], originals[role]), prefix, inputs)
                candidate = wall_token_trace(selected(models[role], graphs[role]), prefix, inputs)
                proof[role][mode] = parity(expected, candidate)
                if mode == "free":
                    greedy[role] = expected[1][:-1].contiguous()
                    reference_ids[role] = expected[1].flatten().tolist()
        passed = all(check_parity(item) for role in ROLES for item in proof[role].values())
        item = {"context": n, "document": case["document"], "parity_passed": passed, "proof": proof,
                "gpu_before_timing": gpu_snapshot(device)}
        if passed:
            timings = []
            for index, order in enumerate([*ORDERS[:2], *plan["orders"]]):
                record = {}
                for role in order:
                    result = measure(selected(models[role], graphs[role]), prefix, greedy[role], None, device)
                    if result["ids"] != reference_ids[role]:
                        raise ValueError("Timing did not deliver the verified request output")
                    record[role] = result
                if index >= 2:
                    timings.append({"order": order, "values": record})
            comparisons = {}
            for left, right in (("fused", "native"), ("fused", "teacher"), ("native", "teacher")):
                comparisons[f"{left}_vs_{right}"] = {}
                for field in ("ttft_ms", "decode_ms_per_token", "wall_ms", "cuda_ms"):
                    values = [100 * (row["values"][left][field] / row["values"][right][field] - 1) for row in timings]
                    comparisons[f"{left}_vs_{right}"][field] = {"median_pct": median(values),
                                                                 "ci95_pct": interval(values, plan["bootstrap"])}
            item |= {"comparisons": comparisons, "rounds": timings, "gpu_after_timing": gpu_snapshot(device)}
        observations.append(item)
        print(n, passed, item.get("comparisons", {}), flush=True)
        save(RESULT.with_suffix(".pending.json"), {"protocol_sha256": sha256(LOCK), "cases": observations})
    selected(teacher, dense)
    selected(student, native)
    save(RESULT, {"protocol_sha256": sha256(LOCK), "device": device, "cases": observations,
                  "weights": {"teacher": row_storage(teacher), "student": row_storage(student)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="action", required=True)
    phases.add_parser("freeze")
    phases.add_parser("run").add_argument("device")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.device)
