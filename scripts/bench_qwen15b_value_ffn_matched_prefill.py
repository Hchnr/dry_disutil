"""Recheck Qwen speed when the full teacher also captures its native prefill trunk."""

import argparse
import fcntl
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_compact_value_decode_graph import CompactValueDecodeGraphs
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value
from scripts import bench_qwen15b_value_ffn_capacity_runtime as runtime
from scripts.bench_qwen15b_value_ffn_prefill_graph import FixedPrefillReplay, ROWS

REPORT = runtime.REPORT / "matched_teacher_prefill"
ROLES = ("teacher_graph_a", "teacher_graph_b", "teacher_native", "student_graph")


class NativeTeacherInputs:
    def __init__(self, teacher):
        self.embedding = teacher.get_input_embeddings()
        self.original = SimpleNamespace(prefill=self.prefill)

    def prefill(self, ids, _host, _logical):
        return self.embedding(ids)

    @property
    def dispatch(self):
        return self

    logical_rows = None

    def __call__(self, ids, _seen):
        return self.embedding(ids)


def freeze(device):
    source = runtime.REPORT / "protocol.json"
    original = runtime.read(source)
    candidates = runtime.read(runtime.REPORT / "result.json")["requests"]
    cases = [c for c in original["cases"] if candidates[c["name"]]["status"] == "completed"]
    boot, = runtime.placements_snapshot([device])
    if boot["used_mib"] >= 2048 or boot["gpu_util_pct"] > 5 or len(cases) != 3:
        raise ValueError("Expected all three frozen requests and a low-load GPU")
    files = (Path(__file__), source, runtime.REPORT / "result.json",
             Path("scripts/bench_qwen15b_value_ffn_prefill_graph.py"), Path(runtime.__file__))
    plan = {"boot": boot, "device": str(device), "teacher": original["teacher"], "candidate": original["candidate"],
            "cases": cases, "orders": [[ROLES[i] for i in row] for row in ROWS] * 3,
            "sources_sha256": {str(p): sha256(p) for p in files},
            "scope": "The full teacher and qualified hybrid both receive identical fixed-shape trunk CUDA graph capture. "
                     "Teacher decode uses its native dense V/O; the hybrid uses the already audited compact V/O graph. "
                     "Check bitwise equivalence of each package to its own native reference; time true greedy 32-step "
                     "host delivery with teacher-graph A/A. Include the teacher's ordinary eager path as a same-run "
                     "control. Capture is outside timing and memory overhead is recorded separately."}
    REPORT.mkdir(parents=True, exist_ok=True)
    file = REPORT / "protocol.json"
    if file.exists():
        raise FileExistsError(file)
    save(file, plan)
    return plan


def summarize(rows):
    draws = np.random.default_rng(20261222).integers(len(rows), size=(10000, len(rows)))
    result = {}
    for metric in runtime.COLS:
        arms = {k: np.asarray([r["results"][k][metric] for r in rows]) for k in ROLES}

        def compare(a, b):
            delta = 100 * (a / b - 1)
            return {"median_pct": float(np.median(delta)),
                    "ci95_pct": np.quantile(np.median(delta[draws], axis=1), [0.025, 0.975]).tolist()}

        captured_teacher = (arms[ROLES[0]] + arms[ROLES[1]]) / 2
        aa = compare(arms[ROLES[0]], arms[ROLES[1]])
        comparison = compare(arms[ROLES[-1]], captured_teacher)
        stable = max(abs(v) for v in aa["ci95_pct"]) <= 5
        result[metric] = {"captured_teacher_AA": aa, "teacher_AA_qualified": stable,
                          "student_vs_captured_teacher": comparison,
                          "student_vs_native_teacher": compare(arms[ROLES[-1]], arms["teacher_native"]),
                          "captured_vs_native_teacher": compare(captured_teacher, arms["teacher_native"]),
                          "actual_medians_ms": {r: median(arms[r]) for r in ROLES},
                          "student_faster_than_captured_teacher": stable and comparison["ci95_pct"][1] < 0}
    return result


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    runtime.setup(device)
    teacher_path = Path(plan["teacher"]["path"])
    for name, digest in plan["teacher"]["sha256"].items():
        runtime.verify(teacher_path / name, digest)
    teacher = runtime.load_checkpoint(teacher_path, device)
    student = load_qwen_rank128_compact_value(plan["candidate"]["experimental_model_directory"], str(device))
    teacher_input, student_input = NativeTeacherInputs(teacher), runtime.FastVocabulary(student)
    results = {}
    for case in plan["cases"]:
        ids = torch.tensor(case["ids"], device=device)
        before = torch.cuda.memory_allocated(device)
        teacher_graph = FixedPrefillReplay(teacher, teacher_input.embedding(ids))
        after_teacher = torch.cuda.memory_allocated(device)
        decode = CompactValueDecodeGraphs(student, len(ids))
        with student_input.active():
            example = student_input.original.prefill(ids, case["ids"], student_input.dispatch.logical_rows)
            student_graph = FixedPrefillReplay(student, example)
        after_student = torch.cuda.memory_allocated(device)

        def execute(role, audit=False):
            if role == "teacher_native":
                return runtime.stream(teacher, ids, case, audit=audit)
            if role.startswith("teacher_graph"):
                with teacher_graph.active():
                    return runtime.stream(teacher, ids, case, teacher_input, audit=audit)
            with student_input.active(), decode.active(), student_graph.active():
                return runtime.stream(student, ids, case, student_input, audit=audit)

        native_t, teacher_control = execute("teacher_native", audit=True)
        fast_t, teacher_trace = execute("teacher_graph_a", audit=True)
        native_s, student_control = runtime.stream(student, ids, case, audit=True)
        fast_s, student_trace = execute("student_graph", audit=True)
        proof = {"teacher": runtime.parity(teacher_control, teacher_trace),
                 "student": runtime.parity(student_control, student_trace)}
        if any(not runtime.check_parity(row) for row in proof.values()):
            raise ValueError(f"Matched capture failed exact native parity for {case['name']}")
        del teacher_control, teacher_trace, student_control, student_trace
        if any(row["early_eos"] for row in (native_t, fast_t, native_s, fast_s)):
            raise ValueError("Premature EOS after shape preflight")
        rounds = []
        for order in plan["orders"]:
            rows = {role: execute(role)[0] for role in order}
            if any(row["early_eos"] or row["delivered"] !=
                   (fast_s if role == "student_graph" else fast_t)["delivered"] for role, row in rows.items()):
                raise ValueError("Timed output departed from the validated native ID stream")
            rounds.append({"order": order, "results": rows})
        name = case["name"]
        save(REPORT / f"{name}_details.json", {"rounds": rounds, "parity": proof,
             "graph_bytes": {"teacher_prefill": after_teacher - before, "student_prefill_and_decode": after_student - after_teacher},
             "prefill_replays": {"teacher": teacher_graph.replays, "student": student_graph.replays}})
        results[name] = summarize(rounds)
        print(name, results[name]["ttft_ms"], results[name]["wall_ms"], flush=True)
        save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "requests": results})
        del teacher_graph, student_graph, decode, example
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"))
