"""Benchmark FFN prefill padding without repeatedly copying the full FFN matrices."""

import argparse
import fcntl
import os
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_compact_value_decode_graph import CompactValueDecodeGraphs
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value
from scripts import bench_qwen15b_value_ffn_capacity_runtime as runtime
from scripts.bench_qwen15b_value_ffn_aligned_prefill import ALIGNMENT, AlignedTrunkWeights, REPORT as PREVIOUS
from scripts.bench_qwen15b_value_ffn_matched_prefill import NativeTeacherInputs
from scripts.bench_qwen15b_value_ffn_prefill_graph import FixedPrefillReplay, ROWS

REPORT = PREVIOUS / "padded_backing"
ROLES = ("teacher_a", "teacher_b", "student_scratch", "student_backed")


class PaddedFFNViews:
    """Share logical FFN parameter storage with zero-padded prefill operands."""

    def __init__(self, model):
        self.factors = []
        self.padding_bytes = 0
        for layer in model.model.layers:
            for name in ("gate_proj", "up_proj", "down_proj"):
                module = getattr(layer.mlp, name)
                rows, cols = module.weight.shape
                down = name == "down_proj"
                padded = (cols if down else rows)
                padded = (padded + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
                shape = (rows, padded) if down else (padded, cols)
                if shape == (rows, cols):
                    continue
                if module.bias is not None:
                    raise ValueError("This exact logical-view route expects bias-free Qwen FFN matrices")
                weight = module.weight.detach()
                matrix = weight.new_zeros(shape)
                logical = matrix[:rows, :cols]
                logical.copy_(weight)
                if not logical.view(torch.int16).equal(weight.view(torch.int16)):
                    raise ValueError("Padded backing did not preserve logical parameter bits")
                module.weight = nn.Parameter(logical, requires_grad=False)
                self.padding_bytes += (matrix.numel() - logical.numel()) * matrix.element_size()
                self.factors.append((module, matrix, down))

    @staticmethod
    def forward(module, matrix, down, hidden):
        width = module.weight.shape[1]
        if hidden.ndim != 3 or hidden.shape[1] <= 1:
            return F.linear(hidden, module.weight.contiguous())
        if down:
            return F.linear(F.pad(hidden, (0, matrix.shape[1]-width)), matrix)
        return F.linear(hidden, matrix)[..., :module.weight.shape[0]]

    @contextmanager
    def active(self):
        with ExitStack() as patches:
            for module, matrix, down in self.factors:
                def apply(x, *, m=module, w=matrix, is_down=down):
                    return self.forward(m, w, is_down, x)

                patches.enter_context(patch.object(module, "forward", apply))
            yield


def freeze(device):
    ref = PREVIOUS / "protocol.json"
    output = PREVIOUS / "result.json"
    earlier, proven = map(runtime.read, (ref, output))
    if len(proven["requests"]) != 3:
        raise ValueError("Need all scope-matched scratch shape observations")
    boot, = runtime.placements_snapshot([device])
    if boot["used_mib"] >= 2048 or boot["gpu_util_pct"] > 5:
        raise ValueError("Benchmark requires low load at admission")
    pins = (Path(__file__), ref, output, Path("scripts/bench_qwen15b_value_ffn_aligned_prefill.py"))
    plan = {"device": str(device), "cases": earlier["cases"], "teacher": earlier["teacher"], "candidate": earlier["candidate"],
            "gpu_before": boot, "sources": {str(p): sha256(p) for p in pins},
            "orders": [[ROLES[i] for i in row] for row in ROWS] * 3,
            "scope": "Compare runtime scratch vs shared padded backing of the same BF16 checkpoint. For-backed "
                     "prefill the logical parameter entries and padded operands alias one allocation; normal decode "
                     "uses the original contiguous GEMM width. Require bitwise parity with FFN-only scratch "
                     "padding and true 32-step host IDs on every shape for time claims. The scratch arithmetic itself "
                     "differs from native, so this prefill path remains an explicit numerical option. "
                     "Full teacher receives the same fixed-shape prefill graph and unchanged native decode."}
    REPORT.mkdir(exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists():
        raise FileExistsError(path)
    save(path, plan)
    return plan


def stats(rounds):
    raw = {r: {k: np.array([row["results"][r][k] for row in rounds]) for k in runtime.COLS} for r in ROLES}
    draws = np.random.default_rng(20261223).integers(len(rounds), size=(10000, len(rounds)))
    out = {}
    for metric in runtime.COLS:
        a, b, scratch, backed = [raw[r][metric] for r in ROLES]

        def compare(x,y):
            spread = 100*(x/y-1)
            return {"median_pct": float(np.median(spread)),
                    "ci95_pct": np.quantile(np.median(spread[draws], axis=1), [0.025,0.975]).tolist()}

        out[metric] = {"teacher_AA": compare(a,b), "backed_vs_teacher": compare(backed, (a+b)/2),
                       "backed_vs_scratch": compare(backed, scratch),
                       "per_role_median_ms": {name: median(raw[name][metric]) for name in ROLES}}
    return out


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    runtime.setup(device)
    t = Path(plan["teacher"]["path"])
    for name,value in plan["teacher"]["sha256"].items():
        runtime.verify(t / name, value)
    teacher = runtime.load_checkpoint(t, device)
    path = plan["candidate"]["experimental_model_directory"]
    scratch = load_qwen_rank128_compact_value(path, str(device))
    backed = load_qwen_rank128_compact_value(path, str(device))
    aligned = AlignedTrunkWeights(scratch)
    owner = PaddedFFNViews(backed)
    selected = [n for n, e in aligned.entries.items() if e[1] == "ffn"]
    if len(selected) != len(owner.factors) or sum(p.numel() for p in backed.parameters()) != plan["candidate"]["parameters"]:
        raise ValueError("Shared prefill backing changed the persisted capacity or supported module set")
    t_input = NativeTeacherInputs(teacher)
    s_input, b_input = runtime.FastVocabulary(scratch), runtime.FastVocabulary(backed)
    results = {}
    for case in plan["cases"]:
        ids = torch.tensor(case["ids"], device=device)
        t_graph = FixedPrefillReplay(teacher, t_input.embedding(ids))
        s_decode = CompactValueDecodeGraphs(scratch, len(ids))
        b_decode = CompactValueDecodeGraphs(backed, len(ids))
        with aligned.active(selected):
            s_graph = FixedPrefillReplay(scratch, s_input.original.prefill(ids, case["ids"], s_input.dispatch.logical_rows))
        with owner.active():
            b_graph = FixedPrefillReplay(backed, b_input.original.prefill(ids, case["ids"], b_input.dispatch.logical_rows))

        def execute(role, audit=False):
            if role.startswith("teacher"):
                with t_graph.active():
                    return runtime.stream(teacher, ids, case, t_input, audit=audit)
            is_backed = role == "student_backed"
            graph, decode, net, vocab = (b_graph,b_decode,backed,b_input) if is_backed else (s_graph,s_decode,scratch,s_input)
            with vocab.active(), decode.active(), graph.active(), owner.active() if is_backed else nullcontext():
                return runtime.stream(net, ids, case, vocab, audit=audit)

        expected = {k: execute(k, audit=k.startswith("student")) for k in ROLES}
        proof = runtime.parity(expected["student_scratch"][1], expected["student_backed"][1])
        rounds = []
        if (runtime.check_parity(proof) and not any(r[0]["early_eos"] for r in expected.values())
                and expected["teacher_a"][0]["delivered"] == expected["teacher_b"][0]["delivered"]):
            for order in plan["orders"]:
                row = {role: execute(role)[0] for role in order}
                if any(v["delivered"] != expected[k][0]["delivered"] for k,v in row.items()):
                    raise ValueError("Captured requests must retain every observed real token")
                rounds.append({"order": order, "results": row})
        name = case["name"]
        save(REPORT/f"{name}_details.json", {"audit": proof, "rounds": rounds})
        results[name] = {"bitwise_to_scratch_aligned": runtime.check_parity(proof),
                         "relative_timing": stats(rounds) if rounds else None}
        save(REPORT/"result.json", {"protocol_sha256": sha256(REPORT/"protocol.json"),
             "padded_parameter_view_bytes": owner.padding_bytes, "scratch_aligned_bytes": aligned.scratch.numel()*aligned.scratch.element_size(),
             "requests": results})
        print(name, results[name], flush=True)
        del expected, t_graph, s_decode, b_decode, s_graph, b_graph
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default=0, type=int)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"))
