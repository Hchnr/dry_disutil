"""Benchmark the qualified 3.1762% Qwen with real per-token delivery."""

import argparse
import fcntl
import hashlib
import os
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.qwen_compact_value_decode_graph import CompactValueDecodeGraphs
from drydistill.qwen_input_complement import load_qwen_input_complement
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value
from drydistill.qwen_streaming_input import DeliveredQwenInput
from scripts.bench_olmo32b_combined_teacher_replay import placements_snapshot
from scripts.bench_qwen15b_compiled_subspace import parity
from scripts.bench_qwen15b_weight_parent_runtime import check_parity
from scripts.compression_nll import load_checkpoint
from scripts.release_qwen15b_3109334_input_complement import LEGACY, REPORT as OLD, read, setup, verify

ROOT = Path("reports/query_compact/qwen15b_rank128_value_ffn_capacity_exchange")
REPORT = ROOT / "greedy_runtime"
STEPS = 32
ROLES = ("teacher_a", "teacher_b", "parent_fast", "hybrid_native", "hybrid_vocab", "hybrid_graph")
COLS = ("ttft_ms", "wall_ms", "decode_mean_ms", "decode_p95_ms")
SEED = 20261221


def orders():
    # Even-order Williams design: positions and directed adjacent pairs are balanced.
    first = (0, 1, 5, 2, 4, 3)
    rows = [tuple(ROLES[(i + shift) % len(ROLES)] for i in first) for shift in range(len(ROLES))]
    return [list(row) for row in [*rows, *reversed(rows)]]


def freeze(device):
    receipt_file = ROOT / "qualification_receipt.json"
    original = OLD / "release_receipt.json"
    legacy = LEGACY / "protocol.json"
    qualified, parent, past = map(read, (receipt_file, original, legacy))
    for name, digest in qualified["source_sha256"].items():
        verify(ROOT / name, digest)
    if (qualified["qualification"] != "pass" or qualified["strict_original_panel_passes"] != 10
            or qualified["general_multiple_choice_items"] != 14256):
        raise ValueError("Expected the independently qualified compact V/O and FFN artifact")
    candidate_path = Path(qualified["experimental_model_directory"])
    verify(candidate_path / "model.safetensors", qualified["physical_model_sha256"])
    boot, = placements_snapshot([device])
    if boot["used_mib"] >= 2048 or boot["gpu_util_pct"] > 5:
        raise ValueError("Use a low-load GPU and retain the within-round teacher A/A check")
    cases = [{k: c[k] for k in ("name", "ids", "documents", "context")} for c in past["requests"]]
    test = Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl")
    old_documents = {str(d) for case in cases for d in case["documents"]}
    tokenization = Tokenizer.from_file(str(candidate_path / "tokenizer.json"))
    rows = sorted(read_jsonl(test), key=lambda item: hashlib.sha256(f"drydistill-vff-runtime-v1/{item['id']}".encode()).digest())
    for row in rows:
        if row["id"] in old_documents:
            continue
        ids = tokenization.encode(row["text"], add_special_tokens=False).ids
        if len(ids) >= 1024:
            cases.append({"name": "b1_c4_1024", "ids": [ids[:1024]], "documents": [row["id"]], "context": 1024})
            break
    if len(cases) != 3:
        raise ValueError("No unseen eligible long C4 request")
    anchors = (Path(__file__), receipt_file, original, legacy, test, candidate_path / "qwen_input_complement.json",
               Path("src/drydistill/qwen_compact_value_decode_graph.py"), Path("src/drydistill/qwen_streaming_input.py"),
               Path("src/drydistill/qwen_rank128_compact_value.py"))
    plan = {"device": str(device), "candidate": qualified, "parent": parent, "teacher": past["teacher"],
            "sources_sha256": {str(p): sha256(p) for p in anchors}, "gpu_before": boot, "cases": cases,
            "paired_orders": orders(), "steps": STEPS, "scope": "Full BF16 natural greedy. Each predicted ID "
            "is actually transferred to the host and only that ID is fed back. Check full logits and valid K/V "
            "between the hybrid native model, same hybrid fast vocabulary, and hybrid V/O graph. The qualified "
            "3.109% model uses the same fast vocabulary route. Capture CUDA graphs outside the timed boundary. "
            "Use no timed forced continuation. If any arm emits EOS before the last step, retain output audit "
            "but omit matched latency for that case. Two copies of the same teacher act as the timing reference.",
            "quality_gate": "A/A 95% teacher ratio intervals wholly within ±5%, and +5% full-request upper bound. "
                            "Also report first-token and verified superiority separately."}
    REPORT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists():
        raise FileExistsError(lock)
    save(lock, plan)
    return plan


class FastVocabulary:
    def __init__(self, model):
        self.model = model
        self.original = model.get_input_embeddings()
        self.head = model.get_output_embeddings()
        self.fused_head = FusedParentResidualOutput(self.head, True).eval()
        self.dispatch = DeliveredQwenInput(self.original)

    @contextmanager
    def active(self):
        self.model.set_output_embeddings(self.fused_head)
        try:
            yield self
        finally:
            self.model.set_output_embeddings(self.head)


@torch.inference_mode()
def stream(model, prefix, case, vocab=None, *, audit=False):
    device = prefix.device
    torch.cuda.synchronize(device)
    resident = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = monotonic()
    kwargs = ({"input_ids": prefix} if vocab is None else
              {"inputs_embeds": vocab.original.prefill(prefix, case["ids"], vocab.dispatch.logical_rows)})
    cache, delivered, times, history, prediction = None, [], [], [], []
    for step in range(STEPS):
        out = model(**kwargs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        ids = out.logits[:, -1].argmax(-1, keepdim=True)
        host = ids.flatten().tolist()
        times.append(monotonic())
        delivered.append(host)
        if audit:
            if out.logits.shape != (len(prefix), 1, 151936) or out.logits.dtype != torch.bfloat16:
                raise ValueError("The online benchmark changed the original logical vocabulary")
            history.append(out.logits)
            prediction.append(ids)
        if step + 1 < STEPS:
            kwargs = {"input_ids": ids} if vocab is None else {"inputs_embeds": vocab.dispatch(ids, host)}
    if cache.get_seq_length() != prefix.shape[1] + STEPS - 1:
        raise ValueError("Live native request changed its KV length")
    intervals = [(y - x) * 1000 for x, y in zip(times, times[1:])]
    record = {"ttft_ms": 1000 * (times[0] - start), "wall_ms": 1000 * (times[-1] - start),
              "decode_mean_ms": sum(intervals) / len(intervals), "decode_p95_ms": float(np.percentile(intervals, 95)),
              "peak_extra_bytes": torch.cuda.max_memory_allocated(device) - resident, "delivered": delivered,
              "early_eos": any(model.config.eos_token_id in row for row in delivered[:-1])}
    result = (torch.stack(history), torch.stack(prediction), cache) if audit else None
    return record, result


def summarize(rows):
    random = np.random.default_rng(SEED)
    picks = random.integers(len(rows), size=(10000, len(rows)))
    result = {}
    for metric in COLS:
        arms = {role: np.asarray([row["results"][role][metric] for row in rows]) for role in ROLES}

        def paired(x, y):
            ratio = 100 * (x / y - 1)
            interval = np.percentile(np.median(ratio[picks], axis=1), [2.5, 97.5]).tolist()
            return {"median_pct": float(np.median(ratio)), "ci95_pct": interval}

        teacher = (arms["teacher_a"] + arms["teacher_b"]) / 2
        same = paired(arms["teacher_a"], arms["teacher_b"])
        qualified = max(abs(x) for x in same["ci95_pct"]) <= 5
        via_graph = paired(arms["hybrid_graph"], teacher)
        result[metric] = {"per_role_median_ms": {k: median(v) for k, v in arms.items()}, "teacher_a_a": same,
                          "teacher_a_a_qualified": qualified, "hybrid_graph_vs_teacher": via_graph,
                          "hybrid_native_vs_teacher": paired(arms["hybrid_native"], teacher),
                          "hybrid_graph_vs_hybrid_vocab": paired(arms["hybrid_graph"], arms["hybrid_vocab"]),
                          "hybrid_graph_vs_parent_fast": paired(arms["hybrid_graph"], arms["parent_fast"]),
                          "hybrid_graph_vs_hybrid_native": paired(arms["hybrid_graph"], arms["hybrid_native"]),
                          "graph_within_5pct_of_teacher": qualified and via_graph["ci95_pct"][1] <= 5,
                          "graph_faster_than_teacher": qualified and via_graph["ci95_pct"][1] < 0}
    return result


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    setup(device)
    teacher_path = Path(plan["teacher"]["path"])
    for name, digest in plan["teacher"]["sha256"].items():
        verify(teacher_path / name, digest)
    before = torch.cuda.memory_allocated(device)
    teacher = load_checkpoint(teacher_path, device)
    after_teacher = torch.cuda.memory_allocated(device)
    parent = load_qwen_input_complement(plan["parent"]["release_checkpoint"], str(device))
    after_parent = torch.cuda.memory_allocated(device)
    hybrid = load_qwen_rank128_compact_value(plan["candidate"]["experimental_model_directory"], str(device))
    after_hybrid = torch.cuda.memory_allocated(device)
    sizes = [sum(p.numel() for p in model.parameters()) for model in (teacher, parent, hybrid)]
    if sizes != [plan["teacher"]["parameters"], plan["parent"]["parameters"], plan["candidate"]["parameters"]]:
        raise ValueError("The independently loaded timing models have different physical capacities")
    save(REPORT / "memory.json", {"parameters": sizes, "incremental_active_bytes":
                                 [y-x for x, y in zip((before, after_teacher, after_parent),
                                                     (after_teacher, after_parent, after_hybrid), strict=True)]})
    fast_parent, fast_hybrid = FastVocabulary(parent), FastVocabulary(hybrid)
    result = {}
    for case in plan["cases"]:
        name = case["name"]
        ids = torch.tensor(case["ids"], device=device)
        allocated = torch.cuda.memory_allocated(device)
        graph = CompactValueDecodeGraphs(hybrid, len(ids))
        torch.cuda.synchronize(device)
        graph_memory = torch.cuda.memory_allocated(device) - allocated

        def execute(role, audit=False):
            if role.startswith("teacher"):
                return stream(teacher, ids, case, audit=audit)
            if role == "hybrid_native":
                return stream(hybrid, ids, case, audit=audit)
            runtime = fast_parent if role == "parent_fast" else fast_hybrid
            with runtime.active(), graph.active() if role == "hybrid_graph" else nullcontext():
                return stream(runtime.model, ids, case, vocab=runtime, audit=audit)

        reference, original = execute("hybrid_native", audit=True)
        start_calls = graph.calls
        checked = {}
        for role in ("hybrid_vocab", "hybrid_graph"):
            record, trace = execute(role, audit=True)
            checked[role] = parity(original, trace)
            if not check_parity(checked[role]):
                raise ValueError(f"{name} {role} failed full BF16 output or dynamic cache parity")
            del trace
        actual_calls = graph.calls - start_calls
        if actual_calls != len(graph.projections) * (STEPS - 1):
            raise ValueError(f"The exact graph route missed active compact module calls: {actual_calls}")
        parent_reference, parent_native = stream(parent, ids, case, audit=True)
        parent_result, parent_checked = execute("parent_fast", audit=True)
        old_proof = parity(parent_native, parent_checked)
        if not check_parity(old_proof):
            raise ValueError("The parent optimized comparator diverged from its own native weights")
        del original, parent_native, parent_checked
        t1, _ = execute("teacher_a")
        t2, _ = execute("teacher_b")
        if t1["delivered"] != t2["delivered"]:
            raise ValueError("Teacher A/A did not agree in actual greedy generation")
        save(REPORT / f"{name}_exactness.json", {"both_hybrid_routes": checked, "parent_fast": old_proof,
             "graph_actual_replays": actual_calls, "graph_active_bytes": graph_memory})
        if any(x["early_eos"] for x in (t1, t2, parent_reference, parent_result, reference, record)):
            result[name] = {"status": "early natural EOS", "relative_timing": None}
        else:
            expected = {r: t1["delivered"] if r.startswith("teacher") else
                        (parent_reference["delivered"] if r == "parent_fast" else reference["delivered"]) for r in ROLES}
            for role in ROLES:
                execute(role)
            rounds = []
            for order in plan["paired_orders"]:
                rows = {role: execute(role)[0] for role in order}
                if any(row["early_eos"] or row["delivered"] != expected[role] for role, row in rows.items()):
                    raise ValueError("Timed transactions varied from actual validated host deliveries")
                rounds.append({"order": order, "results": rows})
            save(REPORT / f"{name}_rounds.json", rounds)
            result[name] = {"status": "completed", "relative_timing": summarize(rounds)}
        print(name, result[name], flush=True)
        save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "requests": result})
        del graph
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default=0, type=int)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"))
