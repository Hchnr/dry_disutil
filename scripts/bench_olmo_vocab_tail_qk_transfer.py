"""Audit exact compact Q/K replay with the already deployed vocabulary lookup."""

import argparse
from contextlib import ExitStack, nullcontext
from itertools import permutations
from pathlib import Path
from statistics import median

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_sides import qualify
from bench_qwen15b_compiled_subspace import measure, parity, row_storage, wall_token_trace
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import ROOT as PRIOR, TEACHER, WORK, read, seal, verify

from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import SingleTokenSubspaceInput

ROOT = PRIOR.with_name("olmo3_vocab_tail_qk_transfer")
LOCK = ROOT / "protocol.json"
RESULT = ROOT / "result.json"
PRIOR_PROTOCOL = PRIOR / "runtime_input_protocol.json"
PRIOR_RESULT = PRIOR / "runtime_input.json"
PRIOR_PROTOCOL_SHA = "9b770ad9bf128221a00ce75ff23279e776aac7b9b8bba5b183b0ee7faa15054e"
PRIOR_RESULT_SHA = "0e22d8ebe58d909201ef7f5073ccf01fc636320590c4c4fc5094b7f494a8386c"
ROLES = ("teacher", "student_lookup", "student_lookup_qk")
ORDERS = tuple(permutations(ROLES)) * 2
METRICS = ("ttft_ms", "decode_ms_per_token", "wall_ms", "ttft_cuda_ms",
           "decode_cuda_ms_per_token", "cuda_ms", "request_peak_extra_bytes")


def freeze():
    verify(PRIOR_PROTOCOL, PRIOR_PROTOCOL_SHA)
    verify(PRIOR_RESULT, PRIOR_RESULT_SHA)
    old = read(PRIOR_PROTOCOL)
    result = read(PRIOR_RESULT)
    if result["protocol_sha256"] != PRIOR_PROTOCOL_SHA or not all(row["qualified"] for row in result["cases"]):
        raise ValueError("Expected the qualified vocabulary-only optimized student")
    student = WORK / "input"
    source = read(PRIOR / "teacher_source_audit.json")
    files = [Path(__file__), PRIOR_PROTOCOL, PRIOR_RESULT, PRIOR / "input.json", PRIOR / "teacher_source_audit.json",
             Path("src/drydistill/compact_projection_runtime.py"), Path("src/drydistill/compact_projection_graph.py"),
             Path("src/drydistill/compact_projection_prefill.py"), Path("src/drydistill/qwen_vocab_subspace_runtime.py"),
             Path("scripts/bench_qwen15b_compiled_subspace.py")]
    ROOT.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {
        "sources_sha256": {str(p): sha256(p) for p in files},
        "student": {"path": str(student), "params": old["checkpoint"]["parameters"], "sha256": {
            "model.safetensors": old["checkpoint"]["weight_sha256"],
            "mapping.json": old["checkpoint"]["mapping_sha256"],
            "tokenizer.json": old["checkpoint"]["tokenizer_sha256"],
            "config.json": sha256(student / "config.json"),
        }},
        "teacher": {"path": str(TEACHER), "params": 7298011136, "revision": source["revision"],
                    "sha256": {name: entry["verified_digest"] for name, entry in source["files"].items()
                               if name.endswith(".safetensors")}},
        "cases": old["cases"],
        "batch": 1,
        "steps_including_first": old["settings"]["steps_including_first"],
        "arms": list(ROLES),
        "warmup": 2,
        "orders": [list(order) for order in ORDERS],
        "precision": "Each case must preserve all BF16 vocabulary logits, all output IDs and all occupied "
                     "layer K/V bytes for both forced and free traces between the two same-weight joined arms.",
        "timing": "Original native SDPA and layerwise RoPE for all arms, synchronize first ID and deliver all "
                  "forced-continuation predictions together. Both student arms use the same instance of "
                  "SingleTokenSubspaceInput. Sole intervention is CompactProjectionRuntime.",
        "bootstrap": {"seed": 2026121939, "replicates": 10000},
    })


def summarize(rows, stats):
    return {
        "median": {role: {field: median(row[role][field] for row in rows) for field in METRICS}
                   for role in ROLES},
        "contrasts": {
            f"{candidate}_vs_{reference}": {
                field: relative(rows, candidate, reference, field, stats) for field in METRICS
            } for candidate, reference in (("student_lookup", "teacher"), ("student_lookup_qk", "teacher"),
                                           ("student_lookup_qk", "student_lookup"))
        },
    }


def relative(rows, candidate, reference, field, stats):
    changes = [100 * (row[candidate][field] / row[reference][field] - 1) for row in rows]
    return {"median_percent": median(changes), "paired_95_percent": interval(changes, stats)}


@torch.inference_mode()
def run(device):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    plan = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    record = {"protocol_sha256": sha256(LOCK), "gpu_start": gpu_snapshot(device), "cases": []}
    for role in ("student", "teacher"):
        p = plan[role]
        for name, digest in p["sha256"].items():
            verify(Path(p["path"]) / name, digest)
    if torch.cuda.mem_get_info(device)[0] < 30 * 2**30:
        raise RuntimeError("Need at least 30 GiB free for both checkpoints and two native cache paths")
    student = load_vocab_tail(Path(plan["student"]["path"]), device)
    student.set_input_embeddings(SingleTokenSubspaceInput(student.get_input_embeddings()))
    runtime = CompactProjectionRuntime(student)
    print("loaded student", plan["student"]["params"], len(runtime.decoder.replays), len(runtime.prefill.pairs), flush=True)
    teacher = load_checkpoint(Path(plan["teacher"]["path"]), device)
    print("loaded teacher", plan["teacher"]["params"], flush=True)
    if len(runtime.decoder.replays) != 64 or len(runtime.prefill.pairs) != 32:
        raise ValueError("Every Q/K projection must use the selected runtime")
    for label, model in (("teacher",teacher), ("student",student)):
        if model.dtype != torch.bfloat16 or sum(v.numel() for v in model.parameters()) != plan[label]["params"]:
            raise ValueError("Checkpoint layout or dtype changed")
    record["storage_bytes"] = {"teacher": row_storage(teacher), "student": row_storage(student)}
    record["active_projection_count"] = len(runtime.decoder.replays)
    record["active_prefill_pair_count"] = len(runtime.prefill.pairs)
    with ExitStack() as stack:
        for model in (teacher, student):
            stack.enter_context(olmo_layer_rope(model))
        for case in plan["cases"]:
            size = case["context"]
            prefix = torch.tensor(case["ids"][:size], device=device)[None]
            suffix = torch.tensor(case["ids"][size:], device=device).reshape(-1,1,1)
            if len(suffix) != plan["steps_including_first"] - 1:
                raise ValueError("Expected identical archived forced continuation")
            row = {"id": case["id"], "context": size, "parity": {}, "gpu_before": gpu_snapshot(device)}
            record["cases"].append(row)
            for policy, forced in (("forced", suffix), ("free", None)):
                baseline = wall_token_trace(student, prefix, forced)
                with runtime.active():
                    candidate = wall_token_trace(student, prefix, forced)
                row["parity"][policy] = parity(baseline, candidate)
                del baseline,candidate
            row["qualified"] = all(qualify(x) for x in row["parity"].values())
            save(RESULT, record)
            print(case["id"], "parity", {k:(v["bitwise_positions"],v["same_ids"],v["same_final_cache_layers"])
                                         for k,v in row["parity"].items()}, flush=True)
            if not row["qualified"]:
                continue
            rows = []
            for i, order in enumerate([ORDERS[-1], ORDERS[-2], *ORDERS]):
                measured = {"order": list(order)}
                for role in order:
                    with runtime.active() if role == "student_lookup_qk" else nullcontext():
                        measured[role] = measure(teacher if role == "teacher" else student,
                                                 prefix, suffix, None, device)
                if measured["student_lookup"]["ids"] != measured["student_lookup_qk"]["ids"]:
                    raise ValueError("Same-weight forced token delivery changed during timing")
                if i >= plan["warmup"]:
                    rows.append(measured)
            row["rows"] = rows
            row["stats"] = summarize(rows, plan["bootstrap"])
            row["gpu_after"] = gpu_snapshot(device)
            save(RESULT, record)
            print(case["id"], row["stats"]["contrasts"]["student_lookup_qk_vs_student_lookup"], flush=True)
    record["gpu_final"] = gpu_snapshot(device)
    save(RESULT, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--device", default="cuda:2")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(torch.device(args.device))
