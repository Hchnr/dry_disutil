"""Measure exact single-token vocabulary acceleration on a fixed untied OLMo artifact."""

import argparse
import itertools
import statistics
from contextlib import ExitStack
from pathlib import Path

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, measure, parity, row_storage, wall_token_trace
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import ROOT, TEACHER, WORK, read, seal, verify
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import LastOnlySubspaceOutput, SingleTokenSubspaceInput

ROLES = ("teacher", "native", "optimized")
PG = Path("data/pg19/wiki_pg19_test.jsonl")


def freeze(role):
    data = read(ROOT / "plan.json")
    proof = read(ROOT / f"{role}.json")
    verify(ROOT / "plan.json", proof["plan_sha256"])
    tokenizer = Tokenizer.from_file(str(WORK / role / "tokenizer.json"))
    verify(WORK / role / "tokenizer.json", proof["tokenizer_sha256"])
    c4 = data["fresh"]["records"][0]
    pg = next(read_jsonl(PG))
    ids_pg = tokenizer.encode(pg["text"], add_special_tokens=False).ids
    paths = [Path(__file__), ROOT / "plan.json", ROOT / f"{role}.json", ROOT / "teacher_source_audit.json", PG,
             Path("scripts/bench_qwen15b_compiled_subspace.py"), Path("src/drydistill/qwen_vocab_subspace_runtime.py")]
    return seal(ROOT / f"runtime_{role}_protocol.json", {
        "settings": {"steps_including_first": GENERATED, "repeats": 10, "warmup": 2, "deterministic": True},
        "arms": list(ROLES),
        "cases": [{"id": c4["id"], "context": 128, "ids": c4["ids"][:128 + GENERATED - 1]},
                  {"id": pg["id"], "context": 384, "ids": ids_pg[:384 + GENERATED - 1]}],
        "sources": {str(path): sha256(path) for path in paths},
        "checkpoint": proof,
    })


def qualify(result):
    return (result["positions"] == result["bitwise_positions"] and result["same_ids"]
            and result["same_final_cache_layers"] == result["total_cache_layers"])


@torch.inference_mode()
def run(role, device, plan):
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(device)
    target = WORK / role
    proof = plan["checkpoint"]
    verify(target / "model.safetensors", proof["weight_sha256"])
    verify(target / "mapping.json", proof["mapping_sha256"])
    teacher = load_checkpoint(TEACHER, device)
    student = load_vocab_tail(target, device)
    if role == "input":
        implement = student.set_input_embeddings
        native = student.get_input_embeddings()
        optimized = SingleTokenSubspaceInput(native)
    else:
        implement = student.set_output_embeddings
        native = student.get_output_embeddings()
        optimized = LastOnlySubspaceOutput(native)

    result = {"protocol_sha256": sha256(ROOT / f"runtime_{role}_protocol.json"), "device": gpu_snapshot(device),
              "storage_bytes": {r: row_storage(m) for r, m in (("teacher", teacher), ("candidate", student))}, "cases": []}
    output = ROOT / f"runtime_{role}.json"
    with ExitStack() as stack:
        for model in (teacher, student):
            stack.enter_context(olmo_layer_rope(model))
        for case in plan["cases"]:
            size = case["context"]
            prefix = torch.tensor(case["ids"][:size], device=device)[None]
            suffix = torch.tensor(case["ids"][size:], device=device).reshape(-1, 1, 1)
            if suffix.shape[0] != plan["settings"]["steps_including_first"] - 1:
                raise ValueError("Incomplete frozen continuation")
            implement(native)
            original = [wall_token_trace(student, prefix, f) for f in (suffix, None)]
            implement(optimized)
            checks = {label: parity(trace, wall_token_trace(student, prefix, force))
                      for label, trace, force in zip(("forced", "free"), original, (suffix, None), strict=True)}
            row = {"id": case["id"], "context": size, "parity": checks, "qualified": all(map(qualify, checks.values()))}
            result["cases"].append(row)
            if not row["qualified"]:
                save(output, result)
                continue
            del original

            orders = list(itertools.permutations(ROLES))
            rows = []
            for i in range(plan["settings"]["warmup"] + plan["settings"]["repeats"]):
                order = orders[(i + len(result["cases"])) % len(orders)]
                sample = {"order": list(order)}
                for arm in order:
                    if arm != "teacher":
                        implement(native if arm == "native" else optimized)
                    sample[arm] = measure(teacher if arm == "teacher" else student, prefix, suffix, None, device)
                if i >= plan["settings"]["warmup"]:
                    rows.append(sample)
            row["rows"] = rows
            row["optimized_relative_percent"] = {}
            for ref in ("teacher", "native"):
                row["optimized_relative_percent"][ref] = {}
                for metric in ("ttft_ms", "decode_ms_per_token", "wall_ms"):
                    delta = [100 * (sample["optimized"][metric] / sample[ref][metric] - 1) for sample in rows]
                    row["optimized_relative_percent"][ref][metric] = {
                        "change": statistics.median(delta), "ci95": interval(delta, {"seed": 2026121939, "replicates": 10000})}
            save(output, result)
            print(case["id"], row["optimized_relative_percent"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("input", "head"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    run(args.role, torch.device(args.device), freeze(args.role))
