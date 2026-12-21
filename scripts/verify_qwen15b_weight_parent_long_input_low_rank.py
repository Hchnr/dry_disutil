"""Check the new single-token path in real long requests that contain low-rank continuation IDs."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_qwen15b_compiled_subspace import GENERATED, parity, wall_token_trace
import bench_qwen15b_weight_parent_runtime as original
from bench_qwen15b_weight_parent_long_input import DEVICE, LOCK, OUT, WORKSPACE, check_trace
from prepare_qwen15b_weight_parent_runtime import prepared_student
from score_qwen15b_vocab_subspace import read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_parent_residual_input_kernel import FusedSingleTokenParentInput
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput


SALT = "qwen15b-real-c4-low-rank-continuation-parity-v1"
PROTOCOL = OUT / "low_rank_continuation_protocol.json"


def freeze():
    main = read(LOCK)
    case = original.BASE / "fresh_natural_tail/protocol.json"
    catalog = read(case)["new_c4"]
    path = Path(catalog["path"])
    if sha256(path) != catalog["sha256"]:
        raise ValueError("The archived independent C4 shard changed")
    student = Path(main["student"]["path"])
    info = read(student / "mapping.json")
    rows = info["tail_to_prototype"]
    bound = info["physical_size"]
    tokenizer = Tokenizer.from_file(str(student / "tokenizer.json"))
    context = main["archived_case"]["context"]
    wanted = {int(r["id"].rsplit("-", 1)[-1]): r for r in catalog["records"]}
    candidates = {}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for i, line in enumerate(source):
            if i not in wanted:
                continue
            doc = wanted[i]
            tokens = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False).ids[:2048]
            if token_hash(tokens) != doc["token_sha256"]:
                raise ValueError("A selected public C4 document token identity changed")
            position = next((j for j in range(context, len(tokens) - (GENERATED - 2)) if rows[tokens[j]] >= bound), None)
            if position is not None:
                example = tokens[position - context:position + GENERATED - 1]
                candidates[doc["id"]] = {"id": doc["id"], "token_sha256": token_hash(example), "ids": example,
                    "context": context, "source_start": position - context,
                    "low_rank_input_positions": [j for j, token in enumerate(example[context:], start=1) if rows[token] >= bound]}
            if i == max(wanted):
                break
    order = sorted(candidates, key=lambda x: hashlib.sha256(f"{SALT}/{x}".encode()).digest())
    if len(order) < 2:
        raise ValueError("The prior frozen natural C4 source lacks enough true low-rank continuation examples")
    result = {"sources_sha256": {str(p): sha256(p) for p in (LOCK, case, Path(__file__))}, "exact_source_sha256": sha256(path),
              "policy": "Earliest actual near input in a contiguous 320+31 token window per archived C4 document; fixed hash ordering, "
                        "first two eligible documents. Distinct real texts and unchanged source. Full exact comparison only; no timing.",
              "cublas_workspace_config": WORKSPACE, "student": main["student"], "cases": [candidates[k] for k in order[:2]]}
    if PROTOCOL.exists() and read(PROTOCOL) != result:
        raise ValueError("Frozen real low-rank verification cases changed")
    if not PROTOCOL.exists():
        save(PROTOCOL, result)
    return result


@torch.inference_mode()
def run(plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use exact matching cuBLAS workspace")
    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    model = prepared_student(plan["student"], str(DEVICE))
    native_input, native_output = model.get_input_embeddings(), model.get_output_embeddings()
    fused_input = FusedSingleTokenParentInput(native_input).eval()
    fused_output = FusedParentResidualOutput(native_output, True).eval()
    physical = native_input.logical_rows.cpu().tolist()
    threshold = native_input.weight.size(0)
    tested = []
    for case in plan["cases"]:
        context = case["context"]
        ids = case["ids"]
        prefix = torch.tensor(ids[:context], device=DEVICE)[None]
        forced = torch.tensor(ids[context:], device=DEVICE).reshape(-1, 1, 1)
        modes = {}
        for mode, suffix in (("forced", forced), ("free", None)):
            model.set_input_embeddings(native_input)
            model.set_output_embeddings(native_output)
            base = wall_token_trace(model, prefix, suffix)
            model.set_input_embeddings(fused_input)
            model.set_output_embeddings(fused_output)
            candidate = wall_token_trace(model, prefix, suffix)
            check_trace(base, context)
            check_trace(candidate, context)
            modes[mode] = parity(base, candidate)
            if mode == "free":
                modes[mode]["real_low_rank_input_count"] = sum(physical[t] >= threshold for t in base[1].flatten().tolist()[:-1])
            else:
                modes[mode]["real_low_rank_input_count"] = len(case["low_rank_input_positions"])
            del base, candidate
        tested.append({"case": case["id"], "modes": modes})
    passed = all(original.check_parity(p) for case in tested for p in case["modes"].values())
    save(OUT / "low_rank_continuation_result.json", {"protocol_sha256": sha256(PROTOCOL), "passed": passed, "cases": tested})
    print("Real C4 low-rank continuation exact replays", passed, tested, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    plan = freeze()
    if args.action == "run":
        run(plan)
