"""Compare three unchanged native Qwen checkpoints on archived real requests."""

import argparse
import os
from itertools import permutations
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, REPORT as HISTORY, freeze, measure, parity, row_storage, wall_token_trace
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from score_qwen15b_asymmetric_vocabulary import ARM as ASYMMETRIC, REPORT as STUDY, physical
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_rank512_subspace import REPORT as BASE, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_subspace import restore_subspace_vocabulary

REPORT = STUDY / "native_runtime"
ROLES = ("teacher", "rank512_native", "rank448_asymmetric")
ORDERS = tuple(permutations(ROLES))
CASES = (("en", 64), ("ru", 320))
METRICS = ("ttft_ms", "decode_ms_per_token", "wall_ms", "ttft_cuda_ms", "decode_cuda_ms_per_token", "cuda_ms",
           "request_peak_extra_bytes")


def register(args):
    old, ids = freeze(args)
    history = HISTORY / "protocol.json"
    if old != read(history) or GENERATED != 32:
        raise ValueError("The fixed original timing prefixes changed")
    artifact = read(STUDY / "construction.json")
    asym_plan = read(STUDY / "plan.json")
    ranking = read(BASE / "construction.json")
    native = read(BASE / "plan.json")
    files = [Path(__file__), history, STUDY / "construction.json", STUDY / "plan.json",
             BASE / "construction.json", BASE / "plan.json", BASE / "native_runtime/protocol.json",
             Path("scripts/bench_qwen15b_compiled_subspace.py"), Path("scripts/score_qwen15b_asymmetric_vocabulary.py"),
             Path("src/drydistill/qwen_vocab_asymmetric.py"), Path("src/drydistill/qwen_vocab_subspace.py"),
             Path("scripts/compression_nll.py")]
    rows = [{"lang": lang, "context": context, "ids": ids[lang][:context + GENERATED-1],
             "source_id": old["cases"][lang]["id"]} for lang, context in CASES]
    return {"cases": rows, "source_hashes": {str(f): sha256(f) for f in files}, "device": args.device,
            "checkpoints": {"teacher": {"path": old["teacher"], "parameters": old["parameters"]["teacher"],
                                        "sha256": old["frozen_teacher_files"]},
                "rank512_native": {"path": str(Path(native["work"]) / "rank512"), "parameters": ranking["parameters"],
                                   "sha256": ranking["files"]["rank512"]},
                "rank448_asymmetric": {"path": str(Path(asym_plan["work"]) / ASYMMETRIC),
                                       "parameters": artifact["parameters"], "sha256": artifact["files"][ASYMMETRIC]}},
            "method": "Native BF16 SDPA, batch1 DynamicCache, six balanced timed triplets and two warmups. "
                "First identify each arm's free greedy trajectory, then replay its own 31 inputs through measure "
                "and require the full 32 output IDs to match its native free greedy trace. Timing includes first ID "
                "host transfer and the 31 remaining argmax predictions delivered together.",
            "repeat_precision": "Rank448 duplicate replay checks full BF16 logits, greedy IDs and layer K/V bytes on the "
                "same forced continuation and on each actual free greedy trajectory.",
            "orders": [list(x) for x in ORDERS], "greedy_steps": GENERATED,
            "workspace": old["configuration"]["cublas_workspace"], "bootstrap": old["bootstrap"]}


@torch.inference_mode()
def run(args, plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != plan["workspace"]:
        raise ValueError("Changed fixed deterministic cuBLAS workspace")
    torch.cuda.set_device(args.device)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    models, storage = {}, {}
    for role, spec in plan["checkpoints"].items():
        path = Path(spec["path"])
        check_files(path, spec["sha256"])
        if role == "rank448_asymmetric":
            model = physical(SimpleNamespace(device=device, work=path.parent), ASYMMETRIC)
        else:
            model = load_checkpoint(path, device)
            if role == "rank512_native":
                model = restore_subspace_vocabulary(model, path)
        count = sum(x.numel() for x in model.parameters())
        if model.dtype != torch.bfloat16 or model.config.vocab_size != 151936 or count != spec["parameters"]:
            raise ValueError("Preserve the physical BF16 weights and full logical vocabulary")
        models[role] = model
        weights, total = row_storage(model)
        storage[role] = {"parameters": count, "device_weight_bytes": weights, "device_tensor_bytes_including_buffers": total}
        print("Native runtime loaded", role, count, weights, flush=True)
    result = {"protocol_sha256": sha256(args.report / "protocol.json"), "storage": storage,
              "device_start": gpu_snapshot(device), "cases": []}
    for case in plan["cases"]:
        prefix = torch.tensor(case["ids"][:case["context"]], device=device)[None]
        archived = torch.tensor(case["ids"][case["context"]:], device=device).reshape(-1, 1, 1)
        if len(archived) != GENERATED-1:
            raise ValueError("Original continuation length changed")
        tokens, greedy, logits_shapes = {}, {}, {}
        proof = {}
        for role, model in models.items():
            actual = wall_token_trace(model, prefix, None)
            logits, ids, _ = actual
            if logits.shape != (GENERATED, 1, 1, 151936) or logits.dtype != torch.bfloat16 or not logits.isfinite().all():
                raise ValueError("Every step must emit full native BF16 vocabulary logits")
            logits_shapes[role] = list(logits.shape)
            greedy[role] = ids.flatten().tolist()
            tokens[role] = ids[:-1].reshape(-1, 1, 1).contiguous()
            if role == "rank448_asymmetric":
                proof["free"] = parity(actual, wall_token_trace(model, prefix, None))
                other = wall_token_trace(model, prefix, archived)
                proof["forced"] = parity(other, wall_token_trace(model, prefix, archived))
                del other
            del actual, logits, ids
        if any(r["bitwise_positions"] != GENERATED or not r["same_ids"]
               or r["same_final_cache_layers"] != r["total_cache_layers"] for r in proof.values()):
            raise ValueError("Same-weights native asymmetric replay changed")
        sample = {"lang": case["lang"], "context": case["context"], "source_id": case["source_id"],
                  "full_logits_shapes": logits_shapes, "free_greedy_ids": greedy, "deterministic_replay": proof,
                  "device_before": gpu_snapshot(device)}
        result["cases"].append(sample)
        rows = []
        for i, order in enumerate((ORDERS[0], ORDERS[-1], *ORDERS)):
            row = {"order": list(order)}
            for role in order:
                row[role] = measure(models[role], prefix, tokens[role], None, device)
                if row[role]["ids"] != greedy[role]:
                    raise ValueError("Timing replay differs from that arm's native greedy trajectory")
            if i >= 2:
                rows.append(row)
        medians = {role: {m: median(r[role][m] for r in rows) for m in METRICS} for role in ROLES}
        contrasts = {}
        for reference in ROLES[:-1]:
            tests = {}
            for metric in METRICS:
                pair = [100*(row[ROLES[-1]][metric]/row[reference][metric]-1) for row in rows]
                tests[metric] = {"paired_median_percent": median(pair), "paired_ci95_percent": interval(pair, plan["bootstrap"])}
            contrasts[reference] = tests
        sample.update({"median": medians, "rank448_vs": contrasts, "rows": rows, "device_after": gpu_snapshot(device)})
        save(args.report / "result.json", result)
        print("Native asymmetric timing", sample["lang"], sample["context"],
              {ref: {m: metrics[m] for m in ("ttft_ms", "wall_ms")} for ref, metrics in contrasts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    plan = register(args)
    lock = args.report / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The registered native timings, sources or model fingerprints changed")
    if not lock.exists():
        save(lock, plan)
    if args.action == "run":
        if (args.report / "result.json").exists():
            raise FileExistsError("Do not overwrite native timing evidence")
        run(args, plan)
