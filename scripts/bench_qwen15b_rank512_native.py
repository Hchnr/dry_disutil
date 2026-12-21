"""Confirm the existing eager exact vocabulary implementation at rank 512."""

import argparse
import itertools
import os
import statistics
from pathlib import Path

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import REPORT as RUNTIME, GENERATED, freeze, measure, parity, row_storage, wall_token_trace
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from score_qwen15b_rank512_subspace import REPORT as RANK512, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_subspace import restore_subspace_vocabulary
from drydistill.qwen_vocab_subspace_runtime import LastOnlySubspaceOutput, SingleTokenSubspaceInput
from score_qwen15b_tied_tail import hash_weight

REPORT = RANK512 / "native_runtime"
ARMS = ("teacher", "rank1024_fused", "rank512_fused")
CASES = (("en", 64), ("ru", 320))
REPEATS, WARMUP = 8, 2


@torch.inference_mode()
def run(args, original, inputs, plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != original["configuration"]["cublas_workspace"]:
        raise ValueError("Retain the original deterministic BF16 benchmark")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    models, storage, originals, fusions = {}, {}, {}, {}
    for arm, spec in plan["inputs"].items():
        folder = Path(spec["path"])
        if any(hash_weight(folder / name) != value for name, value in spec["hashes"].items()):
            raise ValueError("One immutable checkpoint changed")
        net = load_checkpoint(folder, device)
        if arm != "teacher":
            net = restore_subspace_vocabulary(net, folder)
            originals[arm] = net.get_input_embeddings(), net.lm_head
            fusions[arm] = SingleTokenSubspaceInput(originals[arm][0]), LastOnlySubspaceOutput(originals[arm][1])
            net.set_input_embeddings(fusions[arm][0])
            net.set_output_embeddings(fusions[arm][1])
        if net.dtype != torch.bfloat16 or net.config.vocab_size != 151936 or sum(p.numel() for p in net.parameters()) != spec["parameters"]:
            raise ValueError("Changed native BF16 parameters or logical shape")
        models[arm] = net
        storage[arm] = dict(zip(("weight_bytes", "including_buffers_bytes"), row_storage(net), strict=True))
    output = {"protocol_sha256": sha256(args.report / "protocol.json"), "storage": storage,
              "device_start": gpu_snapshot(device), "cases": []}
    for lang, context in CASES:
        seq = inputs[lang]
        ids = torch.tensor([seq[:context]], device=device)
        forced = torch.tensor(seq[context:context + GENERATED - 1], device=device).reshape(-1, 1, 1)
        arm = ARMS[-1]
        target = models[arm]
        target.set_input_embeddings(originals[arm][0])
        target.set_output_embeddings(originals[arm][1])
        native, greedy = wall_token_trace(target, ids, forced), wall_token_trace(target, ids, None)
        target.set_input_embeddings(fusions[arm][0])
        target.set_output_embeddings(fusions[arm][1])
        proof = {"forced": parity(native, wall_token_trace(target, ids, forced)),
                 "free": parity(greedy, wall_token_trace(target, ids, None))}
        qualified = all(value["positions"] == value["bitwise_positions"] and value["same_ids"]
                        and value["same_final_cache_layers"] == value["total_cache_layers"] for value in proof.values())
        result = {"lang": lang, "context": context, "exact": qualified, "proof": proof}
        output["cases"].append(result)
        save(args.report / "results.json", output)
        if not qualified:
            raise ValueError("The unchanged eager vocabulary kernel altered the rank512 model's native results")
        del native, greedy
        rows = []
        orders = list(itertools.permutations(ARMS))
        for i in range(WARMUP + REPEATS):
            order = orders[(i + len(output["cases"])) % len(orders)]
            row = {k: measure(models[k], ids, forced, None, device) for k in order}
            if i >= WARMUP:
                rows.append({"order": order, **row})
        pairs = {}
        for ref in ARMS[:-1]:
            pairs[ref] = {}
            for metric in ("ttft_ms", "decode_ms_per_token", "wall_ms", "request_peak_extra_bytes"):
                changes = [100 * (r[arm][metric]/r[ref][metric]-1) for r in rows]
                pairs[ref][metric] = {"percent": statistics.median(changes), "paired_ci95": interval(changes, original["bootstrap"])}
        medians = {r: {metric: statistics.median(row[r][metric] for row in rows)
                      for metric in ("ttft_ms", "decode_ms_per_token", "wall_ms", "request_peak_extra_bytes")} for r in ARMS}
        result.update(medians=medians, samples=rows, rank512_vs=pairs)
        save(args.report / "results.json", output)
        print("Rank512 exact native request", lang, context, pairs, flush=True)
    output["device_end"] = gpu_snapshot(device)
    save(args.report / "results.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    args = parser.parse_args()
    old, inputs = freeze(args)
    if old != read(RUNTIME / "protocol.json"):
        raise ValueError("Must reuse the exact original timing input tokens")
    physical = read(RANK512 / "construction.json")
    prior = read(RANK512 / "plan.json")
    plan = {"old_timing_protocol_sha256": sha256(RUNTIME / "protocol.json"),
            "rank512_construction_sha256": sha256(RANK512 / "construction.json"),
            "cases": [{"language": c, "context": n} for c, n in CASES],
            "repeats": REPEATS, "warmup": WARMUP, "device": args.device, "code_sha256": sha256(__file__),
            "scheme": "same eager kernel as the rank1024 exact vocabulary; unchanged models; same no-padding native BF16 request",
            "inputs": {"teacher": {"path": old["teacher"], "hashes": old["frozen_teacher_files"],
                                   "parameters": old["parameters"]["teacher"]},
                       "rank1024_fused": {"path": old["final_subspace"], "hashes": old["frozen_subspace_files"],
                                          "parameters": old["parameters"]["subspace"]},
                       "rank512_fused": {"path": str(Path(prior["work"]) / "rank512"),
                                         "hashes": physical["files"]["rank512"], "parameters": physical["parameters"]}}}
    args.report.mkdir(parents=True, exist_ok=True)
    lock = args.report / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Changed the direct physical confirmation protocol")
    if not lock.exists():
        save(lock, plan)
    if args.action == "run":
        if (args.report / "results.json").exists():
            raise ValueError("Original results are immutable")
        run(args, old, inputs, plan)
