"""Test one fixed output-row alignment on real OLMo 2 prefill activations."""

import argparse
import gc
import json
import os
import statistics
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from bench_olmo2_prefill_restore import PRIOR
from bench_olmo2_qk_pair_graph import CHECKPOINT, LENGTH, PARAMETERS, WORKSPACE
from bench_olmo2_qk_pair_teacher import digest, freeze as teacher_freeze
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_plane_validation import load_checkpoint

from drydistill.eval_data import sha256
from drydistill.eval_run import save

SOURCE = Path("reports/query_compact/olmo2_prefill_restore")
ALIGN = 128
LAYERS = (1, 16, 32)
ROUNDS, INNER = 9, 3
ARMS = ("original", "aligned")
GATE = -5


def freeze(args):
    old = argparse.Namespace(device=args.device, primary=PRIOR / "h100.json")
    original, tokens = teacher_freeze(old)
    plan_path, predecessor = SOURCE / "plan.json", SOURCE / "h100.json"
    earlier = json.loads(predecessor.read_text())
    if len(earlier["cases"]) != 4 or "gpu_end" not in earlier or earlier["freeze_sha256"] != sha256(plan_path):
        raise ValueError("The full predecessor must complete before freezing the independent alignment diagnostic")
    plan = {
        "device": args.device, "checkpoint": str(CHECKPOINT), "parameters": PARAMETERS,
        "weight_sha256": original["weights"]["model.safetensors"]["sha256"],
        "original_request_plan_sha256": sha256(PRIOR / "plan.json"), "prefill_plan_sha256": sha256(plan_path),
        "prefill_results_sha256": sha256(predecessor), "prompts": original["prompts"], "batches": [1, 2],
        "layer_numbers": list(LAYERS), "alignment_rows": ALIGN, "rounds": ROUNDS, "gemm_pairs_per_round": INNER,
        "dtype": "bfloat16", "exactness": "trim the padded output to the original rank and retained rows, then require exact Q/K results",
        "gate": "all 24 original Q/K outputs must be exactly equal; every real shape below minus 5% on the upper CI over same-round three-layer pair GEMM sums",
        "gate_upper_percent": GATE, "cublas_workspace_config": WORKSPACE,
        "code_sha256": {name: sha256(name) for name in (f"scripts/{Path(__file__).name}", "scripts/olmo2_plane_validation.py",
                                                         "src/drydistill/query_compact.py")},
    }
    return plan, tokens


def hidden_states(model, prompt):
    states = {}

    def attach(layer, captured):
        def store(_m, args):
            states[captured] = args[0].detach()
        return layer.self_attn.q_proj.register_forward_pre_hook(store)

    with ExitStack() as stack:
        for index in LAYERS:
            stack.callback(attach(model.model.layers[index - 1], index).remove)
        model(prompt, use_cache=True, logits_to_keep=1)
    if set(states) != set(LAYERS) or any(not value.is_contiguous() for value in states.values()):
        raise ValueError("Expected three real, contiguous native prefill activations")
    return states


def measure(operation, device):
    torch.cuda.synchronize(device)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(INNER):
        operation()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / INNER


def layer_pairs(net, hidden, number, device):
    attention = net.model.layers[number - 1].self_attn
    q, k = attention.q_proj, attention.k_proj
    weights = tuple(p.weight[:-1] if p.diagonal else p.weight for p in (q, k))
    padded = tuple(F.pad(w, (0, 0, 0, (-w.shape[0]) % ALIGN)) for w in weights)

    def project(weight_q, weight_k):
        return F.linear(hidden, weight_q), F.linear(hidden, weight_k)

    actual = project(*weights)
    changed = project(*padded)
    trimmed = tuple(b[..., :a.shape[-1]] for a, b in zip(actual, changed, strict=True))
    checks = [a.equal(b) for a, b in zip(actual, trimmed, strict=True)]
    maximum_difference = [0.0 if exact else float((a.float() - b.float()).abs().max())
                          for exact, a, b in zip(checks, actual, trimmed, strict=True)]
    del trimmed
    del actual, changed
    rows = []
    for rep in range(ROUNDS + 1):
        order = ARMS if (rep + number) % 2 else ARMS[::-1]
        timings = {arm: measure(lambda: project(*(padded if arm == "aligned" else weights)), device) for arm in order}
        if rep:
            rows.append({"order": order, "milliseconds": timings})
    return {"layer": number, "logical_widths": [w.shape[0] for w in weights], "aligned_widths": [p.shape[0] for p in padded],
            "q_bitwise_equal": checks[0], "k_bitwise_equal": checks[1],
            "q_max_absolute_difference": maximum_difference[0], "k_max_absolute_difference": maximum_difference[1],
            "pairs": rows}


def aggregate(layers):
    columns = {arm: np.array([sum(row["pairs"][index]["milliseconds"][arm] for row in layers)
                              for index in range(ROUNDS)]) for arm in ARMS}
    rng = np.random.default_rng(128_506)
    indices = rng.integers(0, ROUNDS, size=(10000, ROUNDS))
    marks = {arm: statistics.median(values) for arm, values in columns.items()}
    ratios = np.median(columns["aligned"][indices], axis=1) / np.median(columns["original"][indices], axis=1)
    return {"median_ms": marks, "percent": 100 * (marks["aligned"] / marks["original"] - 1),
            "paired_95ci": (100 * (np.quantile(ratios, [0.025, 0.975]) - 1)).tolist()}


@torch.inference_mode()
def run(args):
    plan, tokens = freeze(args)
    if args.plan.exists() and json.loads(args.plan.read_text()) != plan:
        raise ValueError("The single-alignment diagnostic changed")
    if not args.plan.exists():
        save(args.plan, plan)
    if args.freeze_only:
        return
    if args.output.exists() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use the frozen CUDA workspace and a fresh result path")
    if digest(CHECKPOINT / "model.safetensors") != plan["weight_sha256"]:
        raise ValueError("The locked OLMo 2 weights changed")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    initial = gpu_snapshot(device)
    net = load_checkpoint(CHECKPOINT, device)
    if sum(value.numel() for value in net.parameters()) != PARAMETERS:
        raise ValueError("The original OLMo 2 physical parameter budget changed")
    result = {"plan_sha256": sha256(args.plan), "gpu_start": initial, "cases": []}
    for batch in plan["batches"]:
        for cohort in plan["prompts"]:
            prompt = torch.tensor(tokens[cohort][:batch], device=device)[:, :LENGTH[cohort]].contiguous()
            states = hidden_states(net, prompt)
            layers = [layer_pairs(net, states[number], number, device) for number in LAYERS]
            total = aggregate(layers)
            case = {"cohort": cohort, "batch": batch, "layers": layers, "paired": total,
                    "bitwise": all(layer["q_bitwise_equal"] and layer["k_bitwise_equal"] for layer in layers)}
            result["cases"].append(case)
            save(args.output, result)
            print("Alignment", cohort, batch, case["bitwise"], total, flush=True)
            del states
            gc.collect()
            torch.cuda.empty_cache()
    result["eligible_for_exact_runtime"] = all(case["bitwise"] and case["paired"]["paired_95ci"][-1] <= GATE
                                            for case in result["cases"])
    result["gpu_end"] = gpu_snapshot(device)
    save(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
