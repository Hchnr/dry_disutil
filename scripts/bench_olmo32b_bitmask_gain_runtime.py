"""Time masked-index affine gains beside native packed and cached-dense views."""

from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

import bench_olmo32b_packed_gain_runtime as shared
import open_olmo32b_bitmask_packed_gain as bitmask
from scripts import olmo3_trajectory_consolidation as leases
from scripts.ifeval_run import sha, write_json


REPORT = shared.exact_bundle.REPORT / "runtime_bitmask_b1"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "result.json"
ARMS = ("packed", "cached", "bitmask")
GPU, SEED, DRAWS = 6, 202612200839, 20000


def activate(model, data, label):
    shared.activate(model, data, "packed" if label == "bitmask" else label)
    if label == "bitmask":
        bitmask.use_bitmask(model)


def metadata(model):
    modules = [shared.exact_bundle.attrs(layer, s)[1] for layer in model.model.layers for s in shared.exact_bundle.SIDES]
    return {"gain_bytes": sum(v.weight.numel() * v.weight.element_size() for v in modules),
            "additional_index_bytes": sum(v.words.numel() * v.words.element_size() for v in modules
                                          if isinstance(v, bitmask.BitmaskGainRMSNorm))}


def audit_stream(length, arm, reference, actual):
    try:
        return shared.native.check_exact(reference, actual)
    except ValueError as exc:
        scores_a, _ = reference[1]
        scores_b, _ = actual[1]
        differences = []
        for index, (left, right) in enumerate(zip(scores_a, scores_b, strict=True)):
            count = int((left.view(torch.int16) != right.view(torch.int16)).sum())
            if count:
                differences.append({"step": index, "different_logits": count,
                                    "max_abs_logit_change": float((left.float() - right.float()).abs().max())})
        write_json(REPORT / "parity_failure.json", {"pins": {str(LOCK): sha(LOCK)}, "length": length,
                   "arm": arm, "reason": str(exc), "stream_score_differences": differences,
                   "reference_ids": reference[0]["delivered"], "actual_ids": actual[0]["delivered"]})
        raise ValueError(f"Streaming parity failed at length {length} in {arm}") from exc


def freeze(device):
    if LOCK.exists():
        return leases.pinned(LOCK)
    bundle = shared.exact_bundle
    qualified = bundle.REPORT / "outcome.json"
    result = bundle.base.read(qualified)
    if not result["finished"] or not result["independent_pass"] or result["original_utility"] != "pass":
        raise ValueError("The exact-packed bundle must already pass the original quality gates")
    premise = bundle.base.read(shared.PROMPT)["prompt"]["ids"]
    if len(premise) != 3584:
        raise ValueError("The original timing request no longer has 3,584 input tokens")
    files = (Path(__file__), Path(bitmask.__file__), Path(shared.__file__), Path(shared.native.__file__),
             shared.PROMPT, qualified, shared.PACKED / shared.MANIFEST)
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = {"pins": {str(p): sha(p) for p in files}, "gpu": str(device),
            "name": torch.cuda.get_device_name(device), "deterministic": torch.are_deterministic_algorithms_enabled(),
            "lengths": [256, 3584], "arms": list(ARMS),
            "orders": [list(row) for row in permutations(ARMS)], "stream_steps": shared.native.STEPS,
            "ids": premise, "scope": "One immutable qualified packed body. Compare accepted native packed, "
                       "once-cached dense, and bitmask indexed gain. Native FP32 variances and rsqrt do "
                       "not change. Full prompt logits, each streamed vocabulary vector and final K/V "
                       "must match cached-dense byte for byte before any timings are accepted."}
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    result = leases.pinned(OUTCOME) if OUTCOME.exists() else {"pins": {str(LOCK): sha(LOCK)}, "shapes": {}}
    pending = [length for length in plan["lengths"] if str(length) not in result["shapes"]]
    if not pending:
        return result
    started = perf_counter()
    model = shared.exact_bundle.load_packed(shared.PACKED, [device, device])
    data = shared.gain_sources(model)
    print("Loaded one strict packed body", round(perf_counter() - started, 2), flush=True)
    with shared.exact_bundle.shared.olmo_layer_rope(model):
        for length in pending:
            request = torch.tensor([plan["ids"][:length]], device=device)
            activate(model, data, "cached")
            reference_logits = shared.full_prompt_logits(model, request)
            reference = shared.native.stream(model, request, [device], audit=True)
            delivered = reference[0]["delivered"]
            parity = {}
            for arm in ARMS:
                activate(model, data, arm)
                logits = shared.full_prompt_logits(model, request)
                if logits != reference_logits:
                    raise ValueError(f"The full prompt changed at length {length} in the {arm} arm")
                actual = shared.native.stream(model, request, [device], audit=True)
                parity[arm] = {"prefill_logits": logits, "stream_logits_and_kv": audit_stream(length, arm, reference, actual),
                               "metadata": metadata(model)}
                print("exact", length, arm, flush=True)
                del actual
            del reference
            for arm in ARMS:
                activate(model, data, arm)
                shared.timed(model, request, device)
            blocks = []
            for order in plan["orders"]:
                block = {}
                for arm in order:
                    activate(model, data, arm)
                    torch.cuda.synchronize(device)
                    row = shared.timed(model, request, device)
                    if row["delivered"] != delivered:
                        raise ValueError("A timed greedy stream changed from its bitwise parity run")
                    block[arm] = row
                blocks.append(block)
                print(length, len(blocks), {a: round(row["request_ms"], 2) for a, row in block.items()}, flush=True)
            rng = np.random.default_rng(SEED)
            metrics = {}
            for key in (*shared.METRICS, "resident_bytes", "request_peak_allocated_bytes"):
                entry = {a: float(median(row[a][key] for row in blocks)) for a in ARMS}
                for before in ("packed", "cached"):
                    entry[f"bitmask_relative_to_{before}_percent"] = shared.native.bootstrap_percent(
                        [100. * (row["bitmask"][key] / row[before][key] - 1) for row in blocks], rng, DRAWS)
                metrics[key] = entry
            result["shapes"][str(length)] = {"parity": parity, "rounds": blocks, "metrics": metrics}
            write_json(OUTCOME, result)
    return result


if __name__ == "__main__":
    with leases.gpu_lease(GPU) as gpu:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(gpu)
