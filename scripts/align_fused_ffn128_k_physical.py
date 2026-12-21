"""A zero-calibration same-budget K-aligned physical FFN128 on real OLMo 3 weights."""

import argparse
import gc
import os
from contextlib import nullcontext
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from bench_olmo_bpe_native import gpu_snapshot
from query_layered_frontier import write_student
from query_plane_frontier import output_factors
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.compact_olmo3_decode_norm import CompactOlmo3Decoder
from drydistill.compact_olmo3_prefill_norm import CompactOlmo3PrefillNormPairs
from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.generation_report import bootstrap
from drydistill.query_compact import PROJECTION_CONFIGS, read_weights
from scripts import bench_fused_qk_ffn_compact_norm as loader
from scripts import bench_fused_qk_ffn_native as runtime
from scripts import bench_fused_qk_ffn_short_rank as stats
from scripts import confirm_fused_qk_ffn_prefill_norm as combo
from scripts import confirm_fused_qk_ffn_prefill_rms as prior
from scripts import rebalance_fused_qk_ffn as budget
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

ROOT = prior.ROOT.parent / "math_delta_path_ffn128_k_physical16"
TARGET = budget.ART / "ffn128-k-physical16"
LOCK, DEPLOY = ROOT / "protocol.json", ROOT / "deployment.json"
QUALITY, SPEED = ROOT / "quality.json", ROOT / "speed.json"
OLD = runtime.PATHS["ffn128"]
ARCHIVE = budget.WORK / "original_ffn128.json"
ALIGNMENT, ROUNDS = 16, 12
SIDES = ("q", "k")
ROLES = ("ffn128", "k_aligned")


def nearest(width):
    return ((width + ALIGNMENT // 2) // ALIGNMENT) * ALIGNMENT


def weight_key(layer, side, kind):
    suffix = "proj" if kind == "weight" else "norm"
    return f"model.layers.{layer}.self_attn.{side}_{suffix}.weight"


def freeze():
    prior_plan, _, prompts, _ = prior.freeze()
    old_plan = budget.freeze()
    config = read_json(OLD / "config.json")
    widths = [[len(config[PROJECTION_CONFIGS[s]][i]["keep"]) + 8 for s in SIDES] for i in range(32)]
    target = [[q + k - nearest(k), nearest(k)] for q, k in widths]
    sources = [Path(__file__), prior.LOCK, prior.OUT, budget.LOCK, ARCHIVE, budget.REPORT/"ffn128.json",
               Path("scripts/query_plane_frontier.py"), Path("src/drydistill/compact_olmo3_prefill_norm.py")]
    lock = runtime.seal(LOCK, {
        "source_sha256": {str(p): sha(p) for p in sources}, "checkpoints": prior_plan["checkpoints"],
        "count": old_plan["parameters"], "dense_count": old_plan["original_parameters"], "alignment": ALIGNMENT,
        "old_main_widths": widths, "target_main_widths": target, "ffn_width": config["intermediate_size"],
        "rule": "Choose the nearest aligned K width per layer, ties upward. Transfer the same rows within "
                "each layer to/from Q. Toggle sides in K then Q. Use complete RoPE pairs of the same "
                "old support state first, and finish one existing partial pair if the displacement is odd. "
                "Minimize the estimated loss or maximize restored energy by row norm squared times RMS gain "
                "squared, opposing retained plane response and the original V/O per-head output factors. "
                "Resolve proxy ties by direct same-side mass and original coordinate.",
        "repair": "Keep the preceding eight BF16 rank directions. Update the existing nonnegative diagonal "
                  "variance by the exact dense changed-row diagonal energy, then sqrt/clamp/BF16. Preserve all "
                  "other tensors and original dense retained values. No activation, token or gradient in export.",
        "timing_cases": prior_plan["independent_cases"], "context_cache": prior_plan["context_cache"],
        "speed_timing": "Same exact normalized prefill plus short-rank decode, B1 and 896 KV. Both models "
                        "resident. Fixed 12 alternating paired rounds on two existing real inputs and true "
                        "64-token continuations. Before timing, compare the new model's optimized path bitwise "
                        "to its own native path. Different masks are compared for task behavior, not bitwise.",
        "diagnostic": "Use the same 64 math and 24 executable programming prompts as the archived original "
                      "FFN128. Native BF16/KV/layered-RoPE scoring and paired bootstrap; all inputs are eval only.",
    })
    return lock, prompts, old_plan


def transfer_side(mask, direct, factors, side, movement):
    if not movement:
        return
    restore = movement > 0
    bits = mask[side]
    opposite = (direct[1 - side] * mask[1 - side]).sum(dim=1)
    counts = bits.sum(dim=1)
    importance = direct[side] * (factors[:, None] * opposite)[:, None, :]
    pair_scores = importance.sum(dim=1)
    pair_mass = direct[side].sum(dim=1)
    pairs = (counts == (0 if restore else 2)).nonzero().tolist()
    direction = -1 if restore else 1
    pairs.sort(key=lambda p: (direction * float(pair_scores[p[0], p[1]]),
                             direction * float(pair_mass[p[0], p[1]]), *p))
    n, odd = divmod(abs(movement), 2)
    if len(pairs) < n:
        raise ValueError("Insufficient complete RoPE pairs for a frozen width")
    for h, f in pairs[:n]:
        bits[h, :, f] = restore
    if odd:
        spots = ((counts == 1)[:, None, :] & (bits != restore)).nonzero().tolist()
        if not spots:
            raise ValueError("No existing partial plane can finish the odd width shift")
        h, a, f = min(spots, key=lambda p: (direction * float(importance[p[0], p[1], p[2]]),
                                            direction * float(direct[side, p[0], p[1], p[2]]), *p))
        bits[h, a, f] = restore


def verified_sources(lock):
    for role in ("ffn128", "dense"):
        meta = lock["checkpoints"][role]
        verify(runtime.RECEIPTS[role], meta["receipt_sha256"])
        verify(runtime.PATHS[role] / "config.json", meta["config_sha256"])
        for name, digest in meta["shards"].items():
            verify(runtime.PATHS[role] / name, digest)


def update_repair(dense, current, old_keep, new_keep):
    restored = new_keep & ~old_keep
    deleted = old_keep & ~new_keep
    addition = dense[deleted].double().square().sum(dim=0)
    subtraction = dense[restored].double().square().sum(dim=0)
    changed = current[-1].double().square() + addition - subtraction
    diagonal = changed.clamp_min(0).sqrt().to(current.dtype)
    result = torch.cat((dense[new_keep], current[-9:-1], diagonal[None, :]), dim=0)
    if not result[-9:-1].view(torch.int16).equal(current[-9:-1].view(torch.int16)):
        raise ValueError("The fixed rank directions changed")
    return result, {"clipped_columns": int((changed < 0).sum()),
                    "clipped_energy": float((-changed.clamp_max(0)).sum()),
                    "new_diagonal_energy": float(diagonal.double().square().sum())}


@torch.inference_mode()
def export(device):
    lock, _, _ = freeze()
    if DEPLOY.exists():
        validate_target(lock)
        return
    verified_sources(lock)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    dense = read_weights(runtime.PATHS["dense"])
    original = read_weights(OLD)
    state = original.copy()
    config = read_json(OLD / "config.json")
    if (config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"]) != (4096, 32, 32):
        raise ValueError("Expected the frozen fused MHA geometry")
    factors = output_factors(dense, 32, 32, 128, device)
    audit = []
    touched = set()
    for i, (previous, goal) in enumerate(zip(lock["old_main_widths"], lock["target_main_widths"], strict=True)):
        old = torch.zeros((2, 4096), dtype=torch.bool)
        direct_rows = []
        for j,side in enumerate(SIDES):
            entry = config[PROJECTION_CONFIGS[side]][i]
            if entry["rank"] != 9 or not entry["diagonal"]:
                raise ValueError("Expected fixed rank-8 and one diagonal row")
            old[j,entry["keep"]] = True
            key = weight_key(i, side, "weight")
            gain = weight_key(i, side, "gain")
            raw = dense[key].to(device, torch.float32).square().sum(-1).cpu().double()
            direct_rows.append(raw * dense[gain].double().square() / raw.sum())
        old = old.reshape(2, 32, 2, 64)
        new = old.clone()
        direct = torch.stack(direct_rows).reshape_as(new)
        for j in (1, 0):
            transfer_side(new, direct, factors[i], j, goal[j] - previous[j])
        widths = [int(mask.sum()) + 8 for mask in new]
        partial_old = ((old.sum(2) == 1).sum((1,2))).tolist()
        partial_new = ((new.sum(2) == 1).sum((1,2))).tolist()
        if widths != goal or widths[1] % ALIGNMENT or sum(widths) != sum(previous):
            raise ValueError("Physical K alignment violated the original per-layer budget")
        if any(new_count > old_count for new_count, old_count in zip(partial_new, partial_old, strict=True)):
            raise ValueError("The row exchange created a new partial plane")
        result = {"layer": i+1, "old_width": previous, "new_width": widths,
                  "partial_before": partial_old, "partial_after": partial_new, "sides": {}}
        old_proxy = ((direct * old).sum(dim=2).prod(dim=0) * factors[i][:, None]).sum()
        new_proxy = ((direct * new).sum(dim=2).prod(dim=0) * factors[i][:, None]).sum()
        result["plane_energy_proxy_before"] = float(old_proxy)
        result["plane_energy_proxy_after"] = float(new_proxy)
        for j,side in enumerate(SIDES):
            before, after = old[j].reshape(-1), new[j].reshape(-1)
            if before.equal(after):
                continue
            key, gain = weight_key(i,side,"weight"), weight_key(i,side,"gain")
            changed, diagnostics = update_repair(dense[key], state[key], before, after)
            state[key] = changed
            state[gain] = dense[gain].masked_fill(~after, 0)
            config[PROJECTION_CONFIGS[side]][i]["keep"] = after.nonzero(as_tuple=True)[0].tolist()
            touched.update((key,gain))
            result["sides"][side] = {"restored": (after & ~before).nonzero(as_tuple=True)[0].tolist(),
                                     "deleted": (before & ~after).nonzero(as_tuple=True)[0].tolist(), **diagnostics}
        audit.append(result)
    count = sum(value.numel() for value in state.values())
    if count != lock["count"] or any(state[k] is not original[k] for k in state if k not in touched):
        raise ValueError("The physical model lost the exact budget or altered other tensors")
    weight_sha = write_student(state, config, OLD, TARGET)
    copyfile(OLD / "chat_template.jinja", TARGET / "chat_template.jinja")
    with safe_open(TARGET / "model.safetensors", framework="pt", device="cpu") as saved:
        if any(not x.view(torch.int16).equal(saved.get_tensor(k).view(torch.int16)) for k,x in state.items()):
            raise ValueError("Physical BF16 export did not round trip")
    receipt = {"protocol_sha256": sha(LOCK), "path": str(TARGET), "parameters": count, "weight_sha256": weight_sha,
               "config_sha256": sha(TARGET / "config.json"), "tokenizer_sha256": sha(TARGET / "tokenizer.json"),
               "validated_tensors": len(state), "untouched_tensors": len(state) - len(touched),
               "calibration_tokens": 0, "forward_calls": 0, "backward_calls": 0, "layers": audit}
    write_json(DEPLOY, receipt)
    write_json(TARGET / "mapping.json", receipt)
    print("physical export", count, sha(DEPLOY), flush=True)


def validate_target(lock):
    receipt = read_json(DEPLOY)
    verify(LOCK, receipt["protocol_sha256"])
    verify(TARGET / "model.safetensors", receipt["weight_sha256"])
    verify(TARGET / "config.json", receipt["config_sha256"])
    verify(TARGET / "tokenizer.json", receipt["tokenizer_sha256"])
    if receipt["parameters"] != lock["count"]:
        raise ValueError("The deployed count changed")
    return receipt


@torch.inference_mode()
def quality(device):
    lock, _, frozen = freeze()
    if QUALITY.exists():
        raise FileExistsError(QUALITY)
    receipt = validate_target(lock)
    reference = read_json(ARCHIVE)
    verify(budget.LOCK, reference["protocol_sha256"])
    verify(budget.REPORT / "ffn128.json", reference["checkpoint_sha256"])
    torch.cuda.set_device(device)
    settings = frozen["generation"]
    torch.manual_seed(settings["seed"])
    model = runtime.load_checkpoint(TARGET, device)
    if sum(p.numel() for p in model.parameters()) != lock["count"]:
        raise ValueError("Strict loading changed the equal physical parameter count")
    tokenizer = Tokenizer.from_file(settings["tokenizer"])
    new, preflight = budget.energy.engine.generate(model, frozen["cohorts"]["original"], tokenizer, settings)
    rows = [{r["id"]: r for r in selected} for selected in (reference["rows"], new)]
    math = sorted(x["row"]["id"] for x in frozen["cohorts"]["original"] if x["row"]["task"] == "gsm_diag")
    code = sorted(x["row"]["id"] for x in frozen["cohorts"]["original"] if x["row"]["task"] == "mbpp_diag")
    if any(set(x) != set(math + code) for x in rows):
        raise ValueError("The same-weight-budget models must have matching evaluation IDs")
    values = {
        "raw": np.asarray([[r[i]["correct"] for i in math] for r in rows], dtype=float),
        "complete": np.asarray([[r[i]["correct"] and r[i]["finish"] != "length" for i in math]
                                for r in rows], dtype=float),
        "code": np.asarray([[r[i]["correct"] for i in code] for r in rows], dtype=float),
    }
    intervals = {}
    for key in ("raw", "complete"):
        means, samples = bootstrap({"math": values[key], "code": values["code"]}, 10_000, 20261219)
        intervals[key] = {k: paired(v[1] - v[0], samples[k][1] - samples[k][0]) for k,v in means.items()}
    result = {"protocol_sha256": sha(LOCK), "deployment_sha256": sha(DEPLOY), "physical_parameters": receipt["parameters"],
              "reference_sha256": sha(ARCHIVE), "task_counts": [len(math), len(code)], "preflight": preflight,
              "counts": {n: dict(zip(ROLES, map(int,v.sum(axis=1)), strict=True)) for n,v in values.items()},
              "paired": intervals, "rows": new, "gpu_final": gpu_snapshot(device)}
    write_json(QUALITY, result)
    print("paired quality", result["counts"], sha(QUALITY), flush=True)


@torch.inference_mode()
def speed(device):
    lock, cases, _ = freeze()
    if SPEED.exists():
        raise FileExistsError(SPEED)
    validate_target(lock)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 29 * 1024**3:
        raise RuntimeError("Need 29 GiB free for simultaneous equal-budget weight residency")
    output = {"protocol_sha256": sha(LOCK), "deployment_sha256": sha(DEPLOY), "gpu_start": gpu_snapshot(device),
              "cases": {}, "roles": list(ROLES), "orders": []}
    model = runtime.load_checkpoint(TARGET, "cpu").to(device)
    if sum(p.numel() for p in model.parameters()) != lock["count"]:
        raise ValueError("The new model must load strictly at its exact budget")
    context = lock["context_cache"]
    new_scope = CompactOlmo3PrefillNormPairs(model)
    aligned = CompactOlmo3Decoder(model, context, runtime=CompactOlmo3ShortRankPairs(model))
    new_native = CompactOlmo3Decoder(model, context)
    for name, (prefix, suffix) in cases.items():
        native = combo.write_checks(new_native, prefix, suffix, nullcontext)
        optimized = combo.write_checks(aligned, prefix, suffix, new_scope.active)
        precision = combo.compare(native, optimized)
        output["cases"][name] = {"same_new_model_exactness": precision, "raw_rounds": []}
        print("aligned runtime parity",name,sum(precision["position_bitwise"]),precision["exact"],flush=True)
        write_json(SPEED, output)
    output["exact_gate"] = all(x["same_new_model_exactness"]["exact"] for x in output["cases"].values())
    del new_native, native, optimized
    gc.collect()
    torch.cuda.empty_cache()
    if not output["exact_gate"]:
        output["gpu_final"] = gpu_snapshot(device)
        write_json(SPEED, output)
        return
    base_model = loader.verified_model(lock, "ffn128", device)
    original = CompactOlmo3Decoder(base_model, context, runtime=CompactOlmo3ShortRankPairs(base_model))
    old_scope = CompactOlmo3PrefillNormPairs(base_model)
    engines = {"ffn128": (original, old_scope.active), "k_aligned": (aligned, new_scope.active)}
    for rep in range(-1, ROUNDS):
        order = ROLES if rep % 2 == 0 else ROLES[::-1]
        cohorts = tuple(cases) if rep % 2 == 0 else tuple(reversed(cases))
        if rep >= 0:
            output["orders"].append(list(order))
        for name in cohorts:
            prefix, suffix = cases[name]
            values = {}
            for role in order:
                decoder, scope = engines[role]
                with scope():
                    values[role] = runtime.measure(decoder, prefix, suffix)
            if rep >= 0:
                output["cases"][name]["raw_rounds"].append(values)
        if rep >= 0:
            print("paired runtime round", rep+1, flush=True)
            write_json(SPEED, output)
    for case in output["cases"].values():
        case["timing"] = stats.estimate(case["raw_rounds"], stats.TIMING_FIELDS, ROLES)
    output["gpu_final"] = gpu_snapshot(device)
    write_json(SPEED, output)
    print("paired speed complete", sha(SPEED), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "export", "speed", "quality"))
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        freeze()
        print(sha(LOCK))
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        {"export": export, "speed": speed, "quality": quality}[args.stage](torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic workspace")
