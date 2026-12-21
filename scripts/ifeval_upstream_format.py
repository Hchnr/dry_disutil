"""Transfer structured IF contrasts through two fixed late-FFN weights."""

import argparse
import gc
import time
from contextlib import chdir
from pathlib import Path

from drydistill.generation import run as generate_code
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts.ifeval_anchor_layer_rope import ROOT as OLD_ROOT
from scripts.ifeval_anchor_layer_rope import aliases, pinned_runner, ref_model
from scripts.ifeval_format_calibration import LOCK as CALIBRATION
from scripts.ifeval_format_calibration import anchored_ridge
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_output_layer_rope import match_bf16_energy, verify_previous
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

PLAN = Path("configs/ifeval_upstream_format.json")
LOCK = REPORTS / "ifeval_upstream_format_lock.json"
DECISION = REPORTS / "ifeval_upstream_format_decision.json"
ROOT = Path("results/ifeval_fusion/upstream_format")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_upstream_format")


def prepare():
    (ROOT / "artifacts/f").mkdir(parents=True, exist_ok=True)
    for kind in ("configs", "data"):
        link, target = ROOT / kind, Path(kind).resolve()
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
        if link.resolve() != target:
            raise ValueError(f"unexpected experiment path: {link}")


def freeze(plan):
    verify_previous(plan)
    verify(CALIBRATION, plan["calibration_lock_sha256"])
    if LOCK.exists():
        verify_lock(plan)
        prepare()
        return
    calibration = read_json(CALIBRATION)
    count = 2 * sum(len(v["input_ids"]) for row in calibration["scenarios"] for v in row["states"])
    if count != calibration["token_count_total"] or count > plan["calibration_tokens_max"]:
        raise ValueError("the reused synthetic calibration exceeds the frozen budget")
    prepare()
    archived = {}
    for name in aliases(plan):
        for path in (
            OLD_ROOT / "results/generation" / name / "diag.jsonl",
            OLD_ROOT / "ifeval" / name / "rows.jsonl",
        ):
            archived[str(path)] = sha(path)
    write_json(
        LOCK, {"plan_sha256": sha(PLAN), "reference_digests": archived, "teacher_forward_tokens": count}
    )


def verify_lock(plan):
    verify_previous(plan)
    verify(CALIBRATION, plan["calibration_lock_sha256"])
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    for path, digest in lock["reference_digests"].items():
        verify(path, digest)
    return lock


def capture(plan, device, teacher):
    import torch
    from transformers import AutoModelForCausalLM

    verify_lock(plan)
    if teacher not in (plan["anchor"], plan["donor"]):
        raise ValueError(f"unregistered calibration teacher: {teacher}")
    out = ROOT / f"calibration_{teacher}.pt"
    commit = out.with_suffix(".json")
    reservation = out.with_suffix(".reserved.json")
    if commit.exists():
        verify(out, read_json(commit)["sha256"])
        print(teacher, "already captured", flush=True)
        return
    if reservation.exists():
        raise RuntimeError(f"prior calibration reservation must be accounted for: {reservation}")
    scenarios = read_json(CALIBRATION)["scenarios"]
    tokens = sum(len(v["input_ids"]) for row in scenarios for v in row["states"])
    model = AutoModelForCausalLM.from_pretrained(
        ref_model(teacher),
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    layers = plan["layers_zero_based"]
    stored, handles = {}, []
    position = 0

    def down_input(_module, args, output, layer):
        stored[layer] = {
            "input": args[0][0, position:].cpu(),
            "pre_norm": output[0, position:].cpu(),
        }

    def normalized(_module, _args, output, layer):
        stored[layer]["post_norm"] = output[0, position:].cpu()

    for layer in layers:
        block = model.model.layers[layer]
        handles.extend(
            [
                block.mlp.down_proj.register_forward_hook(
                    lambda module, args, output, ix=layer: down_input(module, args, output, ix)
                ),
                block.post_feedforward_layernorm.register_forward_hook(
                    lambda module, args, output, ix=layer: normalized(module, args, output, ix)
                ),
            ]
        )
    with reservation.open("x", encoding="utf-8") as stream:
        import json

        json.dump({"reserved_input_tokens": tokens, "teacher": teacher}, stream)
    outputs = []
    seen = 0
    try:
        with torch.inference_mode(), olmo_layer_rope(model):
            for scenario in scenarios:
                pair = []
                for state in scenario["states"]:
                    position = state["start_at"]
                    ids = torch.tensor([state["input_ids"]], device=device)
                    model.model(ids, use_cache=False)
                    pair.append(stored.copy())
                    stored.clear()
                    seen += ids.numel()
                outputs.append(pair)
    finally:
        for handle in handles:
            handle.remove()
    if seen != tokens:
        raise RuntimeError("measured forward count differs from the reserved budget")
    temporary = out.with_suffix(".pending")
    torch.save(outputs, temporary)
    temporary.replace(out)
    write_json(
        commit,
        {"teacher": teacher, "input_tokens": seen, "forward_calls": 2 * len(scenarios), "sha256": sha(out)},
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(teacher, "captured", seen, "input tokens", flush=True)


def tangent_target(before, target, scale, epsilon):
    """Map a residual-space target to a pre-RMSNorm tangent direction."""
    import torch

    if torch.any(scale == 0):
        raise ValueError("the FFN output norm has a zero channel scale")
    unscaled = target / scale
    radius = (before.square().mean(dim=1, keepdim=True) + epsilon).sqrt()
    radial = (unscaled * before).sum(dim=1, keepdim=True) / before.square().sum(
        dim=1, keepdim=True
    ).clamp_min(epsilon)
    return radius * (unscaled - radial * before)


def assemble_states(layer, scenarios, code, instruction):
    import torch

    result = {}
    for j, example in enumerate(scenarios):
        c0, c1 = (v[layer] for v in code[j])
        i0, i1 = (v[layer] for v in instruction[j])
        target = (i0["post_norm"].float() - i1["post_norm"].float()) - (
            c0["post_norm"].float() - c1["post_norm"].float()
        )
        record = result.setdefault(example["group"], {})
        for name, value in (
            ("active", c0["input"]),
            ("neutral", c1["input"]),
            ("active_pre", c0["pre_norm"]),
            ("neutral_pre", c1["pre_norm"]),
            ("active_post", c0["post_norm"]),
            ("neutral_post", c1["post_norm"]),
            ("target", target),
        ):
            record.setdefault(name, []).append(value)
    return {group: {k: torch.cat(xs).float() for k, xs in states.items()} for group, states in result.items()}


def local_replay(state, update, scale, epsilon):
    def edited(prefix, input_key):
        previous = state[prefix + "_pre"]
        current = (previous + state[input_key] @ update.T).bfloat16().float()
        return (
            (current * (current.square().mean(dim=1, keepdim=True) + epsilon).rsqrt() * scale)
            .bfloat16()
            .float()
        )

    active = edited("active", "active") - state["active_post"]
    neutral = edited("neutral", "neutral") - state["neutral_post"]
    target = state["target"]
    return {
        "states": len(target),
        "target_rms": float(target.square().mean().sqrt()),
        "residual_rms": float((target - (active - neutral)).square().mean().sqrt()),
        "neutral_change_rms": float(neutral.square().mean().sqrt()),
    }


def load_capture(plan):
    import torch

    lock = verify_lock(plan)
    capture, count = [], 0
    for teacher in (plan["anchor"], plan["donor"]):
        path = ROOT / f"calibration_{teacher}.pt"
        receipt = read_json(path.with_suffix(".json"))
        verify(path, receipt["sha256"])
        count += receipt["input_tokens"]
        capture.append(torch.load(path, map_location="cpu", weights_only=True))
    if count != lock["teacher_forward_tokens"]:
        raise ValueError("captured input token totals do not match the precommitted budget")
    return count, capture


def edits(plan, states, rows, norm_scale, epsilon, device, seed):
    import torch

    train = states["fit"]
    code, instruction = (t.float().to(device) for t in rows)
    delta = instruction - code
    cutoff = min(*delta.shape, plan["if_output_rank"] + plan["svd_oversample"])
    basis = torch.svd_lowrank(delta, q=cutoff, niter=plan["svd_power_iterations"])[0][
        :, : plan["if_output_rank"]
    ]
    target = (
        tangent_target(train["active_pre"], train["target"], norm_scale, epsilon).double()
        @ basis.cpu().double()
    )
    fit_name, direct_name, shuffle_name = plan["candidates"]
    updates = {direct_name: delta}
    for name, signal in ((fit_name, target), (shuffle_name, target.roll(len(target) // 2, dims=0))):
        weight, _, _ = anchored_ridge(
            train["active"].double(),
            train["neutral"].double(),
            signal,
            plan["relative_ridge"],
            plan["guard_singular_relative_threshold"],
        )
        updates[name] = basis @ weight.float().to(device)
    caps = {name: plan["copy_cap"] if name == direct_name else plan["fit_cap"] for name in updates}
    target_budget = min(
        float((((code + caps[name] * change).bfloat16().float() - code) ** 2).sum(dtype=torch.float64))
        for name, change in updates.items()
    )
    if target_budget <= 0:
        raise ValueError("one control has no positive BF16 budget in this layer")
    replacements, stats = {}, {}
    for i, (name, change) in enumerate(updates.items()):
        replacement, details = match_bf16_energy(
            code,
            change,
            torch.bfloat16,
            caps[name],
            target_budget,
            plan["binary_steps"],
            seed + i,
        )
        actual = replacement.float() - code
        energy = float(actual.square().sum(dtype=torch.float64))
        if abs(energy / target_budget - 1) > plan["bf16_relative_budget_error"]:
            raise ValueError(f"unmatched BF16 displacement for {name}: {energy} vs {target_budget}")
        replacements[name] = replacement.cpu()
        stats[name] = {
            "bf16_target": target_budget,
            "bf16_actual": energy,
            "changed_entries": int(actual.ne(0).sum()),
            "if_output_basis_energy_fraction": float((basis.T @ actual).square().sum(dtype=torch.float64))
            / energy,
            **{
                group: local_replay(examples, actual.cpu(), norm_scale, epsilon)
                for group, examples in states.items()
            },
            **details,
        }
    return replacements, stats


def write_models(plan, code, donor, replacements, results, count, device):
    from safetensors import safe_open

    from drydistill.fusion_export import _serialize, finalize

    sources = {"code": code.provenance(), "if": donor.provenance()}
    for name in plan["candidates"]:
        folder = ARTIFACTS / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "fusion.json").is_file():
            raise FileExistsError(folder)
        record = {
            "method": name,
            "sources": sources,
            "selection_rule_sha256": sha(PLAN),
            "changed_tensors": list(replacements),
            "sample_tokens": count,
            "sample_forward_passes": 24,
            "gradient_steps": 0,
            "device": device,
            "settings": results[name],
            "shards": {},
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        }
        for shard in sorted(set(code.mapping.values())):
            keys = [k for k in code.keys if code.mapping[k] == shard]
            with safe_open(code.path / shard, framework="pt", device="cpu") as store:
                if replacements.keys() & set(keys):
                    weights = {
                        k: replacements[k][name] if k in replacements else store.get_tensor(k) for k in keys
                    }
                    _serialize(folder, shard, weights, record)
                else:
                    link = folder / shard
                    if not link.is_symlink():
                        link.symlink_to((code.path / shard).resolve())
                    record["shards"][shard] = sources["code"]["weights"][shard]
                    for key in keys:
                        tensor = store.get_tensor(key)
                        record["index"]["weight_map"][key] = shard
                        record["index"]["metadata"]["total_parameters"] += tensor.numel()
                        record["index"]["metadata"]["total_size"] += tensor.numel() * tensor.element_size()
        finalize(name, code, folder, {"results": str(REPORTS)}, record)
        print("sealed", name, flush=True)


def export(plan, device):
    import torch

    from drydistill.fusion_export import Weights, check_sources

    count, (code_states, instruction_states) = load_capture(plan)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(plan["bootstrap_seed"])
    scenarios = read_json(CALIBRATION)["scenarios"]
    code, donor = (Weights(ref_model(plan[k])) for k in ("anchor", "donor"))
    check_sources(code, donor, None)
    results = {name: {} for name in plan["candidates"]}
    replacements = {}
    start = time.perf_counter()
    with torch.inference_mode():
        for layer in plan["layers_zero_based"]:
            key = f"model.layers.{layer}.mlp.down_proj.weight"
            norm = f"model.layers.{layer}.post_feedforward_layernorm.weight"
            states = assemble_states(layer, scenarios, code_states, instruction_states)
            weights, audit = edits(
                plan,
                states,
                (code.tensor(key, device), donor.tensor(key, device)),
                code.tensor(norm, "cpu").float(),
                code.cfg["rms_norm_eps"],
                device,
                plan["bootstrap_seed"] + layer,
            )
            replacements[key] = weights
            for name, value in audit.items():
                results[name][key] = value
            print(key, audit, flush=True)
    write_json(REPORTS / "ifeval_upstream_format_local_replay.json", results)
    write_models(plan, code, donor, replacements, results, count, device)
    print("fit and export seconds", time.perf_counter() - start, flush=True)


def collect(plan, name, device):
    verify_lock(plan)
    if name not in plan["candidates"]:
        raise ValueError(f"unregistered upstream candidate: {name}")
    artifact = ARTIFACTS / name
    verify(PLAN, read_json(artifact / "fusion.json")["selection_rule_sha256"])
    link = ROOT / "artifacts/f" / name
    if not link.is_symlink():
        link.symlink_to(artifact, target_is_directory=True)
    if link.resolve() != artifact.resolve():
        raise ValueError(f"unexpected checkpoint path {link}")
    runner = pinned_runner()
    cfg = read_json(DIRECT_CONFIG)
    rows, split = runner.dataset_split(cfg["dataset"])
    with decoder_layer_rope():
        with chdir(ROOT):
            generate_code(name, "diag", device, 24)
        runner.run(name, device, rows, split, cfg, DIRECT_CONFIG, ROOT / "ifeval", artifact=artifact)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "capture", "export", "run"))
    p.add_argument("model", nargs="?")
    p.add_argument("--device", default="cuda:5")
    args = p.parse_args()
    plan = read_json(PLAN)
    if args.action == "freeze":
        freeze(plan)
    elif args.action == "capture":
        capture(plan, args.device, args.model)
    elif args.action == "export":
        export(plan, args.device)
    else:
        collect(plan, args.model, args.device)


if __name__ == "__main__":
    main()
