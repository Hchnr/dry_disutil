"""Project a fixed donor FFN output graft away from causal code input states."""

import argparse
from pathlib import Path

from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_layer_output_preserve as previous
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_layer_code_guard"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
ENERGY = REPORTS / f"{STEM}_energy.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_code_guard")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_code_guard")
CAPTURE = ROOT / "activation_capture.pt"
RECEIPT = REPORTS / f"{STEM}_capture.json"


def effective_plan(settings):
    verify(previous.PLAN, settings["output_plan_sha256"])
    prev_settings = read_json(previous.PLAN)
    plan, old = previous.verify_lock(prev_settings)
    ref = settings["output_reference"]
    if ref != prev_settings["candidate"]:
        raise ValueError("the projected perturbation must come from the sealed output-only graft")
    for path, field in (
        (previous.DECISION, "output_decision_sha256"),
        (previous.ENERGY, "output_energy_sha256"),
        (previous.ARTIFACTS / ref / "fusion.json", "output_manifest_sha256"),
        (previous.ROOT / "results/generation" / ref / "diag.jsonl", "output_coding_sha256"),
        (previous.ROOT / "ifeval" / ref / "rows.jsonl", "output_ifeval_sha256"),
    ):
        verify(path, settings[field])
    return {**plan, "candidates": [settings["candidate"]], "diagnostic_control": ref}, old[
        "attention_reference"
    ]


def verify_lock(settings):
    plan, anchor = effective_plan(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(previous.LOCK, lock["output_lock_sha256"])
    return plan, anchor, lock


def freeze(settings):
    from tokenizers import Tokenizer

    plan, anchor = effective_plan(settings)
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for ref in (anchor, plan["whole_layer_reference"], settings["output_reference"]):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / ref, previous.ROOT / path / ref)
        branch.bind_path(ARTIFACTS / ref, previous.ARTIFACTS / ref)
    if LOCK.exists():
        verify_lock(settings)
        return
    config = read_json(DIRECT_CONFIG)
    tokenizer_path = Path(config["tokenizer"]["path"]) / "tokenizer.json"
    verify(tokenizer_path, config["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    snippets = settings["snippets"]
    audit_rows = [{"format": row["code"], "plain": row["code"], "response": ""} for row in snippets]
    overlap = audit_overlap(audit_rows, config)
    tokenized = [
        {
            "id": row["id"],
            "partition": row["partition"],
            "ids": tokenizer.encode(row["code"], add_special_tokens=False).ids,
        }
        for row in snippets
    ]
    totals = {
        tag: sum(len(row["ids"]) for row in tokenized if row["partition"] == tag) for tag in ("fit", "probe")
    }
    tokens = sum(totals.values())
    if (
        not all(totals.values())
        or tokens != sum(len(row["ids"]) for row in tokenized)
        or tokens > settings["calibration_tokens_max"]
    ):
        raise ValueError("the calibration snippets violate the fixed token budget")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "output_lock_sha256": sha(previous.LOCK),
            "tokens_by_partition": totals,
            "input_tokens_total": tokens,
            "overlap": overlap,
            "tokenized_snippets": tokenized,
            "anchor": anchor,
        },
    )
    print("frozen causal code tokens", totals, flush=True)


def capture(settings, device):
    import torch
    from transformers import AutoModelForCausalLM

    from drydistill.olmo_rope import olmo_layer_rope

    plan, anchor, lock = verify_lock(settings)
    if RECEIPT.exists():
        verify(CAPTURE, read_json(RECEIPT)["capture_sha256"])
        return
    model = AutoModelForCausalLM.from_pretrained(
        branch.ARTIFACTS / anchor,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    states, handles = {}, []

    def down_hook(module, args, output, layer):
        states[layer] = {"input": args[0][0].cpu(), "before_norm": output[0].cpu()}

    def norm_hook(module, args, output, layer):
        states[layer]["after_norm"] = output[0].cpu()

    for layer in plan["layers_zero_based"]:
        block = model.model.layers[layer]
        handles.extend(
            (
                block.mlp.down_proj.register_forward_hook(
                    lambda module, args, output, layer=layer: down_hook(module, args, output, layer)
                ),
                block.post_feedforward_layernorm.register_forward_hook(
                    lambda module, args, output, layer=layer: norm_hook(module, args, output, layer)
                ),
            )
        )
    reservation = ROOT / "activation_capture.reserved.json"
    with reservation.open("x", encoding="utf-8"):
        pass
    write_json(reservation, {"lock_sha256": sha(LOCK), "reserved_input_tokens": lock["input_tokens_total"]})
    observations, count = {}, 0
    try:
        with torch.inference_mode(), olmo_layer_rope(model):
            for row in lock["tokenized_snippets"]:
                ids = torch.tensor([row["ids"]], device=device)
                model.model(ids, use_cache=False)
                if states.keys() != set(plan["layers_zero_based"]):
                    raise ValueError("not all registered FFN states were captured")
                observations[row["id"]] = states.copy()
                states.clear()
                count += ids.numel()
    finally:
        for handle in handles:
            handle.remove()
    if count != lock["input_tokens_total"]:
        raise ValueError("actual teacher forward input exceeds the locked calibration")
    temporary = CAPTURE.with_suffix(".pending")
    torch.save(observations, temporary)
    temporary.replace(CAPTURE)
    write_json(
        RECEIPT,
        {
            "lock_sha256": sha(LOCK),
            "capture_sha256": sha(CAPTURE),
            "actual_input_tokens": count,
            "forward_calls": len(observations),
        },
    )
    print("captured", count, "model-input tokens", flush=True)


def protected_projection(delta, activations, relative_cutoff):
    """Remove the input row-space in FP64 without weighting any activation by its label."""
    import torch

    z = activations.double()
    spectrum, vectors = torch.linalg.eigh(z @ z.T)
    keep = spectrum > spectrum.max() * relative_cutoff**2
    if not keep.any():
        raise ValueError("the code input span is empty")
    basis = z.T @ (vectors[:, keep] / spectrum[keep].sqrt())
    basis = torch.linalg.qr(basis, mode="reduced").Q
    update = delta.double()
    return (update - (update @ basis) @ basis.T).float(), basis.shape[1]


def replay(states, baseline, projected, actual, norm_scale, epsilon):
    z = states["input"].double()
    before = states["before_norm"].double()
    anchor = states["after_norm"].double()
    fast = (before + z @ actual.double().T).bfloat16().float()
    normalized = fast * (fast.square().mean(dim=1, keepdim=True) + epsilon).rsqrt() * norm_scale
    post_delta = normalized.bfloat16().double() - anchor
    prior = float((z @ baseline.double().T).square().mean().sqrt())
    ideal = float((z @ projected.double().T).square().mean().sqrt())
    observed = float((z @ actual.double().T).square().mean().sqrt())
    return {
        "tokens": z.shape[0],
        "prior_pre_norm_rms": prior,
        "projected_before_rounding_pre_norm_rms": ideal,
        "actual_bf16_pre_norm_rms": observed,
        "actual_bf16_post_norm_rms": float(post_delta.square().mean().sqrt()),
        "actual_bf16_pre_norm_relative_to_prior": observed / prior if prior else None,
    }


def export(settings, device):
    import torch

    from drydistill.fusion_export import Weights

    plan, anchor, lock = verify_lock(settings)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    if receipt["actual_input_tokens"] != lock["input_tokens_total"]:
        raise ValueError("the captured calibration budget changed after freezing")
    snapshots = torch.load(CAPTURE, map_location="cpu", weights_only=True)
    code, donor = sources(plan)
    attention = Weights(branch.ARTIFACTS / anchor)
    unprojected = Weights(previous.ARTIFACTS / settings["output_reference"])
    source_energy = read_json(previous.ENERGY)
    desired = source_energy["actual_ffn_bf16_squared_displacement"]
    max_step = settings["max_projected_scale"]
    values, retained, replays, ranks = {}, {}, {}, {}
    with torch.inference_mode():
        for layer in plan["layers_zero_based"]:
            key = f"model.layers.{layer}.mlp.down_proj.weight"
            reference = attention.tensor(key, device).float()
            old = unprojected.tensor(key, device).float() - reference
            grouped = {}
            for part in ("fit", "probe"):
                group_ids = [row["id"] for row in lock["tokenized_snippets"] if row["partition"] == part]
                grouped[part] = {
                    tag: torch.cat([snapshots[i][layer][tag] for i in group_ids]).to(device)
                    for tag in ("input", "before_norm", "after_norm")
                }
            corrected, rank = protected_projection(
                old, grouped["fit"]["input"], settings["relative_activation_singular_cutoff"]
            )
            ranks[key] = rank
            capped = corrected * max_step
            values[key] = (reference, (reference + capped).bfloat16(), capped)
            retained[key] = old
            replays[key] = (layer, grouped)
        attainable = branch.displacement(values, 1.0)
        if attainable <= 0:
            raise ValueError("protected FFN update has no nonzero attainable BF16 displacement")
        target = min(desired, attainable)
        lo, hi, e_lo, e_hi = branch.bracket_scalar(
            values, target, attainable, plan["scalar_binary_iterations"]
        )
        fraction = (target - e_lo) / (e_hi - e_lo) if e_hi != e_lo else 0.0
        replacements = {
            key: donor.tensor(key, "cpu") for key in read_json(branch.LOCK)["tensors_by_branch"]["attention"]
        }
        records = {}
        for index, (key, (reference, teacher, direction)) in enumerate(values.items()):
            stored, available, used = branch.fill_bf16_boundary(
                reference, teacher, direction, (lo, hi), fraction, plan["bf16_boundary_seed"] + index
            )
            delta = stored.float() - reference
            replacements[key] = stored.cpu()
            layer, states = replays[key]
            scale = attention.tensor(
                f"model.layers.{layer}.post_feedforward_layernorm.weight", device
            ).float()
            records[key] = {
                "protected_rank": ranks[key],
                "bf16_squared_displacement": float(delta.square().sum(dtype=torch.float64)),
                "bf16_boundary_coordinates": available,
                "bf16_upper_boundary_choices": used,
                **{
                    group: replay(
                        tracked,
                        retained[key],
                        direction * (lo + hi) * 0.5,
                        delta,
                        scale,
                        code.cfg["rms_norm_eps"],
                    )
                    for group, tracked in states.items()
                },
            }
    actual = sum(row["bf16_squared_displacement"] for row in records.values())
    if abs(actual / target - 1) > plan["relative_bf16_energy_tolerance"]:
        raise ValueError(f"failed to construct the nearest feasible physical BF16 budget: {actual}, {target}")
    energy = {
        "lock_sha256": sha(LOCK),
        "capture_receipt_sha256": sha(RECEIPT),
        "candidate": settings["candidate"],
        "calibration_input_tokens": receipt["actual_input_tokens"],
        "attention_bf16_squared_displacement": source_energy["attention_bf16_squared_displacement"],
        "requested_ffn_bf16_squared_displacement": desired,
        "feasible_target_ffn_bf16_squared_displacement": target,
        "actual_ffn_bf16_squared_displacement": actual,
        "total_bf16_squared_displacement": actual + source_energy["attention_bf16_squared_displacement"],
        "attainable_ffn_bf16_squared_displacement_at_max_scale": attainable,
        "global_scale_bracket": [lo * max_step, hi * max_step],
        "fraction_of_boundary_energy_chosen": fraction,
        "ffn_tensors": records,
    }
    if ENERGY.exists() and read_json(ENERGY) != energy:
        raise ValueError("projected checkpoint measurements differ from the sealed export")
    write_json(ENERGY, energy)
    branch.write_checkpoint(
        settings["candidate"],
        code,
        donor,
        replacements,
        energy,
        experiment=(PLAN, ARTIFACTS, ENERGY),
        calibration_input_tokens=receipt["actual_input_tokens"],
    )
    print("projected BF16 displacement", actual, "requested", desired, flush=True)


def audit(settings):
    import torch
    from safetensors import safe_open

    plan, anchor, _ = verify_lock(settings)
    code, _ = sources(plan)
    energy = read_json(ENERGY)
    candidate = ARTIFACTS / settings["candidate"]
    manifest = read_json(candidate / "fusion.json")
    verify(ENERGY, manifest["branch_energy_sha256"])
    targeted = energy["ffn_tensors"]
    base = branch.ARTIFACTS / anchor
    unchanged, seen, params, measured = 0, 0, 0, 0.0
    for shard in sorted(set(code.mapping.values())):
        with (
            safe_open(candidate / shard, framework="pt", device="cpu") as output,
            safe_open(base / shard, framework="pt", device="cpu") as original,
        ):
            keys = output.keys()
            if keys != original.keys():
                raise ValueError(f"candidate shard key drift: {shard}")
            for key in keys:
                value, reference = output.get_tensor(key), original.get_tensor(key)
                params += value.numel()
                if key not in targeted:
                    if not torch.equal(value.view(torch.uint8), reference.view(torch.uint8)):
                        raise ValueError(f"unselected tensor differs from the attention anchor: {key}")
                    unchanged += 1
                else:
                    measured += float((value.float() - reference.float()).square().sum(dtype=torch.float64))
                    seen += 1
    if (
        seen != len(targeted)
        or params != manifest["total_parameters"]
        or abs(measured / energy["actual_ffn_bf16_squared_displacement"] - 1) > 1e-9
    ):
        raise ValueError("the actual guarded BF16 tensor bytes disagree with the export")
    audit_result = {
        "down_projection_tensors_verified": seen,
        "tensors_byte_identical_to_the_attention_anchor": unchanged,
        "parameters": params,
        "actual_ffn_bf16_squared_displacement": measured,
    }
    write_json(REPORTS / f"{STEM}_tensor_audit.json", audit_result)
    print(audit_result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture", "export", "audit", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument(
        "--cohort", choices=("diagnostic", "formal-generation", "holdout-ifeval"), default="diagnostic"
    )
    args = parser.parse_args()
    settings = read_json(PLAN)
    if args.action == "freeze":
        freeze(settings)
    elif args.action == "capture":
        capture(settings, args.device)
    elif args.action == "export":
        export(settings, args.device)
    elif args.action == "audit":
        audit(settings)
    else:
        plan, anchor, _ = verify_lock(settings)
        if args.action == "run":
            branch.run_verified(
                plan,
                settings["candidate"],
                args.device,
                args.cohort,
                experiment=(PLAN, ENERGY, ARTIFACTS, ROOT, DECISION),
            )
        else:
            from scripts.report_ifeval_layer_intermediate import report

            report(
                plan,
                settings["candidate"],
                anchor,
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                comparison=settings["output_reference"],
                calibration_budget=settings["calibration_tokens_max"],
            )


if __name__ == "__main__":
    main()
