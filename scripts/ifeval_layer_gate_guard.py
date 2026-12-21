"""Test an instruction-protected Code gate restoration at its original BF16 budget."""

import argparse
from pathlib import Path

from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_layer_gate_restore as restore
from scripts import ifeval_layer_natural_entry as natural
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_code_guard import protected_projection
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_layer_gate_guard"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
RECEIPT = REPORTS / f"{STEM}_capture.json"
ENERGY = REPORTS / f"{STEM}_feasibility.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_gate_guard")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_gate_guard")
CAPTURE = ROOT / "synthetic_gate_inputs.pt"


def prior(settings):
    verify(restore.PLAN, settings["gate_plan_sha256"])
    old = read_json(restore.PLAN)
    plan, attention, _ = restore.verify_lock(old)
    gate = settings["gate_reference"]
    if gate != old["candidate"]:
        raise ValueError("instruction protection must start from the sealed complete Code gate restoration")
    for path, field in (
        (restore.DECISION, "gate_decision_sha256"),
        (restore.ENERGY, "gate_energy_sha256"),
        (restore.ARTIFACTS / gate / "fusion.json", "gate_manifest_sha256"),
        (restore.ROOT / "results/generation" / gate / "diag.jsonl", "gate_coding_sha256"),
        (restore.ROOT / "ifeval" / gate / "rows.jsonl", "gate_ifeval_sha256"),
    ):
        verify(path, settings[field])
    return {**plan, "candidates": [settings["candidate"]]}, attention, old


def verify_lock(settings):
    plan, attention, old = prior(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(restore.LOCK, lock["restoration_lock_sha256"])
    return plan, attention, old, lock


def freeze(settings):
    from tokenizers import Tokenizer

    plan, attention, old = prior(settings)
    anchor = old["anchor_checkpoint"]
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for name in (anchor, attention, plan["whole_layer_reference"], settings["gate_reference"]):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / name, restore.ROOT / path / name)
        branch.bind_path(ARTIFACTS / name, restore.ARTIFACTS / name)
    if LOCK.exists():
        verify_lock(settings)
        return
    config = read_json(DIRECT_CONFIG)
    vocab_path = Path(config["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab_path, config["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab_path))
    samples = settings["samples"]
    disjoint = audit_overlap(
        [{"format": row["prompt"], "plain": row["prompt"], "response": row["response"]} for row in samples],
        config,
    )
    ready = [
        {"key": row["id"], "prompt": row["prompt"]}
        for row in samples
        if row["partition"].startswith("instruction")
    ]
    _, chat = branch.pinned_runner().prompts(ready, config["tokenizer"], config["generation"])
    rendered = {row["key"]: ids for row, ids, _ in chat}
    tokenized = []
    for sample in samples:
        prefix = rendered.get(sample["id"])
        if prefix is None:
            prefix = tokenizer.encode(sample["prompt"], add_special_tokens=False).ids
        tail = tokenizer.encode(sample["response"], add_special_tokens=False).ids[
            : settings["continuation_head_positions"]
        ]
        tokenized.append(
            {
                "id": sample["id"],
                "partition": sample["partition"],
                "ids": prefix + tail,
                "capture_start": max(0, len(prefix) - settings["prompt_tail_positions"]),
            }
        )
    input_tokens = sum(len(row["ids"]) for row in tokenized)
    if input_tokens > settings["calibration_input_tokens_max"]:
        raise ValueError(f"synthetic function space exceeds the frozen ceiling: {input_tokens}")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "restoration_lock_sha256": sha(restore.LOCK),
            "partitions": ["instruction_fit", "instruction_probe", "code_probe"],
            "calibration_input_tokens": input_tokens,
            "overlap": disjoint,
            "tokenized": tokenized,
        },
    )
    print("frozen synthetic inputs", input_tokens, flush=True)


def capture(settings, device):
    plan, _, old, lock = verify_lock(settings)
    capture_inputs(
        plan["layers_zero_based"],
        natural.ARTIFACTS / old["anchor_checkpoint"],
        lock,
        (LOCK, ROOT, CAPTURE, RECEIPT),
        device,
    )


def capture_inputs(layers, checkpoint, lock, paths, device):
    import torch
    from transformers import AutoModelForCausalLM

    from drydistill.olmo_rope import olmo_layer_rope

    lock_path, workspace, capture_path, receipt_path = paths
    if receipt_path.exists():
        verify(capture_path, read_json(receipt_path)["capture_sha256"])
        return
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    cursor = {}
    handles = [
        model.model.layers[layer].mlp.gate_proj.register_forward_pre_hook(
            lambda module, inputs, layer=layer: cursor.__setitem__(layer, inputs[0][0].cpu())
        )
        for layer in layers
    ]
    reservation = workspace / "capture.reserved.json"
    with reservation.open("x", encoding="utf-8"):
        pass
    write_json(
        reservation,
        {"lock_sha256": sha(lock_path), "reserved_input_tokens": lock["calibration_input_tokens"]},
    )
    records, counted = {}, 0
    try:
        with torch.inference_mode(), olmo_layer_rope(model):
            for row in lock["tokenized"]:
                ids = torch.tensor([row["ids"]], device=device)
                model.model(ids, use_cache=False)
                records[row["id"]] = {
                    layer: value[row["capture_start"] :].clone() for layer, value in cursor.items()
                }
                cursor.clear()
                counted += ids.numel()
    finally:
        for hook in handles:
            hook.remove()
    if counted != lock["calibration_input_tokens"]:
        raise ValueError("the recorded forward count changed after freezing")
    pending = capture_path.with_suffix(".pending")
    torch.save(records, pending)
    pending.replace(capture_path)
    write_json(
        receipt_path,
        {
            "lock_sha256": sha(lock_path),
            "capture_sha256": sha(capture_path),
            "calibration_input_tokens": counted,
            "forward_calls": len(records),
        },
    )
    print("captured", counted, "synthetic input tokens", flush=True)


def replay_residuals(inputs, gate_anchor, gate_donor, gate_candidate, up, down, scale, eps):
    import torch

    values = torch.nn.functional.linear(inputs, up)

    def readout(gate):
        gates = torch.nn.functional.silu(torch.nn.functional.linear(inputs, gate))
        projected = torch.nn.functional.linear(gates * values, down).float()
        return (
            (projected * (projected.square().mean(dim=1, keepdim=True) + eps).rsqrt() * scale)
            .bfloat16()
            .float()
        )

    baseline = readout(gate_anchor)
    donor = readout(gate_donor) - baseline
    candidate = readout(gate_candidate) - baseline
    return {
        "donor_squared_change": float(donor.square().sum(dtype=torch.float64)),
        "candidate_squared_change": float(candidate.square().sum(dtype=torch.float64)),
        "candidate_squared_error_to_donor": float((candidate - donor).square().sum(dtype=torch.float64)),
        "candidate_donor_dot": float((candidate * donor).sum(dtype=torch.float64)),
        "positions": inputs.shape[0],
    }


def ratios(layers, partition):
    totals = {
        key: sum(row["replay"][partition][key] for row in layers.values())
        for key in ("donor_squared_change", "candidate_squared_change", "candidate_squared_error_to_donor")
    }
    original = totals["donor_squared_change"]
    if original <= 0:
        raise ValueError(f"synthetic branch donor has no measurable effect in {partition}")
    return {
        **totals,
        "relative_candidate_change_rms": (totals["candidate_squared_change"] / original) ** 0.5,
        "relative_candidate_error_to_donor_rms": (totals["candidate_squared_error_to_donor"] / original)
        ** 0.5,
    }


def check_and_export(settings, device):
    import torch

    from drydistill.fusion_export import Weights

    plan, _, old, lock = verify_lock(settings)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    if receipt["calibration_input_tokens"] != lock["calibration_input_tokens"]:
        raise ValueError("the calibration receipt has a different token count")
    records = torch.load(CAPTURE, map_location="cpu", weights_only=True)
    code, if_donor = sources(plan)
    natural_anchor = Weights(natural.ARTIFACTS / old["anchor_checkpoint"])
    prior_gate = Weights(restore.ARTIFACTS / settings["gate_reference"])
    target = read_json(restore.ENERGY)["actual_bf16_squared_displacement_from_natural_entry"]
    groups, values, donors, details, replacements = {}, {}, {}, {}, {}
    max_step = settings["max_projected_scale"]
    with torch.inference_mode():
        for layer in plan["layers_zero_based"]:
            key = f"model.layers.{layer}.mlp.gate_proj.weight"
            d = prior_gate.tensor(key, device)
            anchor = natural_anchor.tensor(key, device).float()
            groups[key] = {
                tag: torch.cat(
                    [records[row["id"]][layer] for row in lock["tokenized"] if row["partition"] == tag]
                ).to(device)
                for tag in lock["partitions"]
            }
            direction, rank = protected_projection(
                d.float() - anchor,
                groups[key]["instruction_fit"],
                settings["instruction_relative_singular_cutoff"],
            )
            capped = direction * max_step
            values[key] = (anchor, (anchor + capped).bfloat16(), capped)
            donors[key] = d
            details[key] = {"fit_instruction_rank": rank}
        attainable = branch.displacement(values, 1.0)
        if attainable <= 0:
            raise ValueError("the projected gate donor has no nonzero BF16 displacement")
        bounded = min(attainable, target)
        lo, hi, e_lo, e_hi = branch.bracket_scalar(
            values, bounded, attainable, plan["scalar_binary_iterations"]
        )
        fraction = (bounded - e_lo) / (e_hi - e_lo) if e_hi != e_lo else 0.0
        for index, (key, (reference, capped, direction)) in enumerate(values.items()):
            stored, available, used = branch.fill_bf16_boundary(
                reference, capped, direction, (lo, hi), fraction, plan["bf16_boundary_seed"] + index
            )
            replacements[key] = stored.cpu()
            base = ".".join(key.split(".")[:3])
            up = natural_anchor.tensor(base + ".mlp.up_proj.weight", device)
            down = natural_anchor.tensor(base + ".mlp.down_proj.weight", device)
            scale = natural_anchor.tensor(base + ".post_feedforward_layernorm.weight", device).float()
            details[key] |= {
                "actual_bf16_squared_displacement": float(
                    (stored.float() - reference).square().sum(dtype=torch.float64)
                ),
                "bf16_boundary_coordinates": available,
                "bf16_upper_boundary_choices": used,
                "replay": {
                    part: replay_residuals(
                        inputs,
                        reference.bfloat16(),
                        donors[key],
                        stored,
                        up,
                        down,
                        scale,
                        code.cfg["rms_norm_eps"],
                    )
                    for part, inputs in groups[key].items()
                },
            }
    actual = sum(item["actual_bf16_squared_displacement"] for item in details.values())
    outcomes = {part: ratios(details, part) for part in lock["partitions"]}
    meets = {
        "physical_bf16_energy": abs(actual / target - 1) <= plan["relative_bf16_energy_tolerance"],
        "heldout_code_effect": outcomes["code_probe"]["relative_candidate_error_to_donor_rms"]
        <= settings["maximum_code_error_relative_to_gate_donor_effect"],
        "heldout_instruction_protection": outcomes["instruction_probe"]["relative_candidate_change_rms"]
        <= settings["maximum_instruction_displacement_relative_to_gate_donor_effect"],
    }
    evidence = {
        "lock_sha256": sha(LOCK),
        "calibration_input_tokens": receipt["calibration_input_tokens"],
        "requested_bf16_squared_displacement": target,
        "actual_bf16_squared_displacement": actual,
        "global_scale_bracket": [lo * max_step, hi * max_step],
        "function_space_replay": outcomes,
        "prefilter_components": meets,
        "feasible_for_diagnostic": all(meets.values()),
        "tensors": details,
    }
    if ENERGY.exists() and read_json(ENERGY) != evidence:
        raise ValueError("previously sealed synthetic feasibility changed")
    write_json(ENERGY, evidence)
    print("feasibility", meets, outcomes, flush=True)
    if all(meets.values()):
        branch.write_checkpoint(
            settings["candidate"],
            code,
            if_donor,
            replacements,
            evidence,
            experiment=(PLAN, ARTIFACTS, ENERGY),
            calibration_input_tokens=receipt["calibration_input_tokens"],
            checkpoint_base=natural_anchor,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture", "export", "run", "report"))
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
        check_and_export(settings, args.device)
    else:
        plan, attention, _, _ = verify_lock(settings)
        evidence = read_json(ENERGY)
        verify(LOCK, evidence["lock_sha256"])
        if not evidence["feasible_for_diagnostic"]:
            raise ValueError("the predeclared independent synthetic feasibility gate did not pass")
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
                attention,
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                comparison=plan["diagnostic_control"],
                calibration_budget=settings["calibration_input_tokens_max"],
            )


if __name__ == "__main__":
    main()
