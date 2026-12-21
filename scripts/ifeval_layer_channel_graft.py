"""Graft paired SwiGLU input rows and output columns using signed branch effects."""

import argparse
from pathlib import Path

from drydistill.fusion_export import Weights, ffn_keys
from drydistill.generation import prompt
from scripts import ifeval_layer_branch_graft as branch
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_layer_channel_graft"
PLAN = Path(f"configs/{STEM}.json")
SCRIPT = Path(f"scripts/{STEM}.py")
LOCK = REPORTS / f"{STEM}_lock.json"
CAPTURE_RECEIPT = REPORTS / f"{STEM}_capture.json"
ENERGY = REPORTS / f"{STEM}_energy.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_channel_graft")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_channel_graft")
CAPTURE = ROOT / "ffn_inputs.pt"
GROUPS = ("if", "code", "math")


def effective_plan(settings):
    verify(branch.PLAN, settings["branch_plan_sha256"])
    plan = read_json(branch.PLAN)
    previous = branch.verify_lock(plan)
    anchor = settings["attention_anchor"]
    if anchor != plan["candidates"][0]:
        raise ValueError("the graft requires the frozen attention anchor")
    for path, field in (
        (branch.DECISION, "branch_decision_sha256"),
        (branch.ARTIFACTS / anchor / "fusion.json", "attention_manifest_sha256"),
        (branch.ROOT / "results/generation" / anchor / "diag.jsonl", "attention_coding_sha256"),
        (branch.ROOT / "ifeval" / anchor / "rows.jsonl", "attention_instruction_sha256"),
    ):
        verify(path, settings[field])
    for source, digest in previous["teacher_manifests"].items():
        verify(Path(source) / "source.json", digest)
    return {**plan, "candidates": [settings["candidate"]], "diagnostic_control": anchor}


def verify_lock(settings):
    plan = effective_plan(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(SCRIPT, lock["script_sha256"])
    verify(branch.LOCK, lock["branch_lock_sha256"])
    return plan, lock


def freeze(settings):
    from tokenizers import Tokenizer

    plan = effective_plan(settings)
    for folder in ("configs", "data"):
        branch.bind_path(ROOT / folder, Path(folder))
    for ref in (settings["attention_anchor"], plan["whole_layer_reference"]):
        for folder in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / folder / ref, branch.ROOT / folder / ref)
        branch.bind_path(ARTIFACTS / ref, branch.ARTIFACTS / ref)
    if LOCK.exists():
        verify_lock(settings)
        return
    cfg = read_json(DIRECT_CONFIG)
    gen = read_json(Path("configs/generation.json"))
    vocab = Path(cfg["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab, cfg["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab))
    rows = settings["sequences"]
    overlap = audit_overlap(
        [{"format": row["prompt"], "plain": row["prompt"], "response": row["response"]} for row in rows],
        cfg,
    )
    queries = [
        {"key": row["id"], "prompt": row["prompt"]} for row in rows if row["partition"].startswith("if_")
    ]
    _, messages = branch.pinned_runner().prompts(queries, cfg["tokenizer"], cfg["generation"])
    chat = {row["key"]: ids for row, ids, _ in messages}
    sequences = []
    for row in rows:
        prefix = chat.get(row["id"])
        if prefix is None:
            text = row["prompt"]
            if row["partition"].startswith("math_"):
                text, _ = prompt({"task": "gsm_diag", "question": text}, gen)
            prefix = tokenizer.encode(text, add_special_tokens=False).ids
        continuation = tokenizer.encode(row["response"], add_special_tokens=False).ids
        sequences.append(
            {
                "id": row["id"],
                "partition": row["partition"],
                "ids": prefix + continuation,
                "prediction_positions": list(range(len(prefix) - 1, len(prefix) + len(continuation) - 1)),
            }
        )
    ids = {row["id"] for row in sequences}
    partitions = {row["partition"] for row in sequences}
    count = sum(len(row["ids"]) for row in sequences)
    if (
        len(ids) != len(sequences)
        or partitions != {f"{group}_{part}" for group in GROUPS for part in ("fit", "probe")}
        or not 0 < count <= settings["calibration_token_cap"]
    ):
        raise ValueError(f"invalid frozen calibration partitions or token budget: {count}")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "script_sha256": sha(SCRIPT),
            "branch_lock_sha256": sha(branch.LOCK),
            "layers_zero_based": plan["layers_zero_based"],
            "input_tokens": count,
            "overlap": overlap,
            "sequences": sequences,
        },
    )
    print("frozen single-anchor synthetic input tokens", count, flush=True)


def capture(settings, device):
    import torch
    from transformers import AutoModelForCausalLM

    from drydistill.olmo_rope import olmo_layer_rope

    _, lock = verify_lock(settings)
    if CAPTURE_RECEIPT.exists():
        receipt = read_json(CAPTURE_RECEIPT)
        verify(LOCK, receipt["lock_sha256"])
        verify(CAPTURE, receipt["capture_sha256"])
        return
    model = AutoModelForCausalLM.from_pretrained(
        branch.ARTIFACTS / settings["attention_anchor"],
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    reservation = ROOT / "capture.reserved.json"
    with reservation.open("x", encoding="utf-8"):
        pass
    write_json(reservation, {"lock_sha256": sha(LOCK), "input_tokens": lock["input_tokens"]})
    states, observations, handles = {}, {}, []

    def capture_input(_module, args, layer):
        states[layer] = args[0][0].detach()

    for layer in lock["layers_zero_based"]:
        handles.append(
            model.model.layers[layer].mlp.register_forward_pre_hook(
                lambda module, args, layer=layer: capture_input(module, args, layer)
            )
        )
    count = 0
    try:
        with torch.inference_mode(), olmo_layer_rope(model):
            for row in lock["sequences"]:
                tokens = torch.tensor([row["ids"]], device=device)
                model.model(tokens, use_cache=False)
                if states.keys() != set(lock["layers_zero_based"]):
                    raise ValueError("not all frozen MLP inputs were captured")
                observations[row["id"]] = {
                    layer: value[row["prediction_positions"]].cpu() for layer, value in states.items()
                }
                states.clear()
                count += tokens.numel()
    finally:
        for handle in handles:
            handle.remove()
    if count != lock["input_tokens"]:
        raise ValueError("the actual input token count differs from the lock")
    temp = CAPTURE.with_suffix(".pending")
    torch.save(observations, temp)
    temp.replace(CAPTURE)
    write_json(
        CAPTURE_RECEIPT,
        {
            "capture_sha256": sha(CAPTURE),
            "lock_sha256": sha(LOCK),
            "input_tokens": count,
            "forward_calls": len(observations),
        },
    )
    print("captured SwiGLU inputs", count, flush=True)


def intermediate(x, weights):
    from torch.nn.functional import linear, silu

    gate, up, _ = weights
    return silu(linear(x, gate)) * linear(x, up)


def channel_effects(base_act, donor_act, base_down, donor_down):
    """Return the per-channel signed contribution and the mean squared effect."""
    a = donor_act.float()
    dx = a - base_act.float()
    old_w = base_down.float()
    dw = donor_down.float() - old_w
    target = dx @ old_w.T + a @ dw.T
    norm = target.square().sum(1).mean().clamp_min(1e-30)
    signed = (dx * (target @ old_w) + a * (target @ dw)).mean(0) / norm
    energy = (
        dx.square().mean(0) * old_w.square().sum(0)
        + a.square().mean(0) * dw.square().sum(0)
        + 2 * (dx * a).mean(0) * (old_w * dw).sum(0)
    ).clamp_min(0)
    return signed, energy


def graft(base, donor, selected):
    gate, up, down = (value.clone() for value in base)
    gate[selected] = donor[0][selected]
    up[selected] = donor[1][selected]
    down[:, selected] = donor[2][:, selected]
    return gate, up, down


def observed_residual(x, weights, gain, epsilon):
    from torch.nn.functional import linear

    raw = linear(intermediate(x, weights), weights[2]).float()
    return (raw * (raw.square().mean(-1, keepdim=True) + epsilon).rsqrt() * gain).bfloat16().float()


def replay(x, base, donor, chosen, control, gain, epsilon):
    original, full, new, random = (
        observed_residual(x, values, gain, epsilon) for values in (base, donor, chosen, control)
    )
    target = full - original
    energy = target.double().square().sum()
    if not energy > 0:
        raise ValueError("the two BF16 endpoints have no residual effect on a frozen probe")

    def measurements(state):
        shift = (state - original).double()
        return {
            "squared_donor_distance_ratio": float((shift - target).square().sum() / energy),
            "signed_donor_effect_fraction": float((shift * target).sum() / energy),
            "residual_shift_energy_fraction": float(shift.square().sum() / energy),
        }

    return {
        "prediction_positions": len(x),
        "full_if_postnorm_displacement_squared": float(energy),
        "selected": measurements(new),
        "uniform_same_width": measurements(random),
    }


def export(settings, device):
    import torch

    plan, lock = verify_lock(settings)
    receipt = read_json(CAPTURE_RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    if receipt["input_tokens"] != lock["input_tokens"]:
        raise ValueError("the measured calibration token count differs from the frozen budget")
    records = torch.load(CAPTURE, map_location="cpu", weights_only=True)
    code, donor = sources(plan)
    anchor = Weights(branch.ARTIFACTS / settings["attention_anchor"])
    channels = anchor.cfg["intermediate_size"]
    num = settings["channels_per_layer"]
    if num * 8 != channels:
        raise ValueError("the precommitted per-layer edit is one eighth of the intermediate width")
    eps = anchor.cfg["rms_norm_eps"]
    rng = torch.Generator(device="cpu").manual_seed(settings["comparison_seed"])
    updates, results = {}, {}
    parts = {
        f"{group}_{part}": [row["id"] for row in lock["sequences"] if row["partition"] == f"{group}_{part}"]
        for group in GROUPS
        for part in ("fit", "probe")
    }
    with torch.inference_mode():
        for layer in lock["layers_zero_based"]:
            keys = ffn_keys(layer)
            base = tuple(anchor.tensor(key, device) for key in keys)
            teacher = tuple(donor.tensor(key, device) for key in keys)
            gain = anchor.tensor(f"model.layers.{layer}.post_feedforward_layernorm.weight", device)

            def state(part, captured_layer=layer):
                return torch.cat([records[key][captured_layer] for key in parts[part]]).to(device)

            measured = {}
            for group in GROUPS:
                x = state(f"{group}_fit")
                measured[group] = channel_effects(
                    intermediate(x, base), intermediate(x, teacher), base[2], teacher[2]
                )
            penalty = (
                sum(measured[g][1] / measured[g][1].sum().clamp_min(1e-30) for g in ("code", "math")) / 2
            )
            score = measured["if"][0].clamp_min(0) / (
                penalty + settings["guard_floor_in_uniform_units"] / channels
            )
            if not torch.isfinite(score).all():
                raise ValueError(f"nonfinite fit score in layer {layer}")
            selected = score.argsort(descending=True, stable=True)[:num].sort().values
            uniform = torch.randperm(channels, generator=rng)[:num].to(device)
            choice = graft(base, teacher, selected)
            control = graft(base, teacher, uniform)
            actual_energy = sum(
                float((new.float() - old.float()).square().sum(dtype=torch.float64))
                for new, old in zip(choice, base, strict=True)
            )
            full_energy = sum(
                float((new.float() - old.float()).square().sum(dtype=torch.float64))
                for new, old in zip(teacher, base, strict=True)
            )
            results[str(layer)] = {
                "selected_channels": selected.cpu().tolist(),
                "actual_ffn_squared_displacement": actual_energy,
                "full_if_ffn_squared_displacement": full_energy,
                "replay": {
                    part: replay(state(part), base, teacher, choice, control, gain, eps) for part in parts
                },
            }
            updates.update({key: value.cpu() for key, value in zip(keys, choice, strict=True)})
            print("grafted layer", layer, "BF16 squared displacement", actual_energy, flush=True)
    report = {
        "lock_sha256": sha(LOCK),
        "capture_sha256": receipt["capture_sha256"],
        "calibration_input_tokens": receipt["input_tokens"],
        "channels_per_layer": num,
        "layers": results,
    }
    if ENERGY.exists() and read_json(ENERGY) != report:
        raise ValueError("the previously recorded channel geometry differs")
    write_json(ENERGY, report)
    branch.write_checkpoint(
        settings["candidate"],
        code,
        donor,
        updates,
        report,
        experiment=(PLAN, ARTIFACTS, ENERGY),
        calibration_input_tokens=receipt["input_tokens"],
        checkpoint_base=anchor,
    )


def audit(settings):
    import torch

    from scripts.ifeval_layer_gate_restore import verify_exact_checkpoint

    plan, _ = verify_lock(settings)
    evidence = read_json(ENERGY)
    verify(LOCK, evidence["lock_sha256"])
    anchor = Weights(branch.ARTIFACTS / settings["attention_anchor"])
    _, donor = sources(plan)
    target = Weights(ARTIFACTS / settings["candidate"])
    keys = {key for layer in plan["layers_zero_based"] for key in ffn_keys(layer)}
    _, unchanged, params = verify_exact_checkpoint(target.path, anchor, target, keys, ENERGY)
    for layer in plan["layers_zero_based"]:
        indices = evidence["layers"][str(layer)]["selected_channels"]
        if len(set(indices)) != settings["channels_per_layer"]:
            raise ValueError("the physical channel selection count differs from the lock")
        keys = ffn_keys(layer)
        old = tuple(anchor.tensor(key, "cpu") for key in keys)
        new = tuple(donor.tensor(key, "cpu") for key in keys)
        for key, expected in zip(keys, graft(old, new, indices), strict=True):
            if not torch.equal(target.tensor(key, "cpu").view(torch.int16), expected.view(torch.int16)):
                raise ValueError(f"saved channel does not match the registered BF16 endpoint: {key}")
    write_json(
        REPORTS / f"{STEM}_tensor_audit.json",
        {
            "manifest_sha256": sha(target.path / "fusion.json"),
            "modified_ffn_tensors_verified_at_endpoints": 3 * len(plan["layers_zero_based"]),
            "unchanged_anchored_tensors": unchanged,
            "parameters": params,
        },
    )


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
        plan, _ = verify_lock(settings)
        if args.action == "run":
            branch.run_verified(
                plan,
                settings["candidate"],
                args.device,
                args.cohort,
                experiment=(PLAN, ENERGY, ARTIFACTS, ROOT, DECISION),
            )
        else:
            from scripts.ifeval_layer_gate_restore import compare_coding_mechanisms
            from scripts.report_ifeval_layer_intermediate import report

            report(
                plan,
                settings["candidate"],
                settings["attention_anchor"],
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                calibration_budget=settings["calibration_token_cap"],
            )
            compare_coding_mechanisms(
                settings["attention_anchor"], settings["candidate"], ROOT, REPORTS / f"{STEM}_mechanisms.json"
            )


if __name__ == "__main__":
    main()
