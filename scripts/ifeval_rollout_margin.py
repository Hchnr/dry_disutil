"""Fit an internal FFN edit to frozen early-token margins on student rollouts."""

import argparse
import gc
from pathlib import Path

from drydistill.fusion_export import Weights
from drydistill.generation import prompt
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_layer_readout_transport as previous
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_rollout_margin"
PLAN = Path(f"configs/{STEM}.json")
RUNNER = Path(f"scripts/{STEM}.py")
LOCK = REPORTS / f"{STEM}_lock.json"
RECEIPT = REPORTS / f"{STEM}_capture.json"
ENERGY = REPORTS / f"{STEM}_feasibility.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/rollout_margin")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_rollout_margin")
CAPTURE = ROOT / "causal_rollouts.pt"
GROUPS = ("code", "if", "math")


def effective_plan(settings):
    verify(previous.PLAN, settings["student_plan_sha256"])
    past = read_json(previous.PLAN)
    plan, attention, _ = previous.verify_lock(past)
    student = settings["student"]
    if student != past["candidate"] or settings["code_reference"] != attention:
        raise ValueError("the margin experiment must use its two frozen fusion endpoints")
    for path, field in (
        (previous.DECISION, "student_decision_sha256"),
        (previous.ARTIFACTS / student / "fusion.json", "student_manifest_sha256"),
        (previous.ROOT / "results/generation" / student / "diag.jsonl", "student_coding_sha256"),
        (previous.ROOT / "ifeval" / student / "rows.jsonl", "student_instruction_sha256"),
        (previous.ARTIFACTS / attention / "fusion.json", "reference_manifest_sha256"),
    ):
        verify(path, settings[field])
    return {**plan, "candidates": [settings["candidate"]], "diagnostic_control": student}


def verify_lock(settings):
    plan = effective_plan(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(RUNNER, lock["runner_sha256"])
    verify(previous.LOCK, lock["student_lock_sha256"])
    return plan, lock


def freeze(settings):
    from tokenizers import Tokenizer

    plan = effective_plan(settings)
    names = (settings["student"], settings["code_reference"], plan["whole_layer_reference"])
    for folder in ("configs", "data"):
        branch.bind_path(ROOT / folder, Path(folder))
    for name in names:
        for folder in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / folder / name, previous.ROOT / folder / name)
        branch.bind_path(ARTIFACTS / name, previous.ARTIFACTS / name)
    if LOCK.exists():
        verify_lock(settings)
        return
    cfg = read_json(DIRECT_CONFIG)
    gen = read_json(Path("configs/generation.json"))
    vocab = Path(cfg["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab, cfg["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab))
    items = settings["samples"]
    overlap = audit_overlap(
        [{"format": row["prompt"], "plain": row["prompt"], "response": ""} for row in items], cfg
    )
    query = [{"key": row["id"], "prompt": row["prompt"]} for row in items if row["group"].startswith("if_")]
    _, chat = branch.pinned_runner().prompts(query, cfg["tokenizer"], cfg["generation"])
    chat_ids = {row["key"]: ids for row, ids, _ in chat}
    sequences = []
    for sample in items:
        domain, _ = sample["group"].split("_")
        ids = chat_ids.get(sample["id"])
        if ids is None:
            text = sample["prompt"]
            if domain == "math":
                text, _ = prompt({"task": "gsm_diag", "question": text}, gen)
            ids = tokenizer.encode(text, add_special_tokens=False).ids
        steps = settings["code_steps"] if domain == "code" else settings["guard_steps"]
        sequences.append({"id": sample["id"], "group": sample["group"], "ids": ids, "steps": steps})
    counts = {
        role: sum(len(row["ids"]) + row["steps"] - 1 for row in sequences if row["group"].startswith(group))
        for role, group in (("student", ""), ("reference", "code_"), ("candidate_probe", "code_probe"))
    }
    if sum(counts.values()) > settings["input_token_cap"]:
        raise ValueError(f"the fixed capture plus independent rollout cap would be {sum(counts.values())}")
    if len({row["id"] for row in sequences}) != len(sequences) or {row["group"] for row in sequences} != {
        f"{group}_{partition}" for group in GROUPS for partition in ("fit", "probe")
    }:
        raise ValueError("all named fit and held-back groups must be distinct")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "runner_sha256": sha(RUNNER),
            "student_lock_sha256": sha(previous.LOCK),
            "sequence_input_token_reservations": counts,
            "eos": gen["stops"],
            "overlap": overlap,
            "sequences": sequences,
        },
    )
    print("locked token reservations", counts, flush=True)


def load_model(path, device):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa", device_map={"": device}
    ).eval()


def rollout(model, row, stop, *, forced=None, snapshot=None):
    import torch

    inputs = torch.tensor([row["ids"]], device=model.device)
    past, picked, logits, states, count = None, [], [], [], 0
    steps = row["steps"] if forced is None else len(forced)
    for step in range(steps):
        out = model(inputs, past_key_values=past, use_cache=True, logits_to_keep=1)
        count += inputs.numel()
        values = out.logits.reshape(-1)
        logits.append(values.bfloat16().cpu())
        if snapshot is not None:
            states.append({name: value[0, -1].cpu() for name, value in snapshot.items()})
        past = out.past_key_values
        token = int(values.argmax()) if forced is None else forced[step]
        picked.append(token)
        if token in stop:
            break
        inputs = inputs.new_tensor([[token]])
    return {
        "token_ids": picked,
        "logits": torch.stack(logits),
        "states": {name: torch.stack([s[name] for s in states]) for name in snapshot} if states else {},
    }, count


def capture(settings, device):
    import torch

    from drydistill.olmo_rope import olmo_layer_rope

    _, lock = verify_lock(settings)
    if RECEIPT.exists():
        verify(CAPTURE, read_json(RECEIPT)["capture_sha256"])
        return
    with (ROOT / "capture.reserved").open("x", encoding="utf-8"):
        pass
    student, reference = {}, {}
    counts = {"student": 0, "reference": 0}
    model = load_model(previous.ARTIFACTS / settings["student"], device)
    mlp = model.model.layers[-1].mlp
    snapshot = {}

    def save_residual(_module, args):
        snapshot["before_ffn_residual"] = args[0].detach()

    def save_product(_module, args):
        snapshot["swiglu"] = args[0].detach()

    with (
        mlp.register_forward_pre_hook(save_residual),
        mlp.down_proj.register_forward_pre_hook(save_product),
        torch.inference_mode(),
        olmo_layer_rope(model),
    ):
        for row in lock["sequences"]:
            student[row["id"]], used = rollout(model, row, lock["eos"], snapshot=snapshot)
            counts["student"] += used
    del model, mlp
    gc.collect()
    torch.cuda.empty_cache()
    model = load_model(previous.ARTIFACTS / settings["code_reference"], device)
    with torch.inference_mode(), olmo_layer_rope(model):
        for row in lock["sequences"]:
            if row["group"].startswith("code_"):
                comparator, used = rollout(model, row, lock["eos"], forced=student[row["id"]]["token_ids"])
                reference[row["id"]] = comparator["logits"]
                counts["reference"] += used
    for role, used in counts.items():
        if used > lock["sequence_input_token_reservations"][role]:
            raise ValueError(f"{role} exceeded its locked capture count")
    temp = CAPTURE.with_suffix(".pending")
    torch.save({"student": student, "reference": reference}, temp)
    temp.replace(CAPTURE)
    write_json(
        RECEIPT, {"capture_sha256": sha(CAPTURE), "lock_sha256": sha(LOCK), "actual_input_tokens": counts}
    )
    print("captured actual input tokens", counts, flush=True)


def rms(value, gain, epsilon):
    x = value.float()
    return (gain * (x * (x.square().mean(1, keepdim=True) + epsilon).rsqrt())).bfloat16()


def rms_backward(value, gain, signal, epsilon):
    x = value.double()
    scaled = signal.double() * gain.double()
    r_inv = (x.square().mean(1, keepdim=True) + epsilon).rsqrt()
    return scaled * r_inv - x * (x * scaled).mean(1, keepdim=True) * r_inv.pow(3)


def measured_layer(z, residual, down, gain, final_gain, epsilon):
    from torch.nn.functional import linear

    raw = linear(z, down)
    last_residual = residual + rms(raw, gain, epsilon)
    return raw, last_residual, rms(last_residual, final_gain, epsilon)


def margin_targets(student_logits, reference_logits, minimum_margin, max_request):
    import torch

    selected = reference_logits.argmax(1)
    alternative = student_logits.float().clone()
    i = torch.arange(len(selected), device=student_logits.device)
    alternative[i, selected] = -torch.inf
    other = alternative.argmax(1)
    teacher = reference_logits[i, selected].float() - reference_logits[i, other].float()
    current = student_logits[i, selected].float() - student_logits[i, other].float()
    gap = (teacher - current).clamp(min=0, max=max_request)
    mask = (teacher >= minimum_margin) & (gap >= minimum_margin)
    return selected, other, gap, teacher, current, mask


def fit_edit(inputs, guards, directions, requests, ridge, cutoff):
    import torch

    x, g = inputs.double(), directions.double()
    _, values, vectors = torch.linalg.svd(guards.double(), full_matrices=False)
    neutral = vectors[values > values[0] * cutoff]
    x = x - (x @ neutral.T) @ neutral
    gram = (x @ x.T) * (g @ g.T)
    reg = ridge * gram.diag().mean()
    if not reg > 0:
        raise ValueError("no active margin directions remain after guarding IF and mathematics")
    dual = torch.linalg.solve(
        gram + reg * torch.eye(len(x), dtype=x.dtype, device=x.device), requests.double()
    )
    return (g.T * dual) @ x, float(reg), len(neutral)


def physical_measure(logits, new, mentor, settings):
    import torch

    p = torch.log_softmax(logits.double(), dim=1)
    q = torch.log_softmax(new.double(), dim=1)
    detail = {
        "positions": len(logits),
        "kl_nats": float((p.exp() * (p - q)).sum(1).mean()),
        "base_first_id": int(logits[0].argmax()),
        "edited_first_id": int(new[0].argmax()),
    }
    if mentor is None:
        return detail
    win, lose, goal, _, current, mask = margin_targets(
        logits, mentor, settings["minimum_teacher_margin"], settings["maximum_margin_request"]
    )
    i = torch.arange(len(win), device=logits.device)
    margin = new[i, win].float() - new[i, lose].float()
    return {
        **detail,
        "events": int(mask.sum()),
        "base_top1_teacher_ties_counting_argmax": int((logits.argmax(1) == win).sum()),
        "edited_top1_teacher_ties_counting_argmax": int((new.argmax(1) == win).sum()),
        "baseline_margin_squared_error": float(goal[mask].square().sum()),
        "edited_margin_squared_error": float((margin[mask] - current[mask] - goal[mask]).square().sum()),
    }


def export(settings, device):
    import torch
    from torch.nn.functional import linear

    plan, lock = verify_lock(settings)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    records = torch.load(CAPTURE, weights_only=True, map_location="cpu")
    source = Weights(previous.ARTIFACTS / settings["student"])
    prefix = f"model.layers.{source.cfg['num_hidden_layers'] - 1}"
    key = prefix + ".mlp.down_proj.weight"
    down, gn, fn, head = [
        source.tensor(name, device)
        for name in (
            key,
            prefix + ".post_feedforward_layernorm.weight",
            "model.norm.weight",
            "lm_head.weight",
        )
    ]
    epsilon = source.cfg["rms_norm_eps"]
    observed = {}
    with torch.inference_mode():
        for row in lock["sequences"]:
            name = row["id"]
            z, residual = (
                records["student"][name]["states"][k].to(device) for k in ("swiglu", "before_ffn_residual")
            )
            y, final, normed = measured_layer(z, residual, down, gn, fn, epsilon)
            logits = linear(normed, head)
            real_logits = records["student"][name]["logits"].to(device)
            observed[name] = (
                z,
                residual,
                y,
                final,
                logits,
                int((logits.argmax(1) == real_logits.argmax(1)).sum()),
            )
        xs, ds, goals = [], [], []
        guards = torch.cat(
            [observed[row["id"]][0] for row in lock["sequences"] if row["group"] in ("if_fit", "math_fit")]
        )
        for row in lock["sequences"]:
            if row["group"] != "code_fit":
                continue
            name = row["id"]
            z, _, y, final, logits, _ = observed[name]
            winner, other, gap, _, _, active = margin_targets(
                logits,
                records["reference"][name].to(device),
                settings["minimum_teacher_margin"],
                settings["maximum_margin_request"],
            )
            contrast = head[winner[active]].float() - head[other[active]].float()
            direction = rms_backward(
                y[active], gn, rms_backward(final[active], fn, contrast, epsilon), epsilon
            )
            xs.append(z[active])
            ds.append(direction)
            goals.append(gap[active])
        fit_events = sum(len(x) for x in xs)
        updated, reg, rank = down, None, 0
        if fit_events:
            update, reg, rank = fit_edit(
                torch.cat(xs),
                guards,
                torch.cat(ds),
                torch.cat(goals),
                settings["ridge_relative_to_kernel_diagonal"],
                settings["guard_singular_relative_cutoff"],
            )
            updated = (down.double() + update).bfloat16()
        outcomes = {}
        for row in lock["sequences"]:
            name, group = row["id"], row["group"]
            z, residual, _, _, logits, matched = observed[name]
            _, _, final = measured_layer(z, residual, updated, gn, fn, epsilon)
            mentor = records["reference"][name].to(device) if group.startswith("code_") else None
            outcomes[name] = {
                "group": group,
                "student_rollout_tokens": records["student"][name]["token_ids"],
                "base_replay_argmax_matches_actual_rollout": matched,
                **physical_measure(logits, linear(final, head), mentor, settings),
            }
    probes = [row for row in outcomes.values() if row["group"] == "code_probe"]
    events = sum(row["events"] for row in probes)
    before = sum(row["baseline_margin_squared_error"] for row in probes)
    after = sum(row["edited_margin_squared_error"] for row in probes)
    relative = (before - after) / before if before > 0 else 0.0
    drift = {
        g: sum(row["kl_nats"] * row["positions"] for row in outcomes.values() if row["group"] == g + "_probe")
        / sum(row["positions"] for row in outcomes.values() if row["group"] == g + "_probe")
        for g in ("if", "math")
    }
    displacement = float((down.float() - updated.float()).square().sum(dtype=torch.float64))
    relative_weight = (displacement / float(down.float().square().sum(dtype=torch.float64))) ** 0.5
    gates = {
        "fitting_events": fit_events >= settings["minimum_probe_events"],
        "independent_margin_events": events >= settings["minimum_probe_events"],
        "independent_margin_error_reduction": relative >= settings["minimum_probe_margin_error_reduction"],
        "independent_if_drift": drift["if"] <= settings["maximum_noncode_kl_nats"],
        "independent_math_drift": drift["math"] <= settings["maximum_noncode_kl_nats"],
        "independent_math_entry": all(
            row["base_first_id"] == row["edited_first_id"]
            for row in outcomes.values()
            if row["group"] == "math_probe"
        ),
        "physical_relative_weight_displacement": 0
        < relative_weight
        <= settings["max_relative_down_weight_l2_displacement"],
    }
    result = {
        "lock_sha256": sha(LOCK),
        "capture_receipt_sha256": sha(RECEIPT),
        "calibration_input_tokens": sum(receipt["actual_input_tokens"].values()),
        "edited_tensor": key,
        "guard_rank": rank,
        "kernel_ridge": reg,
        "code_fit_margin_events": fit_events,
        "code_probe_margin_events": events,
        "probe_sum_squared_margin_error_before": before,
        "probe_sum_squared_margin_error_after": after,
        "relative_probe_margin_error_reduction": relative,
        "mean_independent_noncode_kl_nats": drift,
        "actual_bf16_weight_squared_displacement": displacement,
        "physical_displacement_relative_l2": relative_weight,
        "by_prompt": outcomes,
        "prefilter_components": gates,
        "feasible_for_diagnostic": all(gates.values()),
    }
    write_json(ENERGY, result)
    print(
        "physical early margin feasibility",
        gates,
        "probe events",
        events,
        "relative reduction",
        relative,
        flush=True,
    )
    if all(gates.values()):
        code, donor = sources(plan)
        branch.write_checkpoint(
            settings["candidate"],
            code,
            donor,
            {key: updated.cpu()},
            result,
            experiment=(PLAN, ARTIFACTS, ENERGY),
            calibration_input_tokens=result["calibration_input_tokens"],
            checkpoint_base=source,
        )


def probe_candidate(settings, device):
    import torch

    from drydistill.olmo_rope import olmo_layer_rope

    _, lock = verify_lock(settings)
    evidence = read_json(ENERGY)
    manifest_path = ARTIFACTS / settings["candidate"] / "fusion.json"
    verify(ENERGY, read_json(manifest_path)["branch_energy_sha256"])
    output = REPORTS / f"{STEM}_rollout_probe.json"
    if output.exists():
        verify(manifest_path, read_json(output)["candidate_manifest_sha256"])
        return
    with (ROOT / "probe.reserved").open("x", encoding="utf-8"):
        pass
    model = load_model(manifest_path.parent, device)
    used, observations = 0, {}
    with torch.inference_mode(), olmo_layer_rope(model):
        for row in lock["sequences"]:
            if row["group"] != "code_probe":
                continue
            result, count = rollout(model, row, lock["eos"])
            observations[row["id"]] = {
                "candidate_tokens": result["token_ids"],
                "baseline_tokens": evidence["by_prompt"][row["id"]]["student_rollout_tokens"],
            }
            used += count
    if used + evidence["calibration_input_tokens"] > settings["input_token_cap"]:
        raise ValueError("the total capture and amended independent rollouts exceeded the fixed ceiling")
    write_json(
        output,
        {
            "candidate_manifest_sha256": sha(manifest_path),
            "input_tokens_used": used,
            "total_synthetic_input_tokens": used + evidence["calibration_input_tokens"],
            "independent_rollouts": observations,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture", "export", "probe", "run", "report"))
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
    elif args.action == "probe":
        probe_candidate(settings, args.device)
    else:
        plan, _ = verify_lock(settings)
        evidence = read_json(ENERGY)
        verify(LOCK, evidence["lock_sha256"])
        if not evidence["feasible_for_diagnostic"]:
            raise ValueError("the frozen early margin feasibility did not pass")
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
                settings["code_reference"],
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                comparison=settings["student"],
                calibration_budget=settings["input_token_cap"],
            )


if __name__ == "__main__":
    main()
