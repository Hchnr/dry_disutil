"""Transfer the full IF teacher's first natural branch into an attention graft."""

import argparse
import gc
from pathlib import Path

from drydistill.fusion_export import Weights
from drydistill.generation import prompt
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_rollout_margin as core
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_instruction_branch"
PLAN = Path(f"configs/{STEM}.json")
RUNNER = Path(f"scripts/{STEM}.py")
LOCK = REPORTS / f"{STEM}_lock.json"
RECEIPT = REPORTS / f"{STEM}_capture.json"
ENERGY = REPORTS / f"{STEM}_feasibility.json"
DECISION = REPORTS / f"{STEM}_decision.json"
PROBE = REPORTS / f"{STEM}_candidate_probe.json"
ROOT = Path("results/ifeval_fusion/instruction_branch")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_instruction_branch")
CAPTURE = ROOT / "first_branch_states.pt"


def effective_plan(cfg):
    verify(branch.PLAN, cfg["branch_plan_sha256"])
    plan = read_json(branch.PLAN)
    branch.verify_lock(plan)
    anchor, teacher = cfg["anchor"], cfg["teacher"]
    if anchor != plan["candidates"][0] or teacher != plan["donor"]:
        raise ValueError("frozen endpoints must be the IF-attention anchor and original IF teacher")
    for file, key in (
        (branch.DECISION, "branch_decision_sha256"),
        (branch.ARTIFACTS / anchor / "fusion.json", "anchor_manifest_sha256"),
        (branch.ROOT / "results/generation" / anchor / "diag.jsonl", "anchor_coding_sha256"),
        (branch.ROOT / "ifeval" / anchor / "rows.jsonl", "anchor_instruction_sha256"),
        (Path("data/models") / teacher / "source.json", "teacher_manifest_sha256"),
        (core.RUNNER, "shared_math_and_rollout_runner_sha256"),
    ):
        verify(file, cfg[key])
    return {**plan, "candidates": [cfg["candidate"]], "diagnostic_control": anchor}


def verify_lock(cfg):
    plan = effective_plan(cfg)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(RUNNER, lock["runner_sha256"])
    verify(branch.LOCK, lock["attention_branch_lock_sha256"])
    return plan, lock


def freeze(cfg):
    from tokenizers import Tokenizer

    plan = effective_plan(cfg)
    for folder in ("data", "configs"):
        branch.bind_path(ROOT / folder, Path(folder))
    for ref in (cfg["anchor"], plan["whole_layer_reference"]):
        for folder in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / folder / ref, branch.ROOT / folder / ref)
        branch.bind_path(ARTIFACTS / ref, branch.ARTIFACTS / ref)
    if LOCK.exists():
        verify_lock(cfg)
        return
    direct = read_json(DIRECT_CONFIG)
    gen_path = Path("configs/generation.json")
    gen = read_json(gen_path)
    vocab = Path(direct["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab, direct["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab))
    samples = cfg["samples"]
    overlap = audit_overlap(
        [{"format": row["prompt"], "plain": row["prompt"], "response": ""} for row in samples], direct
    )
    queries = [
        {"key": row["id"], "prompt": row["prompt"]} for row in samples if row["group"].startswith("if_")
    ]
    _, chat = branch.pinned_runner().prompts(queries, direct["tokenizer"], direct["generation"])
    rendered = {row["key"]: ids for row, ids, _ in chat}
    rows = []
    for sample in samples:
        group = sample["group"]
        ids = rendered.get(sample["id"])
        if ids is None:
            text = sample["prompt"]
            if group.startswith("math_"):
                text, _ = prompt({"task": "gsm_diag", "question": text}, gen)
            ids = tokenizer.encode(text, add_special_tokens=False).ids
        steps = cfg["instruction_steps"] if group.startswith("if_") else cfg["guard_steps"]
        rows.append({"id": sample["id"], "group": group, "ids": ids, "steps": steps})
    bounds = {
        name: sum(len(row["ids"]) + row["steps"] - 1 for row in rows if row["group"].startswith(group))
        for name, group in (("anchor", ""), ("teacher", "if_"), ("candidate_probe", "if_probe"))
    }
    if len({row["id"] for row in rows}) != len(rows) or sum(bounds.values()) > cfg["input_token_cap"]:
        raise ValueError(f"unique sample or total capture reservation violated: {bounds}")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "runner_sha256": sha(RUNNER),
            "attention_branch_lock_sha256": sha(branch.LOCK),
            "generation_config_sha256": sha(gen_path),
            "input_tokens_at_most": bounds,
            "eos": gen["stops"],
            "overlap": overlap,
            "rows": rows,
        },
    )
    print("frozen token ceilings", bounds, flush=True)


def capture(cfg, device):
    import torch

    from drydistill.olmo_rope import olmo_layer_rope

    _, lock = verify_lock(cfg)
    if RECEIPT.exists():
        prior = read_json(RECEIPT)
        verify(LOCK, prior["lock_sha256"])
        verify(CAPTURE, prior["capture_sha256"])
        return
    with (ROOT / "capture.reserved").open("x", encoding="utf-8"):
        pass
    student, teacher, used = {}, {}, {"anchor": 0, "teacher": 0}
    model = core.load_model(branch.ARTIFACTS / cfg["anchor"], device)
    mlp = model.model.layers[-1].mlp
    snapshot = {}

    def remember_residual(_module, args):
        snapshot["residual"] = args[0].detach()

    def remember_gated_product(_module, args):
        snapshot["product"] = args[0].detach()

    with (
        mlp.register_forward_pre_hook(remember_residual),
        mlp.down_proj.register_forward_pre_hook(remember_gated_product),
        torch.inference_mode(),
        olmo_layer_rope(model),
    ):
        for row in lock["rows"]:
            student[row["id"]], count = core.rollout(model, row, lock["eos"], snapshot=snapshot)
            used["anchor"] += count
    del model, mlp
    gc.collect()
    torch.cuda.empty_cache()
    model = core.load_model(Path("data/models") / cfg["teacher"], device)
    with torch.inference_mode(), olmo_layer_rope(model):
        for row in lock["rows"]:
            if row["group"].startswith("if_"):
                teacher[row["id"]], count = core.rollout(model, row, lock["eos"])
                used["teacher"] += count
    if any(n > lock["input_tokens_at_most"][role] for role, n in used.items()):
        raise ValueError("natural rollout exceeded its locked input budget")
    pending = CAPTURE.with_suffix(".pending")
    torch.save({"anchor": student, "teacher": teacher}, pending)
    pending.replace(CAPTURE)
    write_json(
        RECEIPT, {"lock_sha256": sha(LOCK), "capture_sha256": sha(CAPTURE), "actual_input_tokens": used}
    )
    print("captured genuine greedy continuations", used, flush=True)


def first_branch(anchor, teacher, minimum):
    for position, (base, donor) in enumerate(zip(anchor["token_ids"], teacher["token_ids"])):
        if base == donor:
            continue
        teacher_margin = float(teacher["logits"][position, donor]) - float(teacher["logits"][position, base])
        anchor_margin = float(anchor["logits"][position, donor]) - float(anchor["logits"][position, base])
        return {
            "position": position,
            "teacher_token": donor,
            "anchor_token": base,
            "teacher_margin": teacher_margin,
            "actual_anchor_margin": anchor_margin,
            "qualifies": teacher_margin >= minimum and anchor_margin <= -minimum,
        }
    return None


def export(cfg, device):
    import torch
    from torch.nn.functional import linear

    plan, lock = verify_lock(cfg)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    records = torch.load(CAPTURE, weights_only=True, map_location="cpu")
    anchor = Weights(branch.ARTIFACTS / cfg["anchor"])
    name = f"model.layers.{anchor.cfg['num_hidden_layers'] - 1}"
    key = f"{name}.mlp.down_proj.weight"
    down, gn, fn, head = [
        anchor.tensor(value, device)
        for value in (key, f"{name}.post_feedforward_layernorm.weight", "model.norm.weight", "lm_head.weight")
    ]
    eps = anchor.cfg["rms_norm_eps"]
    activations, details = {}, {}
    products, directions, targets, guards = [], [], [], []
    with torch.inference_mode():
        for row in lock["rows"]:
            tag, group = row["id"], row["group"]
            student = records["anchor"][tag]
            product = student["states"]["product"].to(device)
            residual = student["states"]["residual"].to(device)
            raw, last, hidden = core.measured_layer(product, residual, down, gn, fn, eps)
            logits = linear(hidden, head)
            replay_matches = int((logits.argmax(1) == student["logits"].to(device).argmax(1)).sum())
            activations[tag] = (product, residual, logits)
            detail = {
                "group": group,
                "positions": len(product),
                "anchor_replay_argmax_matches": replay_matches,
            }
            details[tag] = detail
            if group in ("code_fit", "math_fit"):
                guards.append(product)
            if group.startswith("if_"):
                donor = records["teacher"][tag]
                event = first_branch(student, donor, cfg["winner_min_logit_margin"])
                detail.update(
                    anchor_tokens=student["token_ids"], teacher_tokens=donor["token_ids"], branch=event
                )
                if event is None or not event["qualifies"]:
                    continue
                pos, win, lose = (event[k] for k in ("position", "teacher_token", "anchor_token"))
                start = float(logits[pos, win]) - float(logits[pos, lose])
                requested = min(
                    cfg["maximum_individual_requested_shift"],
                    max(0.0, cfg["minimum_desired_teacher_margin"] - start),
                )
                event.update(anchor_replay_margin=start, requested_shift=requested)
                if group == "if_fit":
                    word_direction = head[win : win + 1].float() - head[lose : lose + 1].float()
                    direction = core.rms_backward(
                        raw[pos : pos + 1],
                        gn,
                        core.rms_backward(last[pos : pos + 1], fn, word_direction, eps),
                        eps,
                    )
                    directions.append(direction)
                    products.append(product[pos : pos + 1])
                    targets.append(requested)
        after, ridge, guard_rank = down, None, 0
        if targets:
            update, ridge, guard_rank = core.fit_edit(
                torch.cat(products),
                torch.cat(guards),
                torch.cat(directions),
                torch.tensor(targets, device=device),
                cfg["ridge_relative_to_kernel_diagonal"],
                cfg["guard_singular_relative_cutoff"],
            )
            after = (down.double() + update).bfloat16()
        for tag, (product, residual, logits) in activations.items():
            _, _, state = core.measured_layer(product, residual, after, gn, fn, eps)
            new = linear(state, head)
            detail = details[tag]
            detail.update(core.physical_measure(logits, new, None, cfg))
            event = detail.get("branch")
            if event and event["qualifies"]:
                pos, win, lose = (event[k] for k in ("position", "teacher_token", "anchor_token"))
                observed = float(new[pos, win]) - float(new[pos, lose])
                delta = observed - event["anchor_replay_margin"]
                event.update(
                    physical_bf16_margin=observed,
                    observed_shift=delta,
                    teacher_top1_after_replay=int(new[pos].argmax()) == win,
                )
    probes = [
        d["branch"]
        for d in details.values()
        if d["group"] == "if_probe" and d["branch"] and d["branch"]["qualifies"]
    ]
    baseline = sum(e["requested_shift"] ** 2 for e in probes)
    measured = sum((e["requested_shift"] - e["observed_shift"]) ** 2 for e in probes)
    reduction = (baseline - measured) / baseline if baseline else 0.0
    drift = {}
    for group in ("code_probe", "math_probe"):
        rows = [d for d in details.values() if d["group"] == group]
        drift[group] = sum(d["kl_nats"] * d["positions"] for d in rows) / sum(d["positions"] for d in rows)
    displacement = float((after.float() - down.float()).square().sum(dtype=torch.float64))
    relative = (displacement / float(down.float().square().sum(dtype=torch.float64))) ** 0.5
    gates = {
        "fit_natural_branches": len(targets) >= cfg["minimum_fit_raw_branches"],
        "heldback_natural_branches": len(probes) >= cfg["minimum_probe_raw_branches"],
        "heldback_improving_branches": sum(e["observed_shift"] > 0 for e in probes)
        >= cfg["minimum_improving_heldback_branches"],
        "heldback_branch_error_reduction": reduction >= cfg["minimum_relative_margin_error_reduction"],
        "heldback_code_and_math_kl": all(x <= cfg["maximum_noninstruction_kl_nats"] for x in drift.values()),
        "heldback_code_and_math_entry": all(
            d["base_first_id"] == d["edited_first_id"] for d in details.values() if d["group"] in drift
        ),
        "physical_relative_l2": 0 < relative <= cfg["max_relative_down_weight_l2_displacement"],
    }
    result = {
        "lock_sha256": sha(LOCK),
        "capture_receipt_sha256": sha(RECEIPT),
        "calibration_input_tokens": sum(receipt["actual_input_tokens"].values()),
        "edited_tensor": key,
        "guard_rank": guard_rank,
        "kernel_ridge": ridge,
        "fit_natural_branches": len(targets),
        "independent_natural_branches": len(probes),
        "heldback_branch_squared_error_baseline": baseline,
        "heldback_branch_squared_error_measured": measured,
        "heldback_branch_relative_error_reduction": reduction,
        "independent_noninstruction_kl": drift,
        "physical_weight_squared_displacement": displacement,
        "physical_relative_weight_l2": relative,
        "details": details,
        "prefilter_components": gates,
        "feasible_for_diagnostic": all(gates.values()),
    }
    if ENERGY.exists() and read_json(ENERGY) != result:
        raise ValueError("the frozen BF16 prefilter changed on a repeated export")
    write_json(ENERGY, result)
    print("instruction branch feasibility", gates, "probe reduction", reduction, flush=True)
    if result["feasible_for_diagnostic"]:
        code, teacher = sources(plan)
        branch.write_checkpoint(
            cfg["candidate"],
            code,
            teacher,
            {key: after.cpu()},
            result,
            experiment=(PLAN, ARTIFACTS, ENERGY),
            calibration_input_tokens=result["calibration_input_tokens"],
            checkpoint_base=anchor,
        )


def audit_probe(cfg, device):
    import torch

    from drydistill.olmo_rope import olmo_layer_rope
    from scripts.ifeval_layer_gate_restore import verify_exact_checkpoint

    _, lock = verify_lock(cfg)
    result = read_json(ENERGY)
    verify(LOCK, result["lock_sha256"])
    path = ARTIFACTS / cfg["candidate"]
    anchor = Weights(branch.ARTIFACTS / cfg["anchor"])
    actual = Weights(path)
    _, retained, count = verify_exact_checkpoint(path, anchor, actual, {result["edited_tensor"]}, ENERGY)
    if PROBE.exists():
        verify(path / "fusion.json", read_json(PROBE)["candidate_manifest_sha256"])
        return
    with (ROOT / "probe.reserved").open("x", encoding="utf-8"):
        pass
    model = core.load_model(path, device)
    observations, total = {}, 0
    with torch.inference_mode(), olmo_layer_rope(model):
        for row in lock["rows"]:
            if row["group"] == "if_probe":
                observed, seen = core.rollout(model, row, lock["eos"])
                details = result["details"][row["id"]]
                observations[row["id"]] = {
                    "candidate_tokens": observed["token_ids"],
                    "anchor_tokens": details["anchor_tokens"],
                    "teacher_tokens": details["teacher_tokens"],
                }
                total += seen
    if total > lock["input_tokens_at_most"]["candidate_probe"]:
        raise ValueError("candidate independent rollout exceeded its locked count")
    write_json(
        PROBE,
        {
            "candidate_manifest_sha256": sha(path / "fusion.json"),
            "unchanged_tensors_bytewise": retained,
            "parameters": count,
            "candidate_probe_input_tokens": total,
            "total_synthetic_input_tokens": total + result["calibration_input_tokens"],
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
    cfg = read_json(PLAN)
    if args.action == "freeze":
        freeze(cfg)
    elif args.action == "capture":
        capture(cfg, args.device)
    elif args.action == "export":
        export(cfg, args.device)
    elif args.action == "probe":
        audit_probe(cfg, args.device)
    else:
        plan, _ = verify_lock(cfg)
        evidence = read_json(ENERGY)
        verify(LOCK, evidence["lock_sha256"])
        if not evidence["feasible_for_diagnostic"]:
            raise ValueError("the fixed IF branch feasibility did not pass")
        if args.action == "run":
            branch.run_verified(
                plan,
                cfg["candidate"],
                args.device,
                args.cohort,
                experiment=(PLAN, ENERGY, ARTIFACTS, ROOT, DECISION),
            )
        else:
            from scripts.report_ifeval_layer_intermediate import report

            report(
                plan,
                cfg["candidate"],
                cfg["anchor"],
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                calibration_budget=cfg["input_token_cap"],
            )


if __name__ == "__main__":
    main()
