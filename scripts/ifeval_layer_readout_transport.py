"""Fit a protected signed low-rank readout transport on synthetic code transcripts."""

import argparse
import gc
import math
from pathlib import Path

from drydistill.fusion_export import Weights
from drydistill.generation import prompt
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_layer_natural_entry as natural
from scripts.ifeval_format_calibration import anchored_ridge, audit_overlap
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_layer_readout_transport"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
RECEIPT = REPORTS / f"{STEM}_capture.json"
ENERGY = REPORTS / f"{STEM}_feasibility.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_readout_transport")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_readout_transport")
CAPTURE = ROOT / "shared_causal_states.pt"
HEAD = "lm_head.weight"


def effective_plan(settings):
    verify(natural.PLAN, settings["natural_plan_sha256"])
    previous_settings = read_json(natural.PLAN)
    plan, _, _ = natural.verify_feasibility(previous_settings)
    name = settings["natural_anchor"]
    if name != previous_settings["candidate"]:
        raise ValueError("the transport must start with the sealed natural-entry checkpoint")
    for path, field in (
        (natural.DECISION, "natural_decision_sha256"),
        (natural.FIT, "natural_fit_sha256"),
        (natural.ARTIFACTS / name / "fusion.json", "natural_manifest_sha256"),
        (natural.ROOT / "results/generation" / name / "diag.jsonl", "natural_coding_sha256"),
        (natural.ROOT / "ifeval" / name / "rows.jsonl", "natural_ifeval_sha256"),
    ):
        verify(path, settings[field])
    return {**plan, "candidates": [settings["candidate"]], "diagnostic_control": name}, plan[
        "diagnostic_control"
    ]


def verify_lock(settings):
    plan, attention = effective_plan(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(natural.LOCK, lock["natural_lock_sha256"])
    verify("configs/generation.json", lock["generation_config_sha256"])
    return plan, attention, lock


def freeze(settings):
    from tokenizers import Tokenizer

    plan, attention = effective_plan(settings)
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for name in (settings["natural_anchor"], attention, plan["whole_layer_reference"]):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / name, natural.ROOT / path / name)
        branch.bind_path(ARTIFACTS / name, natural.ARTIFACTS / name)
    if LOCK.exists():
        verify_lock(settings)
        return
    cfg = read_json(DIRECT_CONFIG)
    generation_path = Path("configs/generation.json")
    generation = read_json(generation_path)
    vocab = Path(cfg["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab, cfg["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab))
    samples = settings["samples"]
    overlap = audit_overlap(
        [{"format": row["prompt"], "plain": row["prompt"], "response": row["response"]} for row in samples],
        cfg,
    )
    query = [
        {"key": row["id"], "prompt": row["prompt"]} for row in samples if row["partition"].startswith("if_")
    ]
    _, chat = branch.pinned_runner().prompts(query, cfg["tokenizer"], cfg["generation"])
    chat_ids = {row["key"]: ids for row, ids, _ in chat}
    sequences = []
    for row in samples:
        prefix = chat_ids.get(row["id"])
        if prefix is None:
            text = row["prompt"]
            if row["partition"].startswith("math_"):
                text, _ = prompt({"task": "gsm_diag", "question": text}, generation)
            prefix = tokenizer.encode(text, add_special_tokens=False).ids
        tail = tokenizer.encode(row["response"], add_special_tokens=False).ids
        positions = list(range(len(prefix) - 1, len(prefix) + len(tail) - 1))
        if not row["partition"].startswith("code_"):
            positions = positions[: settings["guard_max_positions_per_prompt"]]
        sequences.append(
            {"id": row["id"], "partition": row["partition"], "ids": prefix + tail, "positions": positions}
        )
    tokens_per_model = sum(len(row["ids"]) for row in sequences)
    if 2 * tokens_per_model > settings["calibration_input_tokens_max"]:
        raise ValueError(f"the combined two-teacher token budget would be {2 * tokens_per_model}")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "natural_lock_sha256": sha(natural.LOCK),
            "generation_config_sha256": sha(generation_path),
            "tokens_per_model": tokens_per_model,
            "calibration_input_tokens": 2 * tokens_per_model,
            "protected_readout_rows": read_json(natural.FIT)["edited_ids"],
            "overlap": overlap,
            "sequences": sequences,
        },
    )
    print("frozen shared synthetic input tokens", 2 * tokens_per_model, flush=True)


def capture(settings, device):
    import torch
    from transformers import AutoModelForCausalLM

    from drydistill.olmo_rope import olmo_layer_rope
    from scripts.ifeval_anchor_layer_rope import ref_model

    plan, _, lock = verify_lock(settings)
    if RECEIPT.exists():
        verify(CAPTURE, read_json(RECEIPT)["capture_sha256"])
        return
    reservation = ROOT / "state_capture.reserved.json"
    with reservation.open("x", encoding="utf-8"):
        pass
    write_json(
        reservation, {"lock_sha256": sha(LOCK), "reserved_input_tokens": lock["calibration_input_tokens"]}
    )
    states = {}
    counts = {}
    paths = {"code": ref_model(plan["anchor"]), "student": natural.ARTIFACTS / settings["natural_anchor"]}
    for name, path in paths.items():
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
            device_map={"": device},
        ).eval()
        received, count = {}, 0
        with torch.inference_mode(), olmo_layer_rope(model):
            for sequence in lock["sequences"]:
                ids = torch.tensor([sequence["ids"]], device=device)
                hidden = model.model(ids, use_cache=False).last_hidden_state[0]
                received[sequence["id"]] = hidden[sequence["positions"]].cpu()
                count += ids.numel()
        states[name] = received
        counts[name] = count
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if sum(counts.values()) != lock["calibration_input_tokens"]:
        raise ValueError("actual model-input positions differ from the shared synthetic lock")
    temp = CAPTURE.with_suffix(".pending")
    torch.save(states, temp)
    temp.replace(CAPTURE)
    write_json(
        RECEIPT,
        {
            "lock_sha256": sha(LOCK),
            "capture_sha256": sha(CAPTURE),
            "calibration_input_tokens": sum(counts.values()),
            "input_tokens_by_model": counts,
            "forward_calls": sum(len(rows) for rows in states.values()),
        },
    )
    print("captured shared causal states", counts, flush=True)


def fit_transport(student, teacher, guards, rank, ridge, cutoff):
    import torch

    delta = teacher.double() - student.double()
    _, _, vh = torch.linalg.svd(delta, full_matrices=False)
    basis = vh[:rank].T
    coefficients, protected_rank, strength = anchored_ridge(
        student.double(), guards.double(), delta @ basis, ridge, cutoff
    )
    return basis, coefficients, protected_rank, strength


def fold_head(head, output_basis, coefficients, protected_rows, device):
    import torch

    basis, coef = output_basis.to(device), coefficients.to(device)
    result = torch.empty_like(head)
    for start in range(0, len(head), 4096):
        rows = head[start : start + 4096].to(device).double()
        result[start : start + len(rows)] = (rows + (rows @ basis) @ coef).bfloat16().cpu()
    result[protected_rows] = head[protected_rows]
    return result


def measure(inputs, teacher_inputs, weights, device):
    import torch

    teacher, baseline, candidate = weights
    metrics = []
    for start in range(0, len(inputs), 20):
        student_hidden = inputs[start : start + 20].to(device)
        code_hidden = teacher_inputs[start : start + 20].to(device)
        base = torch.nn.functional.linear(student_hidden, baseline).double()
        new = torch.nn.functional.linear(student_hidden, candidate).double()
        desired = torch.nn.functional.linear(code_hidden, teacher).double()
        p = torch.log_softmax(desired, dim=-1)
        q = torch.log_softmax(base, dim=-1)
        r = torch.log_softmax(new, dim=-1)
        metrics.append(
            torch.stack(
                (
                    (p.exp() * (p - q)).sum(dim=1),
                    (p.exp() * (p - r)).sum(dim=1),
                    (q.exp() * (q - r)).sum(dim=1),
                ),
                dim=1,
            ).cpu()
        )
    return torch.cat(metrics)


def evaluate(settings, device):
    import torch

    plan, _, lock = verify_lock(settings)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    if receipt["calibration_input_tokens"] != lock["calibration_input_tokens"]:
        raise ValueError("capture inputs differ from the fixed calibration budget")
    records = torch.load(CAPTURE, map_location="cpu", weights_only=True)
    code, if_donor = sources(plan)
    natural_model = Weights(natural.ARTIFACTS / settings["natural_anchor"])
    original = natural_model.tensor(HEAD, "cpu")
    train = [row["id"] for row in lock["sequences"] if row["partition"] == "code_fit"]
    guard = [row["id"] for row in lock["sequences"] if row["partition"] in ("if_fit", "math_fit")]

    def grab(who, ids):
        return torch.cat([records[who][key] for key in ids])

    targets = grab("code", train)
    active = grab("student", train)
    guarded = torch.cat([grab(who, guard) for who in ("student", "code")])
    with torch.inference_mode():
        basis, coefficients, rank, ridge = fit_transport(
            active,
            targets,
            guarded,
            settings["rank"],
            settings["relative_ridge"],
            settings["guard_relative_cutoff"],
        )
        protected_rows = lock["protected_readout_rows"]
        updated = fold_head(original, basis, coefficients, protected_rows, device)
        if not torch.equal(
            updated[protected_rows].view(torch.uint8), original[protected_rows].view(torch.uint8)
        ):
            raise ValueError("the natural-entry rows changed during folding")
        weights = (code.tensor(HEAD, device), original.to(device), updated.to(device))
        measurements = {}
        for partition in ("code_fit", "code_probe", "if_probe", "math_probe"):
            names = [row["id"] for row in lock["sequences"] if row["partition"] == partition]
            scores = measure(grab("student", names), grab("code", names), weights, device)
            means = scores.mean(dim=0)
            measurements[partition] = {
                "positions": len(scores),
                "baseline_code_teacher_kl": float(means[0]),
                "candidate_code_teacher_kl": float(means[1]),
                "candidate_vs_baseline_kl": float(means[2]),
                "by_prompt": {},
            }
            offset = 0
            for key in names:
                student = records["student"][key].to(device)
                count = len(student)
                base_head_logits = torch.nn.functional.linear(student[0], weights[1])
                new_head_logits = torch.nn.functional.linear(student[0], weights[2])
                means = scores[offset : offset + count].mean(dim=0)
                measurements[partition]["by_prompt"][key] = {
                    "positions": count,
                    "baseline_code_teacher_kl": float(means[0]),
                    "candidate_code_teacher_kl": float(means[1]),
                    "candidate_vs_baseline_kl": float(means[2]),
                    "original_first_token": int(base_head_logits.argmax()),
                    "candidate_first_token": int(new_head_logits.argmax()),
                }
                offset += count
    before = measurements["code_probe"]["baseline_code_teacher_kl"]
    after = measurements["code_probe"]["candidate_code_teacher_kl"]
    improvement = (before - after) / before if before > 0 else 0.0
    gates = {
        "heldout_code_kl_improvement": improvement >= settings["minimum_heldout_code_kl_reduction"],
        "heldout_instruction_drift": measurements["if_probe"]["candidate_vs_baseline_kl"]
        <= settings["maximum_heldout_if_kl"],
        "heldout_math_drift": measurements["math_probe"]["candidate_vs_baseline_kl"]
        <= settings["maximum_heldout_math_kl"],
        "heldout_math_first_token": all(
            row["original_first_token"] == row["candidate_first_token"]
            for row in measurements["math_probe"]["by_prompt"].values()
        ),
    }
    energy = 0.0
    for a, b in zip(original.split(4096), updated.split(4096), strict=True):
        energy += float((a.float() - b.float()).square().sum(dtype=torch.float64))
    states = guarded.double() @ coefficients.T
    report = {
        "lock_sha256": sha(LOCK),
        "capture_receipt_sha256": sha(RECEIPT),
        "calibration_input_tokens": receipt["calibration_input_tokens"],
        "rank": coefficients.shape[0],
        "guard_rank": rank,
        "ridge": ridge,
        "protected_natural_entry_rows": protected_rows,
        "guarded_float_state_shift_rms": float(states.square().mean().sqrt()),
        "actual_bf16_readout_squared_displacement": energy,
        "relative_heldout_code_kl_reduction": improvement,
        "measurements": measurements,
        "prefilter_components": gates,
        "feasible_for_diagnostic": all(gates.values()),
    }
    if ENERGY.exists() and read_json(ENERGY) != report:
        raise ValueError("the frozen transport feasibility changed")
    write_json(ENERGY, report)
    print("transport feasibility", gates, "heldout code KL", before, after, flush=True)
    if all(gates.values()):
        branch.write_checkpoint(
            settings["candidate"],
            code,
            if_donor,
            {HEAD: updated},
            report,
            experiment=(PLAN, ARTIFACTS, ENERGY),
            calibration_input_tokens=receipt["calibration_input_tokens"],
            checkpoint_base=natural_model,
        )


def audit(settings, evidence):
    import torch

    from scripts.ifeval_layer_gate_restore import verify_exact_checkpoint

    baseline = Weights(natural.ARTIFACTS / settings["natural_anchor"])
    candidate = Weights(ARTIFACTS / settings["candidate"])
    _, unchanged, count = verify_exact_checkpoint(candidate.path, baseline, candidate, {HEAD}, ENERGY)
    protected = evidence["protected_natural_entry_rows"]
    previous = baseline.tensor(HEAD, "cpu")
    updated = candidate.tensor(HEAD, "cpu")
    if not torch.equal(previous[protected].view(torch.uint8), updated[protected].view(torch.uint8)):
        raise ValueError("the saved readout changed one of the protected natural-entry rows")
    changed = 0
    energy = 0.0
    original_energy = 0.0
    for a, b in zip(previous.split(4096), updated.split(4096), strict=True):
        changed += int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
        energy += float((a.float() - b.float()).square().sum(dtype=torch.float64))
        original_energy += float(a.float().square().sum(dtype=torch.float64))
    if changed == 0 or energy != evidence["actual_bf16_readout_squared_displacement"]:
        raise ValueError("the saved readout differs from the measured BF16 displacement")
    write_json(
        REPORTS / f"{STEM}_tensor_audit.json",
        {
            "manifest_sha256": sha(candidate.path / "fusion.json"),
            "natural_entry_manifest_sha256": sha(baseline.path / "fusion.json"),
            "tensors_byte_equal_to_natural_entry_outside_readout": unchanged,
            "readout_bf16_coordinates": updated.numel(),
            "changed_readout_bf16_coordinates": changed,
            "readout_squared_displacement": energy,
            "relative_readout_l2_displacement": math.sqrt(energy / original_energy),
            "protected_readout_rows_byte_equal_to_natural_entry": protected,
            "parameters": count,
        },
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
        evaluate(settings, args.device)
    else:
        plan, attention, _ = verify_lock(settings)
        evidence = read_json(ENERGY)
        verify(LOCK, evidence["lock_sha256"])
        if not evidence["feasible_for_diagnostic"]:
            raise ValueError("the frozen exact BF16 held-back feasibility conditions did not pass")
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
                attention,
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                comparison=settings["natural_anchor"],
                calibration_budget=settings["calibration_input_tokens_max"],
            )
            audit(settings, evidence)
            compare_coding_mechanisms(
                settings["natural_anchor"], settings["candidate"], ROOT, REPORTS / f"{STEM}_mechanisms.json"
            )


if __name__ == "__main__":
    main()
