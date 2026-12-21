"""Write verified Code and Math token corrections into their existing output rows."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from scripts import audit_olmo31_math_code_branch_rescue as math
from scripts import audit_olmo31_math_rescue_native_states as math_native
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import fit_olmo31_native_branch_map as previous
from scripts.fit_olmo31_sparse_branch_repair import energy, equal_energy_control, project
from scripts.ifeval_run import sha, verify, write_json

REPORT = trial.REPORT / "joint_teacher_target_rows"
WORK = trial.WORK / "joint_teacher_target_rows"
LOCK, CAPTURE, SUMMARY, RECEIPT = (REPORT / name for name in
                                  ("protocol.json", "capture.json", "fit.json", "checkpoints.json"))
read = trial.previous.read


def freeze():
    if LOCK.exists():
        return checked()
    trial.checked()
    trial.freeze_split("blind")
    paths = (
        Path(__file__), Path(__file__).with_name("eval_olmo31_joint_teacher_target_rows.py"),
        Path(previous.__file__), Path(math.__file__), Path(math_native.__file__),
        trial.LOCK, trial.split_lock("blind"), previous.CAPTURE, previous.LOCK,
        math.LOCK, math.RESCUES, math_native.LOCK, math_native.OUT, trial.old_guard.LOCK, trial.old_guard.PROBE,
    )
    protocol = {
        "files": {str(state): sha(state) for state in paths},
        "selected": "All four verified Code-supported native first forks from the frozen physical prior; "
                    "all three Math-supported forks from the independently verified native trace. "
                    "Neither previously failed alternative-token trajectories nor development outcomes enter the fit.",
        "fit": {"target_margin": 0.125, "ridge": 0.002, "max_row_fraction": 0.015,
                "math_guard_nll": 0.005, "code_guard_nll": 0.005, "guard_top1": 0.98,
                "max_row_energy_relative_error": 0.05, "exact_target_rows_required": 4,
                "math_target_minimum": 2, "min_nonzero_targets": 5},
        "mechanism": "Keep all non-target output rows bitwise unchanged. For each selected target, fit an "
                     "increase at its own native states and zero change at the other teacher branch states. "
                     "Apply the previously frozen math and code activation nullspace and a per-row norm cap.",
        "sham": "The same token rows, independent projected directions and matched BF16 row displacement.",
        "code_holdout": "Use all 96 untouched, disjoint APPS items once. Report paired intervals against "
                        "anchor, sham, Code and Math. Reselect the strongest single teacher within each "
                        "bootstrap resampling; no candidate selection after outcomes.",
        "formal_followup": "Require positive net executed items versus fusion, sham and the point-best single "
                           "teacher before wider benchmark evaluation; this alone does not establish successful fusion.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, protocol)
    return protocol


def checked():
    plan = read(LOCK)
    for filename, checksum in plan["files"].items():
        verify(Path(filename), checksum)
    return plan


def sources():
    original = read(previous.CAPTURE)
    verify(previous.LOCK, original["protocol_sha256"])
    code = [source for source in original["sources"] if source["family"] == "code"]
    if sum(len(source["rows"]) for source in code) != 4:
        raise ValueError("Expected the four independently verified native Code branches")
    native = read(math_native.OUT)
    verify(math_native.LOCK, native["protocol_sha256"])
    if native["original_rows_exact"] != 192 or len(native["records"]) != 3:
        raise ValueError("Math teacher support does not reproduce the original tape")
    rows = [
        {"id": row["id"], "target": row["archived_code_token"], "old_top": row["archived_fusion_token"],
         "hidden_key": f"{row['id']}.hidden", "logits_key": f"{row['id']}.logits"}
        for row in native["records"]
    ]
    return code + [previous.capture_record(math_native.OUT, Path(native["state_path"]),
                                            native["state_sha256"], rows, "math")]


def row_fit(hidden, original_logits, targets, guard, margin, ridge):
    """Solve all target increments together in the protected original-state Gram matrix."""
    projected = project(hidden.float(), guard)
    selected = targets.unique(sorted=True)
    mapping = targets[:, None] == selected[None, :]
    row = torch.arange(len(targets), device=targets.device)
    logits = original_logits.float()
    boost = logits.max(dim=1).values - logits[row, targets] + margin
    wanted = mapping * boost[:, None]
    gram = projected @ projected.T
    typical = gram.diag().mean()
    if typical <= 0 or not torch.isfinite(typical):
        raise ValueError("None of the native branch states survived protection")
    system = gram + ridge * typical * torch.eye(len(projected), device=projected.device)
    update = torch.linalg.solve(system, wanted).T @ projected
    return selected, update, boost


@torch.inference_mode()
def fit(device):
    protocol, plan = checked(), trial.checked()
    if SUMMARY.exists():
        raise FileExistsError(SUMMARY)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    payload = sources()
    write_json(CAPTURE, {"protocol_sha256": sha(LOCK), "sources": payload})
    hidden, recorded, branches = previous.features(payload, plan, device)
    targets = torch.tensor([row["target"] for row in branches], device=device)
    code = torch.tensor([row["family"] == "code" for row in branches], device=device)
    rules = protocol["fit"]
    spec = trial.spec(plan, "fusion")
    filename = Path(spec["path"]) / "model.safetensors"
    verify(filename, spec["shards"][filename.name])
    with safe_open(filename, framework="pt", device="cpu") as handle:
        original = handle.get_tensor(previous.prior.HEAD).to(device)
        if not torch.equal(previous.restore_logits(hidden, original, plan["batch"]), recorded):
            raise ValueError("Could not reconstitute the original native BF16 logits")
        guard, shadow = previous.guarded_states(plan, device)
        ids, delta, bump = row_fit(hidden, recorded, targets, guard, rules["target_margin"], rules["ridge"])
        anchor = original[ids]
        limit = rules["max_row_fraction"] * anchor.float().norm(dim=1)
        scale = (limit / delta.norm(dim=1).clamp_min(1e-20)).clamp_max(1)[:, None]
        target_rows = (anchor.float() + delta * scale).to(anchor.dtype)
        random_rows = equal_energy_control(anchor, target_rows, guard)
        changed = {"transport": target_rows, "control": random_rows}
        variants = {name: original.clone() for name in changed}
        for name, matrix in variants.items():
            matrix[ids] = changed[name]
        error = float((energy(target_rows.float() - anchor.float()) - energy(random_rows.float() - anchor.float()))
                      .abs().sum() / energy(target_rows.float() - anchor.float()).sum().clamp_min(1e-30))
        stats = {role: previous.joint_checks(original, current, hidden, targets, shadow, plan["batch"])
                 for role, current in variants.items()}
        fitted = torch.tensor(stats["transport"]["first_top1_tokens"], device=device) == targets
        code_pass, math_pass = int((fitted & code).sum()), int((fitted & ~code).sum())
        passed = (
            code_pass >= rules["exact_target_rows_required"] and math_pass >= rules["math_target_minimum"]
            and int((target_rows != anchor).any(dim=1).sum()) >= rules["min_nonzero_targets"]
            and error <= rules["max_row_energy_relative_error"]
            and all(
                s[domain]["candidate_nll"] - s[domain]["anchor_nll"] <= rules[f"{domain}_guard_nll"]
                and s[domain]["candidate_teacher_top1"] >= rules["guard_top1"] * s[domain]["positions"]
                for s in stats.values() for domain in ("math", "code")
            )
        )
        summary = {
            "protocol_sha256": sha(LOCK), "capture_sha256": sha(CAPTURE), "passed": passed,
            "verified_original_bf16_values": recorded.numel(), "guard_rank": len(guard),
            "vocab_rows": ids.tolist(), "planned_logit_increments": bump.tolist(),
            "target_latest_code_top1": code_pass, "target_latest_math_top1": math_pass,
            "control_relative_row_energy_error": error, "variants": stats,
        }
        write_json(SUMMARY, summary)
        print(summary, flush=True)
        if passed:
            with patch.object(previous, "WORK", WORK):
                models = previous.save_artifacts(spec, filename, variants, handle)
            write_json(RECEIPT, {"protocol_sha256": sha(LOCK), "fit_sha256": sha(SUMMARY), "models": models,
                                 "physical_output_rows": ids.tolist(), "parameters": trial.PARAMETERS,
                                 "unchanged_tensors_verified": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    stages.add_parser("fit").add_argument("device")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        fit(args.device)
