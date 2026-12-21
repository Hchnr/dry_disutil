"""Fold a low-rank branch map from exact native states into a full-size fusion."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F

from scripts import audit_olmo31_composed_fork_native_states as alternatives
from scripts import audit_olmo31_fusion_branch_transport_native_state as audit
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import eval_olmo31_fusion_branch_transport_extension as extension
from scripts import fit_olmo31_fusion_branch_transport as prior
from scripts.fit_olmo31_sparse_branch_repair import project
from scripts.ifeval_run import sha, verify, write_json
from scripts.query_layered_frontier import write_student

REPORT = trial.REPORT / "native_branch_map"
WORK = trial.WORK / "native_branch_map"
LOCK, CAPTURE, SUMMARY, RECEIPT = (REPORT / name for name in
                                  ("protocol.json", "input_capture.json", "fit.json", "checkpoints.json"))
read = trial.previous.read


def freeze():
    if LOCK.exists():
        return checked()
    plan = trial.checked()
    sources = [
        Path(__file__), Path(__file__).with_name("eval_olmo31_native_branch_map.py"),
        trial.LOCK, audit.LOCK, alternatives.LOCK, prior.FIT_LOCK, extension.LOCK,
        *(audit.REPORT / f"{split}.json" for split in audit.SPLITS),
        trial.split_lock("seed"), trial.split_lock("fit"), trial.split_lock("dev"),
        Path(plan["cohort_sources"]["blind"]), trial.old_guard.LOCK, trial.old_guard.PROBE,
    ]
    protocol = {
        "files": {str(path): sha(path) for path in sources}, "output_tensor": prior.HEAD,
        "planned": {
            "causal_teacher_minimum": 3, "all_native_first_states_minimum": 5,
            "extension": "Use every strictly rescued Code-only teacher branch in the second 192 fitting cases "
                         "as frozen in the independent extension. Do not admit any held-out item.",
            "alternative": "The two previously rescued Code-and-fusion failure cases from the registered "
                           "training probe. The native state is captured before forcing the successful alternative.",
            "rivals": 4, "margin": 0.1875, "input_ridge": 0.03, "output_ridge": 0.05,
            "max_relative_hidden": 0.04, "max_relative_vocab_row": 0.015,
            "teacher_weight": 1.0, "alternative_weight": 0.65,
            "guard": "Orthogonally project away the old math and code fit states. Gate both arms on separately "
                     "archived math and code shadow states using original top1 and gold NLL.",
            "guard_nll_allowance": 0.005, "guard_top1_fraction": 0.98,
            "minimum_first_top1_fraction": 0.5, "max_energy_ratio_error": 0.05,
            "control": "Rotate thin right singular directions within the protection complement, preserving "
                       "the complete first-state Gram matrix. Match per-row BF16 displacement by scalar bisection.",
            "development": "Require at least two additional net passes vs fusion and at least one vs control "
                           "on the frozen 64-case dev split before the blind split. Do not select a different "
                           "dose or formulation after dev.",
            "blind": "Use frozen independent 96 questions. The result is exploratory for code, and release "
                     "requires the original paired math, code, and general benchmarks.",
        },
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, protocol)
    return protocol


def checked():
    protocol = read(LOCK)
    for filename, digest in protocol["files"].items():
        verify(Path(filename), digest)
    return protocol


def capture_record(path, state_path, state_hash, rows, family):
    verify(state_path, state_hash)
    return {"path": str(path), "sha256": sha(path), "states": str(state_path), "states_sha256": state_hash,
            "rows": rows, "family": family}


def old_records():
    sources = []
    for split in audit.SPLITS:
        path = audit.REPORT / f"{split}.json"
        receipt = read(path)
        verify(audit.LOCK, receipt["audit_protocol_sha256"])
        verify(trial.LOCK, receipt["trial_protocol_sha256"])
        if not receipt["original_order_exact"] or any(receipt["mismatches"].values()):
            raise ValueError("Original native trajectories did not all reproduce")
        rows = []
        for row in receipt["recorded"]:
            key = row["id"]
            if not row["native_trajectory_exact"] or row["rebatch_bf16_logit_exact_count"] != 100278:
                raise ValueError("Saved branch state cannot reproduce the original full logits")
            rows.append({"id": key, "target": row["archived_code_token"], "old_top": row["archived_fusion_token"],
                         "hidden_key": f"{key}.native_hidden", "logits_key": f"{key}.native_logits"})
        sources.append(capture_record(path, Path(receipt["head_states"]), receipt["head_states_sha256"], rows, "code"))
    path = alternatives.EVIDENCE
    receipt = read(path)
    verify(alternatives.LOCK, receipt["protocol_sha256"])
    verify(trial.log_path("seed", "fusion"), receipt["source_sha256"])
    if receipt["rows_exact"] != 96:
        raise ValueError("Alternative states must come from the original complete native seed trace")
    rows = [
        {"id": row["id"], "target": row["archived_code_token"], "old_top": row["archived_fusion_token"],
         "hidden_key": f"{row['id']}.hidden", "logits_key": f"{row['id']}.logits"}
        for row in receipt["records"]
    ]
    sources.append(capture_record(path, Path(receipt["states"]), receipt["states_sha256"], rows, "alternative"))
    return sources


def extension_records():
    plan = extension.freeze()
    receipt = read(extension.SUPPORT)
    verify(extension.LOCK, receipt["protocol_sha256"])
    for role in extension.ROLES:
        verify(extension.log_path(role), receipt["raw_sha256"][role])
        extension.results(plan, role)
    selected = []
    for row in receipt["rows"]:
        if not row["strict_supported"]:
            continue
        if (not row["native_original_full_exact"] or not row["forced_own_exact"]
            or row["forced_own_verdict"] == "pass" or row["forced_code_verdict"] != "pass"
            or row["forced_prefix_only_verdict"] == "pass" or row["id"] not in plan["ids"]):
            raise ValueError("Extension support did not satisfy its registered execution conditions")
        key = row["feature_key"]
        selected.append({"id": row["id"], "target": row["code_token"], "old_top": row["fusion_token"],
                         "hidden_key": f"{key}.hidden", "logits_key": f"{key}.logits"})
    if len(selected) != receipt["strict_support"]:
        raise ValueError("Extension support count changed")
    if selected:
        return [capture_record(extension.SUPPORT, Path(receipt["support_tensors"]),
                               receipt["support_tensors_sha256"], selected, "code")]
    return []


def guarded_states(plan, device):
    science = read(trial.old_guard.LOCK)
    path = trial.old_guard.WORK / "fixed_masked_features.pt"
    proof = read(trial.old_guard.PROBE)
    verify(trial.old_guard.LOCK, proof["protocol_sha256"])
    verify(path, proof["captures"]["fixed_masked"])
    if science["models"]["fixed_masked"]["shards"] != plan["models"]["fusion"]["shards"]:
        raise ValueError("Protected states belong to a different full-size fusion")
    data = torch.load(path, map_location="cpu", weights_only=True)
    verify(trial.old_guard.LOCK, data["protocol_sha256"])
    fit, shadow = [], {}
    for domain in ("math", "code"):
        fit.append(trial.old_guard.stack(data, science["cases"], domain, "fit", "states").to(device).float())
        shadow[domain] = (
            trial.old_guard.stack(data, science["cases"], domain, "shadow", "states").to(device),
            trial.old_guard.stack(data, science["cases"], domain, "shadow", "targets").to(device),
        )
    _, spectrum, directions = torch.linalg.svd(F.normalize(torch.cat(fit), dim=1), full_matrices=False)
    return directions[spectrum > spectrum[0] * 1e-5], shadow


def restore_logits(states, head, batch):
    last = len(states) % batch
    padded = F.pad(states, (0, 0, 0, batch - last)) if last else states
    return torch.cat([F.linear(part, head) for part in padded.split(batch)])[:len(states)]


def projected_factors(hidden, logits, targets, weights, head, guard, rules):
    """Solve local desired hidden corrections, then transport them across native states."""
    ordering = logits.float().topk(rules["rivals"] + 1, dim=1).indices
    rivals = torch.stack([order[order != target][:rules["rivals"]]
                          for order, target in zip(ordering, targets, strict=True)])
    rows = torch.arange(len(targets), device=head.device)
    wants = (logits.float()[rows[:, None], rivals] - logits.float()[rows, targets][:, None] + rules["margin"]).clamp_min(0)
    gradient = head[targets].float()[:, None] - head[rivals].float()
    active = gradient * (wants > 0)[..., None]
    gram = active @ active.transpose(1, 2)
    scale = gradient.square().sum(-1).mean(-1).clamp_min(1e-12)
    identity = torch.eye(gram.shape[-1], device=head.device)
    coefficients = torch.linalg.solve(gram + rules["output_ridge"] * scale[:, None, None] * identity, wants[..., None])
    wanted = (coefficients.transpose(1, 2) @ active).squeeze(1)
    relative = wanted.norm(dim=1) / hidden.float().norm(dim=1)
    wanted *= (rules["max_relative_hidden"] / relative.clamp_min(1e-20)).clamp_max(1)[:, None]
    design = project(F.normalize(hidden.float(), dim=1), guard) * weights[:, None]
    scores = design @ design.T
    regularization = rules["input_ridge"] * scores.diag().mean()
    responses = wanted / hidden.float().norm(dim=1, keepdim=True) * weights[:, None]
    output = torch.linalg.solve(scores + regularization * torch.eye(len(hidden), device=head.device), responses)
    return output, design


def randomized_design(design, guard):
    u, s, _ = torch.linalg.svd(design, full_matrices=False)
    generator = torch.Generator().manual_seed(20261219)
    standard = torch.randn(design.shape, generator=generator).to(design.device)
    q, _ = torch.linalg.qr(project(standard, guard).T, mode="reduced")
    return (u * s) @ q.T


def fold_arms(head, output, design, sham, max_relative):
    """Apply the same row cap and match each realized BF16 row displacement."""
    arms = {"transport": torch.empty_like(head), "control": torch.empty_like(head)}
    total, squared_error = 0.0, 0.0
    for part in range(0, len(head), 2048):
        original = head[part:part + 2048]
        before = original.float()
        codes = before @ output.T
        main, control = codes @ design, codes @ sham
        limit = max_relative * before.norm(dim=1)
        scale = (limit / main.norm(dim=1).clamp_min(1e-20)).clamp_max(1)[:, None]
        candidate = (before + main * scale).to(head.dtype)
        target = (candidate.float() - before).square().sum(dim=1, keepdim=True)
        direction = F.normalize(control, dim=1)
        low, high = torch.zeros_like(target), 2 * target.sqrt()
        best, error = original.clone(), target.clone()
        for _ in range(13):
            mid = (low + high) / 2
            proposal = (before + mid * direction).to(head.dtype)
            realized = (proposal.float() - before).square().sum(dim=1, keepdim=True)
            gap = (realized - target).abs()
            best = torch.where(gap < error, proposal, best)
            error = torch.minimum(gap, error)
            small = realized < target
            low, high = torch.where(small, mid, low), torch.where(small, high, mid)
        arms["transport"][part:part + len(original)] = candidate
        arms["control"][part:part + len(original)] = best
        total += float(target.sum(dtype=torch.float64))
        squared_error += float(error.sum(dtype=torch.float64))
    return arms, squared_error / max(total, 1e-30)


def save_artifacts(spec, weights, selected, handle):
    parent = Path(spec["path"])
    state = {name: handle.get_tensor(name) for name in handle.keys()}
    if sum(tensor.numel() for tensor in state.values()) != trial.PARAMETERS:
        raise ValueError("Not a full-size fusion")
    results = {}
    for role, weight in selected.items():
        state[prior.HEAD] = weight.cpu()
        path = WORK / role
        digest = write_student(state, read(parent / "config.json"), parent, path)
        (path / "config.json").write_bytes((parent / "config.json").read_bytes())
        with safe_open(path / weights.name, framework="pt", device="cpu") as observed:
            if set(observed.keys()) != set(state) or any(
                not torch.equal(observed.get_tensor(name), value) for name, value in state.items()
            ):
                raise ValueError("Weights changed during loading or serialization")
        results[role] = {"path": str(path), "shards": {weights.name: digest}, "parameters": trial.PARAMETERS}
    return results


def features(sources, plan, device):
    states, logits, records = [], [], []
    for source in sources:
        verify(Path(source["path"]), source["sha256"])
        verify(Path(source["states"]), source["states_sha256"])
        with safe_open(source["states"], framework="pt", device="cpu") as data:
            for row in source["rows"]:
                hidden, logit = (data.get_tensor(row[field]) for field in ("hidden_key", "logits_key"))
                if (hidden.shape != (4096,) or logit.shape != (100278,)
                    or hidden.dtype != torch.bfloat16 or logit.dtype != torch.bfloat16
                    or int(logit.argmax()) != row["old_top"] or row["target"] == row["old_top"]):
                    raise ValueError("Incorrect native branch state shape, precision, or token")
                states.append(hidden)
                logits.append(logit)
                records.append(row | {"family": source["family"]})
    seen = {row["id"] for row in records}
    holdouts = set(trial.split_plan("dev")["id"])
    holdouts.update(row["id"] for row in read(Path(plan["cohort_sources"]["blind"]))["blind"])
    if len(seen) != len(records) or seen & holdouts:
        raise ValueError("Repeated or held-out branch entered the physical fit")
    return torch.stack(states).to(device), torch.stack(logits).to(device), records


def joint_checks(head, new, hidden, targets, shadow, batch):
    scores = restore_logits(hidden, new, batch).float()
    arange = torch.arange(len(targets), device=targets.device)
    top1 = scores.argmax(dim=1)
    delta = new.float() - head.float()
    output = {
        "states_top1": int((top1 == targets).sum()),
        "first_top1_tokens": top1.tolist(), "desired_logits": scores[arange, targets].tolist(),
        "energy": float(delta.square().sum(dtype=torch.float64)),
        "rows_changed": int(delta.count_nonzero(dim=1).count_nonzero()),
    }
    del delta
    for domain, (states, labels) in shadow.items():
        output[domain] = trial.old_guard.logit_metrics(states, states, labels, head, new)
    return output


@torch.inference_mode()
def fit(device):
    plan, protocol = trial.checked(), checked()
    if SUMMARY.exists():
        raise FileExistsError(SUMMARY)
    rules = protocol["planned"]
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    sources = old_records() + extension_records()
    write_json(CAPTURE, {"protocol_sha256": sha(LOCK), "extension_support_sha256": sha(extension.SUPPORT),
                        "sources": sources})
    hidden, original, rows = features(sources, plan, device)
    teacher_count = sum(row["family"] == "code" for row in rows)
    report = {"protocol_sha256": sha(LOCK), "input_capture_sha256": sha(CAPTURE), "native_rows": rows,
              "code_branch_count": teacher_count, "alternative_count": len(rows) - teacher_count}
    if len(rows) < rules["all_native_first_states_minimum"] or teacher_count < rules["causal_teacher_minimum"]:
        write_json(SUMMARY, report | {"passed": False, "reason": "Insufficient executed native support"})
        return
    desired = torch.tensor([row["target"] for row in rows], device=device)
    influence = torch.tensor([rules["teacher_weight"] if row["family"] == "code" else rules["alternative_weight"]
                              for row in rows], device=device)
    spec = trial.spec(plan, "fusion")
    weights = Path(spec["path"]) / "model.safetensors"
    verify(weights, spec["shards"][weights.name])
    with safe_open(weights, framework="pt", device="cpu") as handle:
        head = handle.get_tensor(prior.HEAD).to(device)
        baseline = restore_logits(hidden, head, plan["batch"])
        if not torch.equal(baseline, original):
            raise ValueError(f"Recomputed B12 BF16 logits differ in {int((baseline != original).sum())} values")
        guard, shadow = guarded_states(plan, device)
        output, design = projected_factors(hidden, original, desired, influence, head, guard, rules)
        sham = randomized_design(design, guard)
        gram = design @ design.T
        sham_error = float((sham @ sham.T - gram).norm() / gram.norm())
        if sham_error > 1e-5:
            raise ValueError("The unrounded control does not preserve the native design Gram matrix")
        arms, row_error = fold_arms(head, output, design, sham, rules["max_relative_vocab_row"])
        metrics = {role: joint_checks(head, values, hidden, desired, shadow, plan["batch"])
                   for role, values in arms.items()}
        passed = (
            row_error <= rules["max_energy_ratio_error"]
            and metrics["transport"]["states_top1"] >= rules["minimum_first_top1_fraction"] * len(rows)
            and all(
                result[domain]["candidate_nll"] - result[domain]["anchor_nll"] <= rules["guard_nll_allowance"]
                and result[domain]["candidate_teacher_top1"] / result[domain]["positions"] >= rules["guard_top1_fraction"]
                for result in metrics.values() for domain in ("math", "code")
            )
        )
        report |= {"passed": passed, "guard_rank": len(guard), "native_bf16_values_exact": original.numel(),
                   "matched_control_gram_rel_l2": sham_error, "control_relative_row_energy_error": row_error,
                   "variants": metrics}
        write_json(SUMMARY, report)
        print(report, flush=True)
        if passed:
            exported = save_artifacts(spec, weights, arms, handle)
            write_json(RECEIPT, {"protocol_sha256": sha(LOCK), "fit_sha256": sha(SUMMARY), "models": exported,
                                 "physical_audit": "all tensors reloaded and checked", "modified": [prior.HEAD]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("freeze")
    actions.add_parser("fit").add_argument("device")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        fit(args.device)
