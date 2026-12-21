"""Fit one guarded hidden-state map from executed branch counterfactuals."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts.audit_olmo31_compact_code_forks import first_difference
from scripts.eval_olmo31_sparse_branch_repair import verdict
from scripts.fit_olmo31_sparse_branch_repair import energy, project
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer
from scripts.query_layered_frontier import write_student

HEAD = "lm_head.weight"
FIT = trial.REPORT / "transport_fit.json"
RECEIPT = trial.REPORT / "checkpoints.json"
FIT_LOCK = trial.REPORT / "fitting_protocol.json"


def freeze_fitting():
    trial.checked()
    if not FIT_LOCK.exists():
        paths = (Path(__file__), trial.LOCK, Path(trial.old_guard.__file__),
                 Path("scripts/fit_olmo31_sparse_branch_repair.py"))
        write_json(FIT_LOCK, {"files": {str(path): sha(path) for path in paths}})
    lock = trial.previous.read(FIT_LOCK)
    for name, digest in lock["files"].items():
        verify(Path(name), digest)


def continuation(decoder, plan, tokenizer, forks, arm):
    witness = WitnessTokenizer(tokenizer)
    prefixes = {fork["case"]["id"]: fork[arm] for fork in forks}
    items = [(fork["case"], fork["prompt"] + prefixes[fork["case"]["id"]],
              plan["new_tokens"] - len(prefixes[fork["case"]["id"]])) for fork in forks]
    observed = {}
    for case, _, _, finish in decoder.generate(items, plan["stops"], witness, lambda _r, _t: False):
        key = case["id"]
        forced = prefixes[key]
        tokens = forced + list(witness.ids)
        observed[key] = {
            "tokens": tokens, "finish": finish,
            "verdict": verdict(case, tokenizer.decode(tokens, skip_special_tokens=False)),
            "prefix_verdict": verdict(case, tokenizer.decode(forced, skip_special_tokens=False)),
            "forced_input_tokens": len(forced),
        }
    if set(observed) != set(prefixes):
        raise ValueError("Incomplete branch replay")
    return observed


def feature_rows(decoder, model, plan, supported):
    tasks = []
    for fork, saved in supported:
        sequence = saved["tokens"]
        start = len(fork["code"]) - 1
        for offset in plan["design"]["subsequent_offsets"]:
            index = start + offset
            if index < len(sequence):
                tasks.append((fork, fork["prompt"] + sequence[:index], sequence[index], offset))
    captured = []
    hook = model.lm_head.register_forward_pre_hook(lambda _m, args: captured.append(args[0]))
    features = []
    spent_tokens = 0
    try:
        for start in range(0, len(tasks), plan["batch"]):
            batch = tasks[start:start + plan["batch"]]
            inputs = [tokens for _, tokens, _, _ in batch]
            spent_tokens += sum(map(len, inputs))
            logits = decoder.prefill(inputs, list(range(len(inputs)))).float()
            hidden = captured.pop()
            for (fork, _inputs, target, offset), row, state in zip(batch, logits, hidden, strict=True):
                top = int(row.argmax())
                if offset == 0 and top != fork["fusion"][-1]:
                    continue
                if offset > 0 and int((row > row[target]).sum()) >= plan["design"]["competing_tokens"]:
                    continue
                n = plan["design"]["competing_tokens"]
                rivals = [int(token) for token in row.topk(n + 1).indices if int(token) != target][:n]
                features.append({
                    "id": fork["case"]["id"], "offset": offset, "target": target, "old_top": top,
                    "rivals": rivals, "rival_minus_target": (row[rivals] - row[target]).tolist(),
                    "hidden": state.cpu().clone(),
                })
    finally:
        hook.remove()
    valid = {row["id"] for row in features if row["offset"] == 0}
    return [row for row in features if row["id"] in valid], spent_tokens


@torch.inference_mode()
def capture(split, device):
    plan = trial.checked()
    freeze_fitting()
    if split not in plan["design"]["fit_splits"]:
        raise ValueError("A held-out split cannot create weight directions")
    evidence = trial.REPORT / f"{split}_forks.json"
    if evidence.exists():
        raise FileExistsError(evidence)
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    fusion, code = (trial.results(plan, split, role) for role in trial.ROLES[:2])
    eligible, patterns = [], Counter()
    for case, prompt, _ in trial.items(plan, split, tokenizer):
        a, b = fusion[case["id"]], code[case["id"]]
        passed = a["verdict"] == "pass", b["verdict"] == "pass"
        patterns[str(passed)] += 1
        if passed != (False, True):
            continue
        first = first_difference(a["tokens"], b["tokens"])
        if first is None or first >= plan["design"]["first_difference_limit"]:
            continue
        eligible.append({"case": case, "prompt": prompt,
                         "fusion": a["tokens"][:first + 1], "code": b["tokens"][:first + 1]})
    model = trial.model_for(plan, "fusion", device)
    supported, rows = [], []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
        control = continuation(decoder, plan, tokenizer, eligible, "fusion")
        switched = continuation(decoder, plan, tokenizer, eligible, "code")
        for fork in eligible:
            key = fork["case"]["id"]
            a, b = control[key], switched[key]
            rescued = a["verdict"] != "pass" and b["verdict"] == "pass" and b["prefix_verdict"] != "pass"
            if rescued:
                supported.append((fork, b))
            rows.append({
                "id": key, "first_token": len(fork["code"]), "fusion_forced": a["verdict"],
                "code_forced": b["verdict"], "code_prefix_only": b["prefix_verdict"],
                "fusion_replays_original_tokens": a["tokens"] == fusion[key]["tokens"], "rescued": rescued,
            })
        features, prompt_tokens = feature_rows(decoder, model, plan, supported)
    feature_path = trial.WORK / f"{split}_features.pt"
    torch.save(features, feature_path)
    write_json(evidence, {
        "protocol_sha256": sha(trial.LOCK), "fit_protocol_sha256": sha(FIT_LOCK),
        "split_sha256": sha(trial.split_lock(split)), "features_sha256": sha(feature_path),
        "model_log_sha256": {role: sha(trial.log_path(split, role)) for role in trial.ROLES[:2]},
        "pass_patterns": dict(patterns), "causal_first_features": sum(row["offset"] == 0 for row in features),
        "extra_feature_count": sum(row["offset"] > 0 for row in features),
        "replay_prompt_tokens": 2 * sum(len(fork["prompt"]) + len(fork["code"]) for fork in eligible),
        "replay_new_tokens": sum(len(row["tokens"]) - row["forced_input_tokens"]
                                 for role in (control, switched) for row in role.values()),
        "feature_prefill_tokens": prompt_tokens, "rows": rows,
    })
    print(split, "eligible", len(eligible), "rescued", len(supported),
          "first features", sum(row["offset"] == 0 for row in features), flush=True)


def guarded_states(plan, device):
    guard_path = trial.old_guard.WORK / "fixed_masked_features.pt"
    history = trial.previous.read(trial.old_guard.LOCK)
    evidence = trial.previous.read(trial.old_guard.PROBE)
    verify(trial.old_guard.LOCK, evidence["protocol_sha256"])
    verify(guard_path, evidence["captures"]["fixed_masked"])
    if history["models"]["fixed_masked"]["shards"] != plan["models"]["fusion"]["shards"]:
        raise ValueError("Math features are from a different physical fusion")
    data = torch.load(guard_path, map_location="cpu", weights_only=True)
    verify(trial.old_guard.LOCK, data["protocol_sha256"])
    cases = history["cases"]
    fitted = trial.old_guard.stack(data, cases, "math", "fit", "states").to(device).float()
    shadow = trial.old_guard.stack(data, cases, "math", "shadow", "states").to(device)
    labels = trial.old_guard.stack(data, cases, "math", "shadow", "targets").to(device)
    _, singular, directions = torch.linalg.svd(F.normalize(fitted, dim=1), full_matrices=False)
    return directions[singular > singular[0] * 1e-5], shadow, labels


def hidden_targets(rows, original, plan):
    """Infer low-energy hidden corrections from the competing output-row directions."""
    settings = plan["design"]
    inputs = torch.stack([row["hidden"] for row in rows]).to(original.device)
    labels = torch.tensor([row["target"] for row in rows], device=original.device)
    rivals = torch.tensor([row["rivals"] for row in rows], device=original.device)
    past_margin = torch.tensor([row["rival_minus_target"] for row in rows], device=original.device)
    primary = torch.tensor([row["offset"] == 0 for row in rows], device=original.device)
    differences = original[labels].float()[:, None] - original[rivals].float()
    wants = (past_margin + settings["branch_margin"] * torch.where(primary, 1., 0.5)[:, None]).clamp_min(0)
    active = (wants > 0).float()
    directions = differences * active[..., None]
    gram = directions @ directions.transpose(1, 2)
    average = differences.square().sum(-1).mean(-1).clamp_min(1e-12)
    ident = torch.eye(gram.shape[-1], device=original.device)
    alpha = torch.linalg.solve(gram + settings["output_margin_ridge"] * average[:, None, None] * ident,
                               wants[..., None])
    target = (alpha.transpose(1, 2) @ directions).squeeze(1)
    max_norm = inputs.float().norm(dim=1) * settings["max_hidden_relative_l2"]
    scale = (max_norm / target.norm(dim=1).clamp_min(1e-20)).clamp_max(1)
    return inputs, labels, primary, target * scale[:, None]


def factors(inputs, targets, primary, guard, ridge):
    """Fit the hidden-space map in sample coordinates for a teacher-free export."""
    design = project(F.normalize(inputs.float(), dim=1), guard)
    weight = torch.where(primary, 1.0, 0.5)[:, None]
    design *= weight
    responses = targets / inputs.float().norm(dim=1, keepdim=True)
    kernel = design @ design.T
    regularizer = ridge * kernel.diag().mean() * torch.eye(len(inputs), device=inputs.device)
    output = torch.linalg.solve(kernel + regularizer, responses * weight)
    return output, design


def apply_map(original, output, design, guard, settings):
    """Fold the low-rank transform and match the control's realized BF16 row displacement."""
    rotor = torch.Generator().manual_seed(20261219)
    order = torch.randperm(design.shape[1], generator=rotor).to(design.device)
    signs = torch.randint(0, 2, (design.shape[1],), generator=rotor).float().to(design.device).mul_(2).sub_(1)
    rotated = project(design[:, order] * signs, guard)
    transport, control = torch.empty_like(original), torch.empty_like(original)
    for start in range(0, len(original), 2048):
        rows = original[start:start + 2048]
        codes = rows.float() @ output.T
        direction, randomized = codes @ design, codes @ rotated
        cap = settings["max_vocab_row_relative_l2"] * rows.float().norm(dim=1)
        factor = (cap / direction.norm(dim=1).clamp_min(1e-20)).clamp_max(1)
        repaired = (rows.float() + direction * factor[:, None]).to(rows.dtype)
        # Match in BF16 after each row is rounded. The rotated map changes only the feature direction.
        amount = energy(repaired.float() - rows.float()).sqrt().float()
        unit = F.normalize(randomized, dim=1)
        lower, upper = torch.zeros_like(amount), 2 * amount
        best, error = rows.clone(), amount.square()
        for _ in range(12):
            midpoint = (lower + upper) * 0.5
            candidate = (rows.float() + midpoint * unit).to(rows.dtype)
            candidate_energy = (candidate.float() - rows.float()).square().sum(dim=1, keepdim=True)
            distance = (candidate_energy - amount.square()).abs()
            best = torch.where(distance < error, candidate, best)
            error = torch.minimum(error, distance)
            below = candidate_energy < amount.square()
            lower = torch.where(below, midpoint, lower)
            upper = torch.where(below, upper, midpoint)
        transport[start:start + len(rows)] = repaired
        control[start:start + len(rows)] = best
    return {"transport": transport, "control": control}


def save_artifact(handle, parent, update, role):
    state = {name: handle.get_tensor(name) for name in handle.keys()}
    state[HEAD] = update.cpu()
    if sum(weight.numel() for weight in state.values()) != trial.PARAMETERS:
        raise ValueError("Fold changed the physical parameter count")
    path = trial.WORK / role
    digest = write_student(state, trial.previous.read(parent / "config.json"), parent, path)
    (path / "config.json").write_bytes((parent / "config.json").read_bytes())
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as written:
        if set(written.keys()) != set(state) or any(
            not torch.equal(written.get_tensor(key), weight) for key, weight in state.items()
        ):
            raise ValueError("Wrong values in the physically saved checkpoint")
    return {"path": str(path), "shards": {"model.safetensors": digest}, "parameters": trial.PARAMETERS}


@torch.inference_mode()
def fit(device):
    plan = trial.checked()
    freeze_fitting()
    if FIT.exists():
        raise FileExistsError(FIT)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    payload, rows, model_cost = {}, [], {}
    for split in plan["design"]["fit_splits"]:
        path = trial.REPORT / f"{split}_forks.json"
        evidence = trial.previous.read(path)
        verify(trial.LOCK, evidence["protocol_sha256"])
        verify(FIT_LOCK, evidence["fit_protocol_sha256"])
        verify(trial.split_lock(split), evidence["split_sha256"])
        features = trial.WORK / f"{split}_features.pt"
        verify(features, evidence["features_sha256"])
        for role, digest in evidence["model_log_sha256"].items():
            log = trial.log_path(split, role)
            verify(log, digest)
            tape = trial.previous.read(log)
            model_cost[f"{split}_{role}"] = {k: tape[k] for k in ("prompt_tokens", "generated_tokens")}
        payload[split] = {"evidence_sha256": sha(path), **{k: evidence[k] for k in (
            "pass_patterns", "causal_first_features", "extra_feature_count", "replay_prompt_tokens",
            "replay_new_tokens", "feature_prefill_tokens")}}
        rows += torch.load(features, map_location="cpu", weights_only=True)
    first_count = sum(row["offset"] == 0 for row in rows)
    report = {"protocol_sha256": sha(trial.LOCK), "fit_protocol_sha256": sha(FIT_LOCK),
              "fit_splits": payload, "baseline_decode_cost": model_cost, "first_states": first_count}
    if first_count < plan["design"]["min_causal_forks"]:
        write_json(FIT, report | {"passed": False, "reason": "Insufficient causal first-token branches"})
        return
    specification = trial.spec(plan, "fusion")
    parent = Path(specification["path"])
    weights = parent / "model.safetensors"
    verify(weights, specification["shards"][weights.name])
    with safe_open(weights, framework="pt", device="cpu") as handle:
        original = handle.get_tensor(HEAD).to(device)
        guard, shadow, labels = guarded_states(plan, device)
        inputs, desired, primary, target = hidden_targets(rows, original, plan)
        output, design = factors(inputs, target, primary, guard, plan["design"]["branch_data_ridge"])
        changed = apply_map(original, output, design, guard, plan["design"])
        metrics = {}
        for role, head in changed.items():
            metrics[role] = trial.old_guard.logit_metrics(shadow, shadow, labels, original, head)
            top = F.linear(inputs[primary], head).argmax(dim=1)
            metrics[role]["first_target_top1"] = int((top == desired[primary]).sum())
            distance = head.float() - original.float()
            metrics[role]["bf16_squared_l2"] = float(distance.square().sum(dtype=torch.float64))
            metrics[role]["modified_rows"] = int(distance.count_nonzero(dim=1).count_nonzero())
            del distance
        cap = plan["design"]
        fraction = metrics["control"]["bf16_squared_l2"] / max(metrics["transport"]["bf16_squared_l2"], 1e-30)
        passed = (
            abs(fraction - 1) <= 0.05
            and metrics["transport"]["first_target_top1"] >= (first_count + 1) // 2
            and all(row["candidate_nll"] - row["anchor_nll"] <= cap["math_shadow_max_nll"]
                    and row["candidate_teacher_top1"] / row["positions"] >= cap["unchanged_math_shadow_top1_fraction"]
                    for row in metrics.values())
        )
        report |= {"passed": passed, "position_count": len(inputs), "guard_rank": len(guard),
                   "arms": metrics, "bf16_sham_to_transport_energy_ratio": fraction}
        write_json(FIT, report)
        print(report, flush=True)
        if passed:
            artifacts = {role: save_artifact(handle, parent, head, role) for role, head in changed.items()}
            write_json(RECEIPT, {"protocol_sha256": sha(trial.LOCK), "fit_sha256": sha(FIT),
                                 "models": artifacts, "changed_tensors": [HEAD], "exact_tensor_audit": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="stage", required=True)
    actions.add_parser("freeze")
    collect = actions.add_parser("capture")
    collect.add_argument("split", choices=("seed", "fit"))
    collect.add_argument("device")
    actions.add_parser("fit").add_argument("device")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze_fitting()
    elif args.stage == "capture":
        capture(args.split, args.device)
    else:
        fit(args.device)


if __name__ == "__main__":
    main()
