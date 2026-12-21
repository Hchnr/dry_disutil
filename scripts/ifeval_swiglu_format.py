"""Fit a static conditional IF circuit in existing low-contribution SwiGLU channels."""

import argparse
import gc
from pathlib import Path

from drydistill.fusion_export import Weights, ffn_keys
from drydistill.generation import prompt
from scripts import ifeval_instruction_branch as endpoints
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_rollout_margin as core
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_swiglu_format"
PLAN = Path(f"configs/{STEM}.json")
RUNNER = Path(f"scripts/{STEM}.py")
LOCK = REPORTS / f"{STEM}_lock.json"
RECEIPT = REPORTS / f"{STEM}_capture.json"
ENERGY = REPORTS / f"{STEM}_feasibility.json"
PROBE = REPORTS / f"{STEM}_natural_probe.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/swiglu_format")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_swiglu_format")
CAPTURE = ROOT / "captured_natural_and_forced.pt"


def verify_plan(cfg):
    verify(endpoints.RUNNER, cfg["anchor_verification_source_sha256"])
    return endpoints.effective_plan(cfg)


def verify_lock(cfg):
    plan = verify_plan(cfg)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(RUNNER, lock["runner_sha256"])
    verify(branch.LOCK, lock["attention_lock_sha256"])
    verify("configs/generation.json", lock["generation_sha256"])
    return plan, lock


def freeze(cfg):
    from tokenizers import Tokenizer

    plan = verify_plan(cfg)
    for folder in ("configs", "data"):
        branch.bind_path(ROOT / folder, Path(folder))
    for ref in (cfg["anchor"], plan["whole_layer_reference"]):
        for folder in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / folder / ref, branch.ROOT / folder / ref)
        branch.bind_path(ARTIFACTS / ref, branch.ARTIFACTS / ref)
    if LOCK.exists():
        verify_lock(cfg)
        return
    gen = read_json(Path("configs/generation.json"))
    direct = read_json(DIRECT_CONFIG)
    vocab = Path(direct["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab, direct["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab))
    samples = cfg["samples"]
    overlap = audit_overlap(
        [{"format": r["prompt"], "plain": r["prompt"], "response": r.get("expected", "")} for r in samples],
        direct,
    )
    queries = [{"key": r["id"], "prompt": r["prompt"]} for r in samples if r["group"].startswith("if_")]
    _, chat = branch.pinned_runner().prompts(queries, direct["tokenizer"], direct["generation"])
    rendered = {r["key"]: ids for r, ids, _ in chat}
    rows = []
    for r in samples:
        group = r["group"]
        ids = rendered.get(r["id"])
        if ids is None:
            text = r["prompt"]
            if group.startswith("math_"):
                text, _ = prompt({"task": "gsm_diag", "question": text}, gen)
            ids = tokenizer.encode(text, add_special_tokens=False).ids
        steps = cfg["if_rollout_steps"] if group.startswith("if_") else cfg["guard_rollout_steps"]
        rows.append(
            {"id": r["id"], "group": group, "ids": ids, "steps": steps, "expected": r.get("expected")}
        )
    ceilings = {
        name: sum(len(r["ids"]) + r["steps"] - 1 for r in rows if r["group"].startswith(prefix))
        for name, prefix in (("teacher", "if_"), ("anchor", ""), ("candidate", "if_probe"))
    }
    if len({r["id"] for r in rows}) != len(rows) or sum(ceilings.values()) > cfg["synthetic_input_token_cap"]:
        raise ValueError(f"invalid frozen calibration or total token reservation: {ceilings}")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "runner_sha256": sha(RUNNER),
            "attention_lock_sha256": sha(branch.LOCK),
            "generation_sha256": sha("configs/generation.json"),
            "input_token_ceilings": ceilings,
            "tokenizer_path": str(vocab),
            "tokenizer_sha256": sha(vocab),
            "stops": gen["stops"],
            "rows": rows,
            "overlap": overlap,
        },
    )
    print("frozen input token caps", ceilings, flush=True)


def answer(tokenizer, ids, stops, expected):
    completed = bool(ids and ids[-1] in stops)
    text = tokenizer.decode(ids[:-1] if completed else ids, skip_special_tokens=False).strip()
    return {"text": text, "eos": completed, "exact_format": completed and text == expected}


def forced_from_prompt(model, row, options, snapshot):
    import torch

    initial = torch.tensor([row["ids"]], device=model.device)
    out = model(initial, use_cache=True, logits_to_keep=1)
    logits = [out.logits[0].cpu()]
    states = [{name: value[0, -1:].cpu() for name, value in snapshot.items()}]
    suffix = options[:-1]
    if suffix:
        out = model(initial.new_tensor([suffix]), past_key_values=out.past_key_values, use_cache=True)
        logits.append(out.logits[0].cpu())
        states.append({name: value[0].cpu() for name, value in snapshot.items()})
    return {
        "logits": torch.cat(logits),
        "states": {name: torch.cat([s[name] for s in states]) for name in states[0]},
    }, len(row["ids"]) + len(suffix)


def capture(cfg, device):
    import torch
    from tokenizers import Tokenizer

    from drydistill.olmo_rope import olmo_layer_rope

    _, lock = verify_lock(cfg)
    if RECEIPT.exists():
        evidence = read_json(RECEIPT)
        verify(LOCK, evidence["lock_sha256"])
        verify(CAPTURE, evidence["capture_sha256"])
        return
    verify(lock["tokenizer_path"], lock["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(lock["tokenizer_path"])
    with (ROOT / "capture.reserved").open("x", encoding="utf-8"):
        pass
    teachers, anchor, count = {}, {}, {"teacher": 0, "anchor": 0}
    model = core.load_model(Path("data/models") / cfg["teacher"], device)
    with torch.inference_mode(), olmo_layer_rope(model):
        for row in lock["rows"]:
            if not row["group"].startswith("if_"):
                continue
            observed, used = core.rollout(model, row, lock["stops"])
            ids = observed["token_ids"]
            teachers[row["id"]] = {
                "tokens": ids,
                "score": answer(tokenizer, ids, lock["stops"], row["expected"]),
            }
            count["teacher"] += used
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = core.load_model(branch.ARTIFACTS / cfg["anchor"], device)
    mlp = model.model.layers[-1].mlp
    snapshot = {}

    def before_mlp(_layer, args):
        snapshot["residual"] = args[0].detach()

    def before_down(_layer, args):
        snapshot["activation"] = args[0].detach()

    with (
        mlp.register_forward_pre_hook(before_mlp),
        mlp.down_proj.register_forward_pre_hook(before_down),
        torch.inference_mode(),
        olmo_layer_rope(model),
    ):
        for row in lock["rows"]:
            name = row["id"]
            if row["group"] == "if_fit":
                teacher = teachers[name]
                if not teacher["score"]["exact_format"]:
                    continue
                anchor[name], used = forced_from_prompt(model, row, teacher["tokens"], snapshot)
            else:
                anchor[name], used = core.rollout(model, row, lock["stops"], snapshot=snapshot)
            count["anchor"] += used
    if any(n > lock["input_token_ceilings"][role] for role, n in count.items()):
        raise ValueError("the actual model input count exceeded the frozen budget")
    pending = CAPTURE.with_suffix(".pending")
    torch.save({"teacher": teachers, "anchor": anchor}, pending)
    pending.replace(CAPTURE)
    write_json(
        RECEIPT,
        {
            "lock_sha256": sha(LOCK),
            "capture_sha256": sha(CAPTURE),
            "input_tokens": count,
            "teacher": teachers,
        },
    )
    print("collected natural teacher and anchor continuations", count, flush=True)


def fit_gate_up(positive, guards, cfg):
    """Give one shared gate opposite signs and learn an orthogonal up-projection basis."""
    import torch

    x, g = positive.double(), guards.double()
    mixture = torch.cat((x, g))
    labels = torch.cat((x.new_ones(len(x)), x.new_full((len(g),), -1))) * cfg["gate_signed_target"]
    cov = mixture @ mixture.T
    reg = cfg["gate_ridge"] * cov.diag().mean()
    gate = (
        torch.linalg.solve(cov + reg * torch.eye(len(cov), dtype=cov.dtype, device=cov.device), labels)
        @ mixture
    )
    _, singular, span = torch.linalg.svd(g, full_matrices=False)
    protected = span[singular > cfg["protected_singular_cutoff"] * singular[0]]
    z = x - (x @ protected.T) @ protected
    _, spectrum, vectors = torch.linalg.svd(z, full_matrices=False)
    k = cfg["selected_channels"]
    if len(spectrum) < k or not spectrum[k - 1] > spectrum[0] * cfg["protected_singular_cutoff"]:
        raise ValueError("the fit does not support the frozen number of independent protected up directions")
    up = vectors[:k] / (spectrum[:k, None] / len(x) ** 0.5)
    return gate.expand(k, -1).contiguous().bfloat16(), up.bfloat16(), len(protected)


def real_rms(state, gain, eps):
    return gain.double() * state * (state.square().mean(1, keepdim=True) + eps).rsqrt()


def solve_output(features, remaining, residual, targets, head, gn, fn, eps, cfg):
    """Perform three frozen relinearizations of the same physical channel intervention."""
    import torch
    from torch.nn.functional import linear

    z, base, skip = features.double(), remaining.double(), residual.double()
    weight = base.new_zeros((base.shape[1], z.shape[1]))
    observations = []
    all_positions = torch.arange(len(z), device=z.device)
    norm_cap = cfg["max_single_step_relative_residual_rms"] * base.square().mean().sqrt()
    for _ in range(cfg["output_solve_steps"]):
        raw = base + z @ weight.T
        after = skip + real_rms(raw, gn, eps)
        logits = linear(real_rms(after, fn, eps).bfloat16(), head).float()
        winners = logits[all_positions, targets]
        logits[all_positions, targets] = -torch.inf
        competitive = logits.topk(cfg["competitors_per_position"], dim=1)
        deficit = (cfg["fitted_margin"] - (winners[:, None] - competitive.values)).clamp_min(0)
        position, index = (deficit > 0).nonzero(as_tuple=True)
        observations.append(
            {"active_constraints": len(position), "deficit_squared": float(deficit.square().sum())}
        )
        if not len(position):
            break
        loser = competitive.indices[position, index]
        direction = head[targets[position]].float() - head[loser].float()
        g = core.rms_backward(raw[position], gn, core.rms_backward(after[position], fn, direction, eps), eps)
        obs = z[position]
        gram = (obs @ obs.T) * (g @ g.T)
        reg = cfg["output_solve_ridge"] * gram.diag().mean()
        scale = 0.0
        if reg > 0:
            dual = torch.linalg.solve(
                gram + reg * torch.eye(len(gram), dtype=gram.dtype, device=gram.device),
                deficit[position, index].double(),
            )
            delta = (g.T * dual) @ obs
            change = (z @ delta.T).square().mean().sqrt()
            scale = min(1.0, float(norm_cap / change)) if change > 0 else 0.0
            weight.add_(delta, alpha=scale)
        observations[-1]["analytic_step_multiplier"] = scale
    return weight.bfloat16(), observations


def exact_replay(x, product, gate, up, down, replaced, payload, gain, final_gain, head, eps):
    from torch.nn.functional import linear, silu

    probe = product.clone()
    probe[:, replaced] = silu(linear(x, gate)) * linear(x, up)
    weight = down.clone()
    weight[:, replaced] = payload
    return linear(core.rms(x + core.rms(linear(probe, weight), gain, eps), final_gain, eps), head)


def fit_and_export(cfg, device):
    import torch
    from torch.nn.functional import linear, silu

    plan, lock = verify_lock(cfg)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    records = torch.load(CAPTURE, weights_only=True, map_location="cpu")
    fitted = [r["id"] for r in lock["rows"] if r["group"] == "if_fit" and r["id"] in records["anchor"]]
    calibration_tokens = sum(receipt["input_tokens"].values())
    if len(fitted) < cfg["minimum_exact_teacher_fit_answers"]:
        write_json(
            ENERGY,
            {
                "lock_sha256": sha(LOCK),
                "calibration_input_tokens": calibration_tokens,
                "fitted_if_answers": fitted,
                "physical_prefilter_pass": False,
                "failure": "insufficient exact complete IF demonstrations",
            },
        )
        print("exact IF teacher demonstrations", len(fitted), flush=True)
        return
    anchor = Weights(branch.ARTIFACTS / cfg["anchor"])
    last = anchor.cfg["num_hidden_layers"] - 1
    keys = ffn_keys(last)
    gate, up, down = (anchor.tensor(k, device) for k in keys)
    gain = anchor.tensor(f"model.layers.{last}.post_feedforward_layernorm.weight", device)
    final = anchor.tensor("model.norm.weight", device)
    head = anchor.tensor("lm_head.weight", device)
    eps = anchor.cfg["rms_norm_eps"]
    neutral = [r["id"] for r in lock["rows"] if r["group"] in ("code_fit", "math_fit")]

    def state(names, field):
        return torch.cat([records["anchor"][name]["states"][field] for name in names]).to(device)

    with torch.inference_mode():
        positive, guarded = state(fitted, "residual"), state(neutral, "residual")
        z, clean = state(fitted, "activation"), state(neutral, "activation")
        old_contribution = (
            z.float().square().mean(0) + clean.float().square().mean(0)
        ) * down.float().square().sum(0)
        channels = old_contribution.argsort(stable=True)[: cfg["selected_channels"]].sort().values
        payload_gate, payload_up, guard_rank = fit_gate_up(positive, guarded, cfg)
        features = silu(linear(positive, payload_gate)) * linear(positive, payload_up)
        remaining = linear(z.float(), down.float()) - linear(
            z[:, channels].float(), down[:, channels].float()
        )
        targets = torch.tensor(
            [token for item in fitted for token in records["teacher"][item]["tokens"]], device=device
        )
        payload_down, steps = solve_output(
            features, remaining, positive, targets, head, gain, final, eps, cfg
        )
        achieved = exact_replay(
            positive, z, payload_gate, payload_up, down, channels, payload_down, gain, final, head, eps
        )
        original = linear(core.rms(positive + core.rms(linear(z, down), gain, eps), final, eps), head)
        guard_metrics, gates = {}, {}
        for row in lock["rows"]:
            tag, group = row["id"], row["group"]
            if group not in ("code_probe", "math_probe"):
                continue
            x, a = state([tag], "residual"), state([tag], "activation")
            anchor_logits = linear(core.rms(x + core.rms(linear(a, down), gain, eps), final, eps), head)
            new = exact_replay(
                x, a, payload_gate, payload_up, down, channels, payload_down, gain, final, head, eps
            )
            detail = core.physical_measure(anchor_logits, new, None, cfg)
            detail["gate_mean"] = float(linear(x, payload_gate).float().mean())
            detail["payload_activity_rms"] = float(
                (silu(linear(x, payload_gate)) * linear(x, payload_up)).float().square().mean().sqrt()
            )
            guard_metrics[tag] = {**detail, "group": group}
            gates[tag] = (
                detail["kl_nats"] <= cfg["maximum_noninstruction_kl_nats"]
                and detail["base_first_id"] == detail["edited_first_id"]
            )
        result = {
            "lock_sha256": sha(LOCK),
            "capture_receipt_sha256": sha(RECEIPT),
            "calibration_input_tokens": calibration_tokens,
            "fitted_if_answers": fitted,
            "channel_ids": channels.tolist(),
            "protected_input_rank": guard_rank,
            "selected_original_contribution_fraction": float(
                old_contribution[channels].sum() / old_contribution.sum()
            ),
            "positive_gate_mean": float(linear(positive, payload_gate).float().mean()),
            "positive_payload_activity_rms": float(features.float().square().mean().sqrt()),
            "output_solver_steps": steps,
            "forced_if_positions": len(targets),
            "anchor_matches_if_token": int((original.argmax(1) == targets).sum()),
            "physical_candidate_matches_if_token": int((achieved.argmax(1) == targets).sum()),
            "guard_probes": guard_metrics,
            "guard_checks": gates,
            "physical_prefilter_pass": all(gates.values()),
        }
        endpoint_values = (gate, up, down)
        replacements = tuple(x.clone() for x in endpoint_values)
        replacements[0][channels] = payload_gate
        replacements[1][channels] = payload_up
        replacements[2][:, channels] = payload_down
        result["actual_bf16_squared_displacement"] = {
            name: float((a.float() - b.float()).square().sum(dtype=torch.float64))
            for name, a, b in zip(keys, replacements, endpoint_values, strict=True)
        }
    if ENERGY.exists() and read_json(ENERGY) != result:
        raise ValueError("the frozen channel circuit changed on repeated export")
    write_json(ENERGY, result)
    print(
        "physical channel safeguards",
        gates,
        "training top1",
        result["anchor_matches_if_token"],
        result["physical_candidate_matches_if_token"],
        flush=True,
    )
    if result["physical_prefilter_pass"]:
        code, donor = sources(plan)
        branch.write_checkpoint(
            cfg["candidate"],
            code,
            donor,
            dict(zip(keys, (x.cpu() for x in replacements), strict=True)),
            result,
            experiment=(PLAN, ARTIFACTS, ENERGY),
            calibration_input_tokens=calibration_tokens,
            checkpoint_base=anchor,
        )


def audit_probe(cfg, device):
    import torch
    from tokenizers import Tokenizer

    from drydistill.olmo_rope import olmo_layer_rope
    from scripts.ifeval_layer_gate_restore import verify_exact_checkpoint

    _, lock = verify_lock(cfg)
    e = read_json(ENERGY)
    verify(LOCK, e["lock_sha256"])
    verify(lock["tokenizer_path"], lock["tokenizer_sha256"])
    if not e["physical_prefilter_pass"]:
        raise ValueError("the frozen physical code/math safeguards did not pass")
    path = ARTIFACTS / cfg["candidate"]
    if PROBE.exists():
        verify(path / "fusion.json", read_json(PROBE)["manifest_sha256"])
        return
    verify(CAPTURE, read_json(RECEIPT)["capture_sha256"])
    records = torch.load(CAPTURE, weights_only=True, map_location="cpu")
    anchor, candidate = Weights(branch.ARTIFACTS / cfg["anchor"]), Weights(path)
    keys = ffn_keys(anchor.cfg["num_hidden_layers"] - 1)
    _, unchanged, parameters = verify_exact_checkpoint(path, anchor, candidate, set(keys), ENERGY)
    selected = torch.zeros(anchor.cfg["intermediate_size"], dtype=torch.bool)
    selected[e["channel_ids"]] = True
    for index, name in enumerate(keys):
        a, b = anchor.tensor(name, "cpu"), candidate.tensor(name, "cpu")
        if index < 2:
            kept_a, kept_b = a[~selected], b[~selected]
        else:
            kept_a, kept_b = a[:, ~selected], b[:, ~selected]
        if not torch.equal(kept_a.view(torch.int16), kept_b.view(torch.int16)):
            raise ValueError(f"unselected SwiGLU coordinates changed in {name}")
    with (ROOT / "natural_probe.reserved").open("x", encoding="utf-8"):
        pass
    model = core.load_model(path, device)
    tokenizer = Tokenizer.from_file(lock["tokenizer_path"])
    probe, used = {}, 0
    with torch.inference_mode(), olmo_layer_rope(model):
        for row in lock["rows"]:
            if row["group"] != "if_probe":
                continue
            observed, n = core.rollout(model, row, lock["stops"])
            tag, expected = row["id"], row["expected"]
            probe[tag] = {
                "expected": expected,
                "anchor": answer(tokenizer, records["anchor"][tag]["token_ids"], lock["stops"], expected),
                "teacher": records["teacher"][tag]["score"],
                "candidate": answer(tokenizer, observed["token_ids"], lock["stops"], expected),
            }
            used += n
    if used > lock["input_token_ceilings"]["candidate"]:
        raise ValueError("the independent candidate rollout exceeded its allocated input budget")
    passed = sum(z["candidate"]["exact_format"] for z in probe.values())
    gained = passed - sum(z["anchor"]["exact_format"] for z in probe.values())
    report = {
        "manifest_sha256": sha(path / "fusion.json"),
        "physical_report_sha256": sha(ENERGY),
        "unchanged_full_tensors_bytewise": unchanged,
        "parameters": parameters,
        "candidate_probe_tokens": used,
        "all_synthetic_input_tokens": used + e["calibration_input_tokens"],
        "independent_exact_formats_passed": passed,
        "independent_exact_formats_gain_vs_anchor": gained,
        "probing": probe,
        "allowed_to_run_original_diagnostics": passed >= cfg["minimum_natural_exact_probe"]
        and gained >= cfg["minimum_probe_exact_gains"],
    }
    write_json(PROBE, report)
    print("held-back real formatting", passed, "/", len(probe), "gains", gained, flush=True)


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
        fit_and_export(cfg, args.device)
    elif args.action == "probe":
        audit_probe(cfg, args.device)
    else:
        plan, _ = verify_lock(cfg)
        receipt = read_json(PROBE)
        verify(ENERGY, receipt["physical_report_sha256"])
        verify(ARTIFACTS / cfg["candidate"] / "fusion.json", receipt["manifest_sha256"])
        if not receipt["allowed_to_run_original_diagnostics"]:
            raise ValueError("held-back real completions did not pass the frozen exact-format prerequisites")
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
                calibration_budget=cfg["synthetic_input_token_cap"],
            )


if __name__ == "__main__":
    main()
