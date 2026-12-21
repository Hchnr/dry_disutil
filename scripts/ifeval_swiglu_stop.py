"""Separate formatted content and termination across existing SwiGLU channels."""

from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from drydistill.fusion_export import Weights, ffn_keys
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_rollout_margin as core
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.ifeval_swiglu_balance import measure_training_coverage
from scripts.ifeval_swiglu_depth import solve_depth_adaptive

STEM = "ifeval_swiglu_stop"
PLAN = Path(f"configs/{STEM}.json")
RUNNER = Path(f"scripts/{STEM}.py")
SHARED = Path("scripts/ifeval_swiglu_format.py")
SOLVER = Path("scripts/ifeval_swiglu_depth.py")
COVERAGE_SOURCE = Path("scripts/ifeval_swiglu_balance.py")
ROOT = Path("results/ifeval_fusion/swiglu_stop")
COVERAGE = REPORTS / f"{STEM}_coverage.json"


def split_positions(answers, stop):
    content, terminal, offset = [], [], 0
    for ids in answers:
        if len(ids) < 2 or ids[-1] not in stop or any(token in stop for token in ids[:-1]):
            raise ValueError("every fitted trajectory must have content followed by one actual stop")
        end = offset + len(ids) - 1
        content.extend(range(offset, end))
        terminal.append(end)
        offset += len(ids)
    return content, terminal


def physical_logits(x, activations, down, gain, final_gain, head, eps):
    from torch.nn.functional import linear

    return linear(core.rms(x + core.rms(linear(activations, down), gain, eps), final_gain, eps), head)


def factor_values(x, gate, up):
    from torch.nn.functional import linear, silu

    signals = linear(x, gate)
    return signals, silu(signals) * linear(x, up)


def margins(logits, targets):
    import torch

    values = logits.float().clone()
    indices = torch.arange(len(values), device=logits.device)
    selected = values[indices, targets]
    values[indices, targets] = -torch.inf
    return (selected - values.max(1).values).tolist()


def activation_summary(x, gate, up):
    signals, values = factor_values(x, gate, up)
    return {
        "mean_gate": float(signals.float().mean()),
        "nonpositive_gate_positions": int((signals[:, 0] <= 0).sum()),
        "positions": len(x),
        "gated_product_rms": float(values.float().square().mean().sqrt()),
    }


def fit_and_export(runner, cfg, device):
    import torch
    from torch.nn.functional import linear

    plan, lock = runner.verify_lock(cfg)
    receipt = read_json(runner.RECEIPT)
    verify(runner.LOCK, receipt["lock_sha256"])
    verify(runner.CAPTURE, receipt["capture_sha256"])
    coverage = measure_training_coverage(
        cfg["samples"], receipt["teacher"], cfg["exact_fit_answers_per_format"]
    )
    coverage["lock_sha256"] = sha(runner.LOCK)
    coverage["capture_receipt_sha256"] = sha(runner.RECEIPT)
    coverage["input_tokens_before_candidate"] = sum(receipt["input_tokens"].values())
    if COVERAGE.exists() and read_json(COVERAGE) != coverage:
        raise ValueError("the registered equal-shape supervision changed")
    write_json(COVERAGE, coverage)
    print("natural exact training coverage", coverage["exact_fit_counts"], flush=True)
    if not coverage["balanced_fit_ready"]:
        return
    records = torch.load(runner.CAPTURE, weights_only=True, map_location="cpu")
    fitted = [r["id"] for r in lock["rows"] if r["group"] == "if_fit"]
    protected = [r["id"] for r in lock["rows"] if r["group"] in ("code_fit", "math_fit")]
    answers = [records["teacher"][name]["tokens"] for name in fitted]
    c_positions, s_positions = split_positions(answers, lock["stops"])
    targets = torch.tensor([token for ids in answers for token in ids], device=device)
    anchor = Weights(branch.ARTIFACTS / cfg["anchor"])
    last = anchor.cfg["num_hidden_layers"] - 1
    keys = ffn_keys(last)
    gate, up, down = (anchor.tensor(k, device) for k in keys)
    gain = anchor.tensor(f"model.layers.{last}.post_feedforward_layernorm.weight", device)
    final = anchor.tensor("model.norm.weight", device)
    head = anchor.tensor("lm_head.weight", device)
    eps = anchor.cfg["rms_norm_eps"]

    def state(names, field):
        return torch.cat([records["anchor"][name]["states"][field] for name in names]).to(device)

    with torch.inference_mode():
        x, xg = state(fitted, "residual"), state(protected, "residual")
        z, zg = state(fitted, "activation"), state(protected, "activation")
        content, terminal = x[c_positions], x[s_positions]
        content_cfg = {**cfg, "selected_channels": cfg["content_channels"]}
        stop_cfg = {
            **cfg,
            "selected_channels": cfg["terminal_channels"],
            "fitted_margin": cfg["terminal_fitted_margin"],
        }
        score = (z.float().square().mean(0) + zg.float().square().mean(0)) * down.float().square().sum(0)
        ranked = score.argsort(stable=True)
        count = cfg["content_channels"] + cfg["terminal_channels"]
        selected = ranked[:count]
        gate_c, up_c, guard_c = runner.fit_gate_up(content, torch.cat((xg, terminal)), content_cfg)
        gate_s, up_s, guard_s = runner.fit_gate_up(terminal, torch.cat((xg, content)), stop_cfg)
        _, features_c = factor_values(x, gate_c, up_c)
        _, features_s = factor_values(x, gate_s, up_s)
        remaining = linear(z.float(), down.float()) - linear(
            z[:, selected].float(), down[:, selected].float()
        )
        down_c, trace_c = solve_depth_adaptive(
            features_c[c_positions],
            remaining[c_positions],
            content,
            targets[c_positions],
            head,
            gain,
            final,
            eps,
            content_cfg,
        )
        terminal_baseline = remaining[s_positions] + linear(features_c[s_positions].float(), down_c.float())
        down_s, trace_s = solve_depth_adaptive(
            features_s[s_positions],
            terminal_baseline,
            terminal,
            targets[s_positions],
            head,
            gain,
            final,
            eps,
            stop_cfg,
        )
        payload_gate, payload_up, payload_down = (
            torch.cat((gate_c, gate_s)),
            torch.cat((up_c, up_s)),
            torch.cat((down_c, down_s), dim=1),
        )
        replay = runner.exact_replay(
            x, z, payload_gate, payload_up, down, selected, payload_down, gain, final, head, eps
        )
        original = physical_logits(x, z, down, gain, final, head, eps)
        probe_data, checks = {}, {}
        for row in lock["rows"]:
            name, group = row["id"], row["group"]
            if group not in ("code_probe", "math_probe"):
                continue
            sx, sz = state([name], "residual"), state([name], "activation")
            base = physical_logits(sx, sz, down, gain, final, head, eps)
            new = runner.exact_replay(
                sx, sz, payload_gate, payload_up, down, selected, payload_down, gain, final, head, eps
            )
            drift = core.physical_measure(base, new, None, cfg)
            probe_data[name] = {
                "group": group,
                **drift,
                "content_circuit": activation_summary(sx, gate_c, up_c),
                "termination_circuit": activation_summary(sx, gate_s, up_s),
            }
            checks[name] = (
                drift["kl_nats"] <= cfg["maximum_noninstruction_kl_nats"]
                and drift["base_first_id"] == drift["edited_first_id"]
            )
        footprint = {
            "content": {
                "on_content": activation_summary(content, gate_c, up_c),
                "on_terminal": activation_summary(terminal, gate_c, up_c),
            },
            "termination": {
                "on_content": activation_summary(content, gate_s, up_s),
                "on_terminal": activation_summary(terminal, gate_s, up_s),
            },
        }
        result = {
            "lock_sha256": sha(runner.LOCK),
            "capture_receipt_sha256": sha(runner.RECEIPT),
            "coverage_sha256": sha(COVERAGE),
            "calibration_input_tokens": coverage["input_tokens_before_candidate"],
            "fitted_if_answers": fitted,
            "channel_ids": selected.tolist(),
            "content_channel_ids": selected[: cfg["content_channels"]].tolist(),
            "terminal_channel_ids": selected[cfg["content_channels"] :].tolist(),
            "selected_original_contribution_fraction": float(score[selected].sum() / score.sum()),
            "protected_fit_ranks": {"content": guard_c, "termination": guard_s},
            "activation_by_phase": footprint,
            "output_solver_steps": {"content": trace_c, "termination": trace_s},
            "training_positions_by_phase": {"content": len(c_positions), "termination": len(s_positions)},
            "anchor_matches_if_token": int((original.argmax(1) == targets).sum()),
            "physical_candidate_matches_if_token": int((replay.argmax(1) == targets).sum()),
            "terminal_training_margin_before": margins(original[s_positions], targets[s_positions]),
            "terminal_training_margin_after": margins(replay[s_positions], targets[s_positions]),
            "independent_noninstruction": probe_data,
            "physical_checks": checks,
            "physical_prefilter_pass": all(checks.values()),
        }
        replacements = (gate.clone(), up.clone(), down.clone())
        replacements[0][selected] = payload_gate
        replacements[1][selected] = payload_up
        replacements[2][:, selected] = payload_down
        result["actual_bf16_squared_displacement"] = {
            key: float((a.float() - b.float()).square().sum(dtype=torch.float64))
            for key, a, b in zip(keys, replacements, (gate, up, down), strict=True)
        }
    if runner.ENERGY.exists() and read_json(runner.ENERGY) != result:
        raise ValueError("the sealed physical two-phase circuit changed on repeated export")
    write_json(runner.ENERGY, result)
    print(
        "physical phase protections",
        checks,
        "training top1",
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
            experiment=(PLAN, runner.ARTIFACTS, runner.ENERGY),
            calibration_input_tokens=result["calibration_input_tokens"],
            checkpoint_base=anchor,
        )


def main():
    cfg = read_json(PLAN)
    verify(SHARED, cfg["shared_swiglu_runner_sha256"])
    verify(SOLVER, cfg["margin_solver_source_sha256"])
    verify(COVERAGE_SOURCE, cfg["format_coverage_source_sha256"])
    spec = spec_from_file_location("swiglu_stop_runner", SHARED)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.STEM = STEM
    runner.PLAN = PLAN
    runner.RUNNER = RUNNER
    runner.LOCK = REPORTS / f"{STEM}_lock.json"
    runner.RECEIPT = REPORTS / f"{STEM}_capture.json"
    runner.ENERGY = REPORTS / f"{STEM}_feasibility.json"
    runner.PROBE = REPORTS / f"{STEM}_natural_probe.json"
    runner.DECISION = REPORTS / f"{STEM}_decision.json"
    runner.ROOT = ROOT
    runner.ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_swiglu_stop")
    runner.CAPTURE = ROOT / "captured_natural_and_forced.pt"
    runner.fit_and_export = partial(fit_and_export, runner)
    runner.main()


if __name__ == "__main__":
    main()
