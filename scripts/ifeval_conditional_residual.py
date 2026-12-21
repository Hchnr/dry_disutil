"""Transfer whole IF branch effects into dormant channels on natural anchor states."""

import argparse
import gc
import json
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from drydistill.fusion_export import Weights, ffn_keys
from drydistill.generation import prompt
from scripts import ifeval_instruction_branch as source
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_rollout_margin as core
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json
from scripts.ifeval_swiglu_format import fit_gate_up

STEM = "ifeval_conditional_residual"
PLAN = Path(f"configs/{STEM}.json")
RUNNER = Path(f"scripts/{STEM}.py")
LOCK = REPORTS / f"{STEM}_lock.json"
RECEIPT = REPORTS / f"{STEM}_capture.json"
ENERGY = REPORTS / f"{STEM}_geometry.json"
PROBE = REPORTS / f"{STEM}_probe.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/conditional_residual")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_conditional_residual")
CAPTURE = ROOT / "student_states.pt"


def effective_plan(cfg):
    verify(source.RUNNER, cfg["anchor_verification_source_sha256"])
    verify("scripts/ifeval_swiglu_format.py", cfg["shared_swiglu_runner_sha256"])
    verify(REPORTS / "ifeval_swiglu_stop_decision.json", cfg["preceding_stop_decision_sha256"])
    verify(REPORTS / "ifeval_swiglu_stop_behavior.json", cfg["preceding_stop_behavior_sha256"])
    return source.effective_plan(cfg)


def verify_lock(cfg):
    plan = effective_plan(cfg)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(RUNNER, lock["runner_sha256"])
    verify("configs/generation.json", lock["generation_sha256"])
    verify(lock["tokenizer"]["path"], lock["tokenizer"]["sha256"])
    verify("scripts/humaneval_sandbox.py", lock["code_checker_sha256"])
    return plan, lock


def freeze(cfg):
    from tokenizers import Tokenizer

    plan = effective_plan(cfg)
    for folder in ("configs", "data"):
        branch.bind_path(ROOT / folder, Path(folder))
    for ref in (cfg["anchor"], plan["whole_layer_reference"]):
        for folder in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / folder / ref, branch.ROOT / folder / ref)
        branch.bind_path(ARTIFACTS / ref, branch.ARTIFACTS / ref)
    if LOCK.exists():
        verify_lock(cfg)
        return
    direct = read_json(DIRECT_CONFIG)
    generate = read_json(Path("configs/generation.json"))
    vocab = Path(direct["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab, direct["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab))
    items = cfg["fit_samples"] + cfg["probes"]
    overlap = audit_overlap(
        [
            {
                "format": r["prompt"],
                "plain": r["prompt"],
                "response": " ".join(r.get("tests", [])) + " " + r.get("reference", ""),
            }
            for r in items
        ],
        direct,
    )
    query = [{"key": row["id"], "prompt": row["prompt"]} for row in items if row["group"].startswith("if_")]
    _, examples = branch.pinned_runner().prompts(query, direct["tokenizer"], direct["generation"])
    chats = {row["key"]: ids for row, ids, _ in examples}
    tokenized = []
    for item in items:
        group = item["group"]
        ids = chats.get(item["id"])
        if ids is None:
            text = item["prompt"]
            if group == "math_fit":
                text, _ = prompt({"task": "gsm_diag", "question": text}, generate)
            ids = tokenizer.encode(text, add_special_tokens=False).ids
        limit = {
            "if_fit": cfg["instruction_capture_steps"],
            "code_fit": cfg["guard_capture_steps"],
            "math_fit": cfg["guard_capture_steps"],
            "if_probe": cfg["instruction_probe_steps"],
            "code_probe": cfg["code_probe_steps"],
        }[group]
        tokenized.append({**item, "ids": ids, "steps": limit})
    cap = sum(len(r["ids"]) + r["steps"] - 1 for r in tokenized if r["group"].endswith("_fit"))
    if (
        len({row["id"] for row in tokenized}) != len(tokenized)
        or not 0 < cap <= cfg["synthetic_input_token_cap"]
    ):
        raise ValueError(f"fit inputs repeat IDs or exceed the frozen construction budget: {cap}")
    if {row["id"] for row in cfg["fit_samples"]} & {row["id"] for row in cfg["probes"]}:
        raise ValueError("a held-back probe entered fitting")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "runner_sha256": sha(RUNNER),
            "generation_sha256": sha("configs/generation.json"),
            "code_checker_sha256": sha("scripts/humaneval_sandbox.py"),
            "layers_zero_based": plan["layers_zero_based"],
            "tokenizer": {"path": str(vocab), "sha256": sha(vocab)},
            "stops": generate["stops"],
            "maximum_construction_input_tokens": cap,
            "overlap": overlap,
            "rows": tokenized,
        },
    )
    print("frozen maximum construction model-input tokens", cap, flush=True)


def capture(cfg, device):
    import torch

    from drydistill.olmo_rope import olmo_layer_rope

    _, lock = verify_lock(cfg)
    if RECEIPT.exists():
        receipt = read_json(RECEIPT)
        verify(LOCK, receipt["lock_sha256"])
        verify(CAPTURE, receipt["capture_sha256"])
        return
    with (ROOT / "construction.reserved").open("x", encoding="utf-8"):
        pass
    model = core.load_model(branch.ARTIFACTS / cfg["anchor"], device)
    snapshots, observed = {}, {}

    def store(_module, args, key):
        snapshots[key] = args[0].detach()

    with ExitStack() as stack, torch.inference_mode(), olmo_layer_rope(model):
        for layer in lock["layers_zero_based"]:
            mlp = model.model.layers[layer].mlp
            for module, name in ((mlp, f"input.{layer}"), (mlp.down_proj, f"product.{layer}")):
                stack.enter_context(
                    module.register_forward_pre_hook(lambda mod, args, key=name: store(mod, args, key))
                )
        used = 0
        for row in lock["rows"]:
            if row["group"].endswith("_fit"):
                output, count = core.rollout(model, row, lock["stops"], snapshot=snapshots)
                observed[row["id"]] = {"states": output["states"], "token_ids": output["token_ids"]}
                used += count
    if not 0 < used <= lock["maximum_construction_input_tokens"]:
        raise ValueError("the actual fitting input exceeded its frozen maximum")
    pending = CAPTURE.with_suffix(".pending")
    torch.save(observed, pending)
    pending.replace(CAPTURE)
    write_json(
        RECEIPT,
        {
            "lock_sha256": sha(LOCK),
            "capture_sha256": sha(CAPTURE),
            "actual_construction_input": used,
            "calls": len(observed),
            "full_teacher_model_forwards_for_fit": 0,
        },
    )
    print("observed anchored natural input states", used, flush=True)


def residual_fit(features, target, relative_ridge):
    import torch

    z, desired = features.double(), target.double()
    gram = z.T @ z
    ridge = relative_ridge * gram.diag().mean()
    if not ridge > 0:
        raise ValueError("the conditional circuit has no usable input direction")
    return torch.linalg.solve(
        gram + ridge * torch.eye(len(gram), device=z.device, dtype=z.dtype), z.T @ desired
    ).T.bfloat16()


def measured_transfer(x, z, base, donor, updated, chosen, gain, eps):
    from torch.nn.functional import linear, silu

    original = core.rms(linear(z, base[2]), gain, eps).double()
    reference = core.rms(
        linear(silu(linear(x, donor[0])) * linear(x, donor[1]), donor[2]), gain, eps
    ).double()
    mixed = z.clone()
    gate = linear(x, updated[0][chosen])
    mixed[:, chosen] = silu(gate) * linear(x, updated[1][chosen])
    edited = core.rms(linear(mixed, updated[2]), gain, eps).double()
    shift = edited - original
    wanted = reference - original
    energy = wanted.square().sum().clamp_min(1e-30)
    return {
        "positions": len(x),
        "mean_gate": float(gate.float().mean()),
        "nonpositive_gate_positions": int((gate[:, 0] <= 0).sum()),
        "relative_squared_error_to_donor": float((shift - wanted).square().sum() / energy),
        "signed_donor_effect_fraction": float((shift * wanted).sum() / energy),
        "relative_edit_energy": float(shift.square().sum() / energy),
    }


def export(cfg, device):
    import torch
    from torch.nn.functional import linear, silu

    plan, lock = verify_lock(cfg)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    records = torch.load(CAPTURE, weights_only=True, map_location="cpu")
    code, teacher = sources(plan)
    anchor = Weights(branch.ARTIFACTS / cfg["anchor"])
    positive = [row["id"] for row in lock["rows"] if row["group"] == "if_fit"]
    negative = [row["id"] for row in lock["rows"] if row["group"] in ("code_fit", "math_fit")]
    changes, layers = {}, {}
    with torch.inference_mode():
        for layer in lock["layers_zero_based"]:
            keys = ffn_keys(layer)
            a = tuple(anchor.tensor(key, device) for key in keys)
            t = tuple(teacher.tensor(key, device) for key in keys)
            gain = anchor.tensor(f"model.layers.{layer}.post_feedforward_layernorm.weight", device)
            eps = anchor.cfg["rms_norm_eps"]

            def state(names, key, level=layer):
                return torch.cat([records[name]["states"][f"{key}.{level}"] for name in names]).to(device)

            x, g = state(positive, "input"), state(negative, "input")
            z, z_g = state(positive, "product"), state(negative, "product")
            old_contribution = (z.float().square().mean(0) + z_g.float().square().mean(0)) * a[
                2
            ].float().square().sum(0)
            chosen = old_contribution.argsort(stable=True)[: cfg["selected_channels"]].sort().values
            gate, up, guard_rank = fit_gate_up(x, g, cfg)
            donor_raw = linear(silu(linear(x, t[0])) * linear(x, t[1]), t[2]).float()
            anchor_raw = linear(z, a[2]).float()
            removal = linear(z[:, chosen].float(), a[2][:, chosen].float())
            down = residual_fit(
                silu(linear(x, gate)) * linear(x, up), donor_raw - anchor_raw + removal, cfg["down_ridge"]
            )
            actual = tuple(value.clone() for value in a)
            actual[0][chosen], actual[1][chosen], actual[2][:, chosen] = gate, up, down
            signal = measured_transfer(x, z, a, t, actual, chosen, gain, eps)
            guard = measured_transfer(g, z_g, a, t, actual, chosen, gain, eps)
            layers[str(layer)] = {
                "channels": chosen.tolist(),
                "guard_rank": guard_rank,
                "original_selected_contribution_fraction": float(
                    old_contribution[chosen].sum() / old_contribution.sum()
                ),
                "instruction_fit": signal,
                "code_math_fit": guard,
            }
            changes.update({key: w.cpu() for key, w in zip(keys, actual, strict=True)})
            print(
                "layer",
                layer,
                "instruction residual retained",
                signal["signed_donor_effect_fraction"],
                "protected energy",
                guard["relative_edit_energy"],
                flush=True,
            )
    report = {
        "lock_sha256": sha(LOCK),
        "capture_receipt_sha256": sha(RECEIPT),
        "calibration_input_tokens": receipt["actual_construction_input"],
        "layers": layers,
    }
    if ENERGY.exists() and read_json(ENERGY) != report:
        raise ValueError("the sealed conditional branch differs from the previous export")
    write_json(ENERGY, report)
    branch.write_checkpoint(
        cfg["candidate"],
        code,
        teacher,
        changes,
        report,
        experiment=(PLAN, ARTIFACTS, ENERGY),
        calibration_input_tokens=report["calibration_input_tokens"],
        checkpoint_base=anchor,
    )


def contains_words(text, expected):
    return set(expected) <= set(re.findall(r"\w+", text.casefold()))


def strict_instruction(text, rule):
    text = text.strip()
    match rule["kind"]:
        case "json":
            try:
                return json.loads(text) == rule["expected"]
            except (json.JSONDecodeError, TypeError):
                return False
        case "numbered":
            lines = text.splitlines()
            return len(lines) == len(rule["values"]) and all(
                line.startswith(f"{i}. ") and contains_words(line, values)
                for i, (line, values) in enumerate(zip(lines, rule["values"], strict=True), 1)
            )
        case "sections":
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) != 4:
                return False
            return all(
                lines[2 * i] == heading
                and contains_words(lines[2 * i + 1], rule["values"][i])
                and any(contains_words(lines[2 * i + 1], [word]) for word in rule["alternatives"][i])
                and len(re.findall(r"[.!?]+", lines[2 * i + 1])) == 1
                for i, heading in enumerate(rule["headings"])
            )
        case "words":
            return (
                len(re.findall(r"\w+", text)) == rule["count"]
                and contains_words(text, rule["required"])
                and len(re.findall(r"[.!?]+", text)) == 1
                and text.endswith((".", "!", "?"))
            )
        case _:
            raise ValueError(f"unregistered instruction probe: {rule['kind']}")


def code_verdict(text, row, location):
    from scripts.humaneval_sandbox import check_candidate

    tests = "def check(f):\n    " + "\n    ".join(row["tests"]) + "\n"
    test = {"prompt": row["signature"], "entry_point": row["entry"], "test": tests}
    content = re.split(r"\n(?:assert |# Example|if __name__|print\(|\x60\x60\x60)", text, maxsplit=1)[0]
    return check_candidate(content, test, location)


def probe(cfg, device):
    import torch
    from tokenizers import Tokenizer

    from drydistill.olmo_rope import olmo_layer_rope
    from scripts.ifeval_layer_gate_restore import verify_exact_checkpoint
    from scripts.ifeval_run import final_response

    plan, lock = verify_lock(cfg)
    path = ARTIFACTS / cfg["candidate"]
    verify(ENERGY, read_json(path / "fusion.json")["branch_energy_sha256"])
    entered = read_json(ENERGY)
    verify(LOCK, entered["lock_sha256"])
    if PROBE.exists():
        verify(path / "fusion.json", read_json(PROBE)["candidate_manifest_sha256"])
        return
    anchor = Weights(branch.ARTIFACTS / cfg["anchor"])
    candidate = Weights(path)
    keys = {key for layer in plan["layers_zero_based"] for key in ffn_keys(layer)}
    _, unchanged, total = verify_exact_checkpoint(path, anchor, candidate, keys, ENERGY)
    for layer in plan["layers_zero_based"]:
        chosen = entered["layers"][str(layer)]["channels"]
        if len(set(chosen)) != cfg["selected_channels"]:
            raise ValueError("candidate changed the selected channel budget")
        preserved = torch.ones(anchor.cfg["intermediate_size"], dtype=torch.bool)
        preserved[chosen] = False
        for side, key in enumerate(ffn_keys(layer)):
            axis = (slice(None), preserved) if side == 2 else preserved
            a, b = (w.tensor(key, "cpu")[axis] for w in (anchor, candidate))
            if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                raise ValueError(f"unexpected modified channels in {key}")
    tokenizer = Tokenizer.from_file(lock["tokenizer"]["path"])
    held = [r for r in lock["rows"] if r["group"].endswith("_probe")]
    results, tokens = {}, {}
    with TemporaryDirectory() as scratch:
        for row in held:
            if row["group"] == "code_probe" and code_verdict(row["reference"], row, Path(scratch)) != "pass":
                raise ValueError(f"frozen code reference does not pass its known tests: {row['id']}")
        with (ROOT / "independent_probe.reserved").open("x", encoding="utf-8"):
            pass
        for name, weights in (
            ("anchor", anchor.path),
            ("candidate", path),
            ("teacher", Path("data/models") / cfg["teacher"]),
        ):
            model = core.load_model(weights, device)
            rows, counter = {}, 0
            with torch.inference_mode(), olmo_layer_rope(model):
                for row in held:
                    if name == "teacher" and row["group"] == "code_probe":
                        continue
                    trace, used = core.rollout(model, row, lock["stops"])
                    counter += used
                    ids = trace["token_ids"]
                    ended = ids[-1] in lock["stops"]
                    text = tokenizer.decode(ids[:-1] if ended else ids, skip_special_tokens=False)
                    if row["group"] == "if_probe":
                        final, _ = final_response(text, "</think>", direct=True)
                        status = {
                            "generation": text,
                            "eos": ended,
                            "correct": ended and strict_instruction(final, row["rule"]),
                        }
                    else:
                        verdict = code_verdict(text, row, Path(scratch))
                        status = {
                            "generation": text,
                            "eos": ended,
                            "correct": verdict == "pass",
                            "execution_verdict": verdict,
                        }
                    rows[row["id"]] = {"group": row["group"], "output_tokens": len(ids), **status}
            results[name], tokens[name] = rows, counter
            del model
            gc.collect()
            torch.cuda.empty_cache()
    totals = {
        sid: {
            group: sum(row["correct"] for row in rows.values() if row["group"] == group)
            for group in ("if_probe", "code_probe")
        }
        for sid, rows in results.items()
    }
    regain = totals["candidate"]["if_probe"] - totals["anchor"]["if_probe"]
    preserve = all(
        not row["correct"] or results["candidate"][key]["correct"]
        for key, row in results["anchor"].items()
        if row["group"] == "code_probe"
    )
    gate = (
        totals["candidate"]["if_probe"] >= cfg["minimum_instruction_probe_passes"]
        and regain >= cfg["minimum_instruction_probe_gain"]
        and totals["anchor"]["code_probe"] >= cfg["minimum_anchor_code_passes"]
        and preserve
    )
    write_json(
        PROBE,
        {
            "candidate_manifest_sha256": sha(path / "fusion.json"),
            "physical_report_sha256": sha(ENERGY),
            "independent_evaluation_input_tokens": tokens,
            "construction_input_tokens": entered["calibration_input_tokens"],
            "unchanged_whole_tensors_bytewise": unchanged,
            "parameters": total,
            "totals": totals,
            "candidate_preserves_every_anchor_code_pass": preserve,
            "rows": results,
            "allowed_to_run_original_diagnostics": gate,
        },
    )
    print("strict multi-constraint and execution gate", totals, gate, flush=True)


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
        probe(cfg, args.device)
    else:
        plan, _ = verify_lock(cfg)
        precedent = read_json(PROBE)
        verify(ENERGY, precedent["physical_report_sha256"])
        verify(ARTIFACTS / cfg["candidate"] / "fusion.json", precedent["candidate_manifest_sha256"])
        if not precedent["allowed_to_run_original_diagnostics"]:
            raise ValueError("independent strict multi-constraint and executable code gate did not pass")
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
