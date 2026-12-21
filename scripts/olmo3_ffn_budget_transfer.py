"""Transfer a fixed number of Q/K projection rows to FFN width at equal total size."""

import argparse
import gc
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from olmo2_ffn_gaussian_fold import apply_layer
from olmo3_ffn_position_marginals import audit_output, frozen_plan, measure
from query_layered_frontier import write_student
from query_plane_frontier import run as export_query
from report_query_frontier import relative, save
from report_query_layered_ffn_holdout import checked_scores

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump

REPORT = Path("reports/query_compact/olmo3_position_budget_transfer")


@torch.inference_mode()
def export(args):
    plan = frozen_plan(args.plan)
    teacher = Path(plan["teacher"])
    anchor = Path(plan["anchor"])
    target = Path(plan["candidate"])
    if target.exists() or anchor.exists():
        raise ValueError("Use new output paths for the Q/K anchor and combined student")
    reference = Path(plan["reference_anchor"])
    original = json.loads((reference / "mapping.json").read_text())
    started = time.perf_counter()
    export_query(SimpleNamespace(source=teacher, output=anchor, device=args.device,
                                 net_rows=plan["net_qk_rows"], rank=original["rms_rank"],
                                 rms_guard=original["rms_guard"], moment_prior=original["moment_prior_mix"],
                                 head_output=original["head_output_weight"], phase_context=original["phase_context"],
                                 seed=original["seed"]))
    before = json.loads((reference / "config.json").read_text())
    config = json.loads((anchor / "config.json").read_text())
    restored, newly_removed = 0, 0
    for name in ("compact_query", "compact_key"):
        for old, new in zip(before[name], config[name], strict=True):
            new_rows, old_rows = set(new["keep"]), set(old["keep"])
            restored += len(new_rows - old_rows)
            newly_removed += len(old_rows - new_rows)
    if restored - newly_removed != original["net_removed_qk_rows"] - plan["net_qk_rows"]:
        raise ValueError("Row transfer does not have the planned exact size")

    torch.set_float32_matmul_precision("high")
    model = load_checkpoint(teacher, args.device)
    layers = measure(model, plan, args.device)
    torch.cuda.synchronize(args.device)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    config["intermediate_sizes"] = [plan["width"] - row["cut"] for row in layers]
    state = read_weights(anchor)
    for i, layer in enumerate(layers):
        apply_layer(state, i, {"removed": layer["removed"]["first_body"], "folds": []})
    count = sum(tensor.numel() for tensor in state.values())
    if count != plan["parameters"]:
        raise ValueError("Transfer student and reference budgets differ")
    fingerprint = write_student(state, config, teacher, target)
    diagnostics = audit_output(anchor / "model.safetensors", target / "model.safetensors", layers, "first_body")
    manifest = {"parameters": count, "original_parameters": plan["teacher_parameters"],
                "model_sha256": fingerprint, "plan_sha256": sha256(args.plan),
                "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
                "restored_qk_rows": restored, "newly_removed_qk_rows": newly_removed,
                "ffn_removed_channels": sum(row["cut"] for row in layers), "physical_audit": diagnostics,
                "construction_seconds": time.perf_counter() - started}
    dump(target / "mapping.json", manifest)
    dump(args.plan.parent / "construction.json", {"artifact": manifest, "layers": layers})
    print(target, count, restored, newly_removed, flush=True)


def summarize(args):
    plan = frozen_plan(args.plan)
    protocol = json.loads(Path(plan["validation_protocol"]).read_text())
    target = Path(plan["candidate"])
    manifest = json.loads((target / "mapping.json").read_text())
    if manifest["plan_sha256"] != sha256(args.plan) or manifest["model_sha256"] != sha256(target / "model.safetensors"):
        raise ValueError("The transfer checkpoint differs from its construction receipt")
    if args.action == "development":
        protocol["cohorts"] = plan["development"]
        arms = {"transfer": plan["candidate"], "first_body": plan["reference_candidate"]}
    else:
        registered = json.loads((args.plan.parent / "development_decision.json").read_text())
        if not registered["admitted"] or registered["plan_sha256"] != sha256(args.plan):
            raise ValueError("Only the frozen admitted candidate can enter holdout")
        arms = {"transfer": plan["candidate"]}
    protocol["models"] = {"teacher": plan["teacher"], **arms}
    frozen = dict(plan["checksums"])
    for name in protocol["models"].values():
        for file in Path(name).iterdir():
            if file.name in ("tokenizer.json", "config.json", "source.json", "mapping.json"):
                frozen.setdefault(str(file), sha256(file))
    frozen[str(target / "model.safetensors")] = manifest["model_sha256"]
    frozen[plan["reference_candidate"] + "/model.safetensors"] = plan["reference_weights_sha256"]
    summary, per_document = [], []
    for group, spec in protocol["cohorts"].items():
        scores, counts = checked_scores(protocol, group, spec, args.data, frozen)
        if any(counts[label] != plan["parameters"] for label in arms):
            raise ValueError("Mismatched physical parameter count")
        contrasts = [(name, "teacher") for name in arms]
        if "first_body" in arms:
            contrasts.append(("transfer", "first_body"))
        for name, baseline in contrasts:
            ppl, change, low, high = relative(scores[name], scores[baseline])
            summary.append({"cohort": group, "name": name, "reference": baseline, "ppl": ppl,
                            "change_percent": change, "lower": low, "upper": high})
        per_document.extend({"cohort": group, "name": alias, **row} for alias, rows in scores.items() for row in rows)
    save(args.plan.parent / f"{args.action}.csv", summary)
    save(args.plan.parent / f"{args.action}_per_document.csv", per_document)
    passed = all(row["upper"] <= 2 for row in summary if row["name"] == "transfer" and row["reference"] == "teacher")
    dump(args.plan.parent / f"{args.action}_decision.json", {"plan_sha256": sha256(args.plan), "admitted": passed})
    print("passed", passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "development", "holdout"))
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    (export if args.action == "export" else summarize)(args)
