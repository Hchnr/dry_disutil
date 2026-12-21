"""Isolate OLMo 3 32B diagonal FFN scoring and physical layer allocation at one budget."""

import argparse
import fcntl
import gc
import json
from pathlib import Path

import torch
from olmo32b_ffn_diagonal import (
    CHUNK,
    SELF_MASS,
    Marginals,
    attention_marginals,
    attention_stats,
    embedding_marginals,
    ffn_dual,
    ffn_marginals,
    head_diagonal,
    pull_diagonal,
    quadrature,
    swiglu_marginals,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn import FFN_NAMES, export, load_variable_sharded, score_cohorts
from score_olmo32b_gqa_frontier import compare
from score_olmo32b_gqa_frontier import plan as original_protocol
from score_sharded_olmo_qk import PROTOCOL, TASKS, completed, load_sharded, verify_payload
from score_sharded_olmo_qk_holdout import prepare
from tokenizers import Tokenizer

from drydistill import olmo_rope
from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs

PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/query_compact"
CONTROLS = {
    "local_new_widths": {"rule": "local", "widths": "diagonal_dual"},
    "transport_new_widths": {"rule": "transported", "widths": "diagonal_dual"},
    "dual_old_widths": {"rule": "dual", "widths": "grouped"},
}


def references(args, mode):
    if mode == "diagonal_dual":
        return args.diagonal / "diagonal_dual"
    return args.grouped / "grouped"


def overlay_receipt(path):
    return json.loads((path / "overlay.json").read_text())


def freeze(args):
    protocol = original_protocol(args)
    live_design = args.diagonal / "freeze.json"
    public_design = REPORT / "32b_ffn_diagonal_freeze.json"
    base = json.loads((REPORT / "32b_gqa_bounded_axes_results.json").read_text())["holdout"]
    group = json.loads((args.grouped / "summary.json").read_text())
    dual = json.loads((references(args, "diagonal_dual") / "summary.json").read_text())
    if (
        sha256(live_design) != sha256(public_design)
        or not base["all_cohorts_pass"]
        or base["overlay_sha256"] != sha256(args.base_overlay)
        or not dual["holdout"]["all_cohorts_pass"]
        or dual["parameters"] != 31_165_551_616
        or group["parameters"] != dual["parameters"]
    ):
        raise ValueError("Expected the two original physical 3.313229% designs and verified 1.703% Q/K")
    reference_plans = {}
    for mode, receipt in (("diagonal_dual", dual), ("grouped", group["variants"]["grouped"])):
        parent = references(args, mode)
        overlay = parent / "overlay"
        config = overlay_receipt(overlay)
        mask = parent.parent / f"{mode}_mask.safetensors"
        if (
            config["base_overlay_sha256"] != base["overlay_sha256"]
            or sha256(overlay / "overlay.json") != receipt["overlay_sha256"]
            or sha256(mask) != config["mask_sha256"]
            or protocol["source_parameters"] - config["saved_parameters"] != 31_165_551_616
        ):
            raise ValueError(f"Original 32B physical reference changed: {mode}")
        rows = {}
        stages = ("development", "holdout") if mode == "diagonal_dual" else ("development",)
        for stage in stages:
            rows[stage] = {}
            for name in (TASKS if stage == "development" else protocol["holdout"]):
                path = parent / stage / f"{name}.jsonl"
                if not completed(path):
                    raise ValueError(f"Missing frozen paired reference {path}")
                rows[stage][name] = sha256(path)
        reference_plans[mode] = {
            "widths": config["ffn_widths"],
            "mask_sha256": config["mask_sha256"],
            "overlay_sha256": receipt["overlay_sha256"],
            "rows": rows,
        }
    protocol.update(
        {
            "previous_diagonal_design_sha256": sha256(live_design),
            "base_overlay_sha256": base["overlay_sha256"],
            "parameters": 31_165_551_616,
            "controls": CONTROLS,
            "references": reference_plans,
            "decision": (
                "All three controls receive development scores before any follow-up holdout. Each control "
                "independently qualifies for the three unchanged holdouts only if both original development "
                "95% paired PPL ratio upper bounds are <=1.02. The new-width local and transported controls "
                "alter only the channel rule. The old-width dual control alters only layer widths."
            ),
            "rules": {
                "local": "activation second moment times squared local RMS-normalized output direction",
                "transported": "same local direction weighted by late RMS and centered vocabulary metric pullback",
                "dual": "elementwise maximum of unmodified local and transported risks",
            },
        }
    )
    for name in (f"scripts/{Path(__file__).name}", "scripts/olmo32b_ffn_diagonal.py", "scripts/score_olmo32b_ffn.py"):
        protocol["code_sha256"][name] = sha256(PROJECT / name)
    return protocol


def risk_vectors(model):
    residual = embedding_marginals(model.model.embed_tokens.weight, CHUNK)
    traces = []
    for block in model.model.layers:
        mlp = block.mlp
        device = mlp.gate_proj.weight.device
        inputs = Marginals(residual.mean.to(device), residual.variance.to(device))
        mid = attention_marginals(inputs, block)
        gate, up, down = (proj.weight.float() for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        moments = swiglu_marginals(gate, up, mid, *quadrature(device))
        _, residual = ffn_marginals(mid, gate, up, down, moments, block.post_feedforward_layernorm)
        traces.append(((inputs.mean.cpu(), inputs.variance.cpu()), (mid.mean.cpu(), mid.variance.cpu())))
    head = model.lm_head.weight
    tail = Marginals(residual.mean.to(head.device), residual.variance.to(head.device))
    metric = head_diagonal(head, tail, model.model.norm)
    scores = []
    for block, (before, after) in zip(reversed(model.model.layers), reversed(traces), strict=True):
        device = block.mlp.gate_proj.weight.device
        inputs = Marginals(*(x.to(device) for x in before))
        mid = Marginals(*(x.to(device) for x in after))
        local, transported, metric = ffn_dual(mid, block, metric.to(device))
        if not torch.isfinite(local).all() or not torch.isfinite(transported).all():
            raise ValueError("Nonfinite diagonal FFN risk")
        scores.append((local.cpu(), transported.cpu()))
        transform, mean, variance = attention_stats(inputs, block)
        metric = pull_diagonal(transform, mean, variance, metric, block.post_attention_layernorm, SELF_MASS)
    local, transported = map(torch.stack, zip(*reversed(scores), strict=True))
    return {"local": local, "transported": transported, "dual": torch.maximum(local, transported)}


def select(risk, widths):
    ranks = risk.argsort(dim=1, stable=True)
    mask = torch.zeros_like(risk, dtype=torch.bool)
    for i, (order, width) in enumerate(zip(ranks, widths, strict=True)):
        mask[i, order[: risk.shape[1] - width]] = True
    return mask


def build_masks(args, protocol):
    model = load_sharded(args.source, protocol["devices"], protocol["split_at"], args.base_overlay.parent)
    anchor_parameters = sum(p.numel() for p in model.parameters())
    shape = model.config.hidden_size
    scores = risk_vectors(model)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    masks = {
        name: load_file(references(args, name).parent / f"{name}_mask.safetensors")["remove"]
        for name in protocol["references"]
    }
    expected_widths = protocol["references"]["diagonal_dual"]["widths"]
    replay = select(scores["dual"], expected_widths)
    if not masks["diagonal_dual"].equal(replay):
        raise ValueError("Weight-only dual risk did not reproduce the original physical mask exactly")
    for name, control in CONTROLS.items():
        widths = protocol["references"][control["widths"]]["widths"]
        masks[name] = select(scores[control["rule"]], widths)
        mask_path = args.output / f"{name}_mask.safetensors"
        save_file({"remove": masks[name]}, mask_path)
        parameters = anchor_parameters - int(masks[name].sum()) * 3 * shape
        if parameters != protocol["parameters"]:
            raise ValueError("The attribution control changed the physical parameter budget")
        save(
            args.output / f"{name}_profile.json",
            {
                "expected_parameters": parameters,
                "mask_sha256": sha256(mask_path),
                "layers": [{"layer": i + 1, "width": width} for i, width in enumerate(widths)],
            },
        )
    shared = {
        first: {second: int((a & b).sum()) for second, b in masks.items()} for first, a in masks.items()
    }
    save(
        args.output / "selection.json",
        {
            "protocol_sha256": sha256(args.output / "freeze.json"),
            "original_dual_replayed_exactly": True,
            "deleted_channels_shared": shared,
            "widths_changed_new_vs_old": sum(
                a != b
                for a, b in zip(expected_widths, protocol["references"]["grouped"]["widths"], strict=True)
            ),
            "variants": {
                name: {
                    "mask_sha256": sha256(args.output / f"{name}_mask.safetensors"),
                    "profile_sha256": sha256(args.output / f"{name}_profile.json"),
                }
                for name in CONTROLS
            },
        },
    )


def audit_overlay(anchor_path, overlay, config):
    anchor = overlay_receipt(anchor_path)
    counts = {"identical_qk_bf16": 0, "sliced_ffn_bf16": 0}
    for i, width in enumerate(config["ffn_widths"]):
        shard = f"layer-{i + 1:02d}.safetensors"
        with safe_open(anchor_path / shard, framework="pt") as a, safe_open(overlay / shard, framework="pt") as b:
            anchor_keys = set(a.keys())
            for key in anchor_keys:
                first, second = a.get_tensor(key), b.get_tensor(key)
                if first.dtype != torch.bfloat16 or second.dtype != torch.bfloat16 or not first.equal(second):
                    raise ValueError(f"Changed BF16 Q/K anchor tensor {key}")
                counts["identical_qk_bf16"] += 1
            for key in set(b.keys()) - anchor_keys:
                side = key.rsplit(".", 2)[1].removesuffix("_proj")
                tensor = b.get_tensor(key)
                axis = 1 if side == "down" else 0
                if side not in FFN_NAMES or tensor.dtype != torch.bfloat16 or tensor.shape[axis] != width:
                    raise ValueError(f"Unexpected physical FFN tensor {key}")
                counts["sliced_ffn_bf16"] += 1
    if counts["identical_qk_bf16"] != len(anchor["replacement_index"]):
        raise ValueError("The physical Q/K audit did not cover every anchor weight")
    return counts


def fixed_overlay(args, protocol, selection, name):
    profile = args.output / f"{name}_profile.json"
    mask = args.output / f"{name}_mask.safetensors"
    if {"profile_sha256": sha256(profile), "mask_sha256": sha256(mask)} != selection["variants"][name]:
        raise ValueError("Changed locked zero-token attribution mask")
    cfg = argparse.Namespace(**{**vars(args), "output": args.output / name, "profile": profile, "mask": mask})
    overlay = cfg.output / "overlay"
    if not (overlay / "overlay.json").exists():
        export(cfg, protocol, overlay)
    content = overlay_receipt(overlay)
    if (
        content["mask_sha256"] != sha256(mask)
        or content["base_overlay_sha256"] != protocol["base_overlay_sha256"]
        or content["ffn_widths"] != protocol["references"][CONTROLS[name]["widths"]]["widths"]
    ):
        raise ValueError("Changed locked physical student widths or anchors")
    return cfg, overlay


def paired(args, protocol, output, stage, reference):
    result = {}
    for label, digest in protocol["references"][reference]["rows"].get(stage, {}).items():
        before = references(args, reference) / stage / f"{label}.jsonl"
        if sha256(before) != digest:
            raise ValueError(f"Changed original paired comparison rows {before}")
        result[label] = compare(before, output / stage / before.name)
    return result


@torch.inference_mode()
def run(args, protocol):
    for name, digest in protocol["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed original official source file {name}")
    verify_payload(args.source, protocol["source_weights"])
    selection_path = args.output / "selection.json"
    if not selection_path.exists():
        build_masks(args, protocol)
    selection = json.loads(selection_path.read_text())
    if selection["protocol_sha256"] != sha256(args.output / "freeze.json"):
        raise ValueError("The masks did not come from the frozen protocol")
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    results = {name: {} for name in CONTROLS}
    for stage in ("development", "holdout"):
        if stage == "development":
            batches = {
                name: (task_inputs(folder, name, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
                for name, folder in TASKS.items()
            }
        elif any(row["development"]["all_cohorts_pass"] for row in results.values()):
            batches = {name: (prepare(spec, tokenizer), spec) for name, spec in protocol["holdout"].items()}
        for name, outcome in results.items():
            if stage == "holdout" and not outcome["development"]["all_cohorts_pass"]:
                continue
            cfg, overlay = fixed_overlay(args, protocol, selection, name)
            if stage == "development":
                audit = audit_overlay(args.base_overlay.parent, overlay, overlay_receipt(overlay))
                outcome.update({"audit": audit, "overlay_sha256": sha256(overlay / "overlay.json")})
            print("Scoring fixed 32B FFN control", stage, name, flush=True)
            model = load_variable_sharded(args.source, protocol["devices"], protocol["split_at"], overlay)
            count = sum(p.numel() for p in model.parameters())
            if count != protocol["parameters"]:
                raise ValueError("Unexpected real BF16 student parameter count")
            outcome["parameters"] = count
            with olmo_rope.olmo_layer_rope(model):
                outcome[stage] = score_cohorts(model, tokenizer, cfg, protocol, stage, batches)
            outcome[f"{stage}_paired"] = {
                ref: paired(args, protocol, cfg.output, stage, ref)
                for ref in protocol["references"]
                if stage in protocol["references"][ref]["rows"]
            }
            save(cfg.output / "summary.json", outcome)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        save(args.output / f"{stage}.json", results)
    save(args.output / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "development", "holdout", "base-overlay", "diagonal", "grouped", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    freeze_path = args.output / "freeze.json"
    with (args.output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = freeze(args)
        if freeze_path.exists() and json.loads(freeze_path.read_text()) != protocol:
            raise ValueError("The 32B diagonal control protocol changed after preregistration")
        if not freeze_path.exists():
            save(freeze_path, protocol)
        if not args.freeze_only:
            run(args, protocol)
