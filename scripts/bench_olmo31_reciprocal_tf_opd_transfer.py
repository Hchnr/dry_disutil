"""Replay the same frozen reciprocal gain operator on the independent TF-OPD parent."""

import argparse
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from drydistill.generation_report import bootstrap
from scripts import bench_olmo31_tf_opd_formal_reference as reference
from scripts import eval_olmo31_topology_formal as official
from scripts import olmo31_reciprocal_rope_gains as original
from scripts import report_olmo31_tf_opd_formal_reference as comparison
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

ROLE = "tf_opd_reciprocal"
MODEL = reference.MODEL.with_name(ROLE)
RUN = reference.RUN
ROOT = reference.REPORT / "reciprocal_transfer"
SPEC, RECEIPT, LOCK = (ROOT / name for name in ("design.json", "checkpoint.json", "protocol.json"))


def freeze():
    phase = original.checked()
    old = original.read(reference.LOCK)
    parent = original.read(reference.RECEIPT)
    mask = Path(phase["legacy_mask_config"])
    verify(mask, phase["sources"][str(mask)])
    paths = (Path(__file__), original.PLAN, mask, Path(original.__file__), reference.LOCK, reference.RECEIPT)
    plan = {
        "files": {str(path): sha(path) for path in paths}, "weights": parent["weights_sha256"],
        "parent_parameters": old["parameters"], "configuration": parent["config_sha256"],
        "tokenizer": parent["tokenizer_sha256"], "mask": str(mask),
        "method": "Copy the already fixed legacy projection mask and the original reciprocal log-scale rule unchanged. "
                  "Apply it to the ten-trajectory TF-OPD BF16 model. Do not rescale, search layers or use any "
                  "candidates' official predictions during construction. Measure the interaction on the exact "
                  "same original formal prompts with two newly matched physical arms.",
        "cost": "Zero additional tokens, model forwards, or gradients. The independent parent used ten usable "
                "trajectories and 3,628 fitting positions, separate from construction screening.",
    }
    if SPEC.is_file() and original.read(SPEC) != plan:
        raise ValueError("Fixed transfer design changed")
    if not SPEC.is_file():
        SPEC.parent.mkdir(parents=True, exist_ok=True)
        write_json(SPEC, plan)
    return plan


@torch.inference_mode()
def build():
    plan = freeze()
    verify(reference.MODEL / "model.safetensors", plan["weights"])
    verify(reference.MODEL / "config.json", plan["configuration"])
    verify(reference.MODEL / "tokenizer.json", plan["tokenizer"])
    state = load_file(reference.MODEL / "model.safetensors")
    if len(state) != 355 or any(x.dtype != torch.bfloat16 for x in state.values()):
        raise ValueError("The archived parent's real BF16 layout changed")
    legacy = original.read(Path(plan["mask"]))
    effects = {"squared_bf16_shift": [], "changed_coefficients": []}
    allowed = set()
    for i in range(32):
        keys, masks = [], []
        for kind, field in original.PROJECTION_CONFIGS.items():
            key = f"model.layers.{i}.self_attn.{kind}_norm.weight"
            mask = torch.ones_like(state[key], dtype=torch.bool)
            mask[legacy[field][i]["keep"]] = False
            keys.append(key)
            masks.append(mask.view(32, 2, 64).float())
        q, k = masks
        step = (k - q) * (0.5 * np.log(2.0))
        step = 0.5 * (step - step.flip(1))
        step[:, :, :32] = 0.0
        step = step.flatten()
        q0, k0 = (state[key].float() for key in keys)
        first, second = q0 * step.exp(), k0 * (-step).exp()
        if not torch.allclose(first * second, q0 * k0, rtol=4e-7, atol=2e-8):
            raise ValueError("Did not preserve the same-distance diagonal in real-weight precision")
        new = [w.bfloat16() for w in (first, second)]
        shifts = [new_gain.float() - state[key].float() for key, new_gain in zip(keys, new, strict=True)]
        effects["squared_bf16_shift"].append(sum(float(v.square().sum()) for v in shifts))
        effects["changed_coefficients"].append(sum(int(torch.count_nonzero(v)) for v in shifts))
        state.update(dict(zip(keys, new, strict=True)))
        allowed.update(keys)
    number = sum(x.numel() for x in state.values())
    if number != plan["parent_parameters"] or not sum(effects["changed_coefficients"]):
        raise ValueError("The updated physical artifact did not match the expected architecture and effect")
    MODEL.mkdir(parents=True, exist_ok=True)
    for file in reference.MODEL.iterdir():
        if file.name != "model.safetensors":
            copyfile(file, MODEL / file.name)
    temporary = MODEL / "packing.partial"
    path = MODEL / "model.safetensors"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path)
    with safe_open(path, framework="pt") as target, safe_open(reference.MODEL / path.name, framework="pt") as source:
        target_keys = target.keys()
        if set(source.keys()) != set(target_keys) or any(
            not torch.equal(target.get_tensor(key), state[key] if key in allowed else source.get_tensor(key))
            for key in target_keys
        ):
            raise ValueError("Written tensors differ from the exact intended update")
    receipt = {
        "design_sha256": sha(SPEC), "parent_sha256": plan["weights"], "weights_sha256": sha(path),
        "config_sha256": plan["configuration"], "parameters": number, "native_tensors_audited": len(state),
        "total_bf16_squared_shift": sum(effects["squared_bf16_shift"]),
        "total_changed_gain_elements": sum(effects["changed_coefficients"]), "layers": effects,
        "new_fit_input": 0, "new_forwards": 0, "new_backwards": 0, "path": str(MODEL),
    }
    write_json(RECEIPT, receipt)
    print("wrote unchanged-rule TF-OPD child", receipt["weights_sha256"], number, flush=True)


def formal_lock():
    freeze()
    receipt = original.read(RECEIPT)
    verify(SPEC, receipt["design_sha256"])
    base = original.read(reference.LOCK)
    result = {
        **{k: base[k] for k in ("controls", "parameters", "settings", "expected_ids", "prompt_sha256", "bootstrap")},
        "candidates": {ROLE: {"weights_sha256": receipt["weights_sha256"], "receipt_sha256": sha(RECEIPT),
                              "config_sha256": receipt["config_sha256"]}},
        "sources": {str(p): sha(p) for p in (SPEC, RECEIPT, reference.LOCK, Path(official.__file__), Path(__file__))},
    }
    if LOCK.is_file() and original.read(LOCK) != result:
        raise ValueError("Frozen transfer generation inputs changed")
    if not LOCK.is_file():
        write_json(LOCK, result)
    return result


def run(device):
    pin = formal_lock()
    with patch.multiple(official, RUN=RUN, LOCK=LOCK, freeze=lambda: pin), patch.object(
        official.transfer, "ART", MODEL.parent
    ):
        official.run(ROLE, device)


def report():
    plan = formal_lock()
    keys = plan["expected_ids"]
    expected = {(task, id_) for task in comparison.TASKS for id_ in keys[task]}
    raw_new, raw_parent = RUN / f"{ROLE}.json", RUN / f"{reference.ROLE}.json"
    rows = (
        comparison.index_scores(raw_new, LOCK, RECEIPT, expected),
        comparison.index_scores(raw_parent, reference.LOCK, reference.RECEIPT, expected),
    )
    comparisons = {}
    for mode in comparison.MODES:
        values = {
            task: np.array([
                [r[task, id_]["correct"] and (task != "gsm8k" or mode == "raw" or r[task, id_]["finish"] == "eos")
                 for id_ in keys[task]]
                for r in rows
            ], dtype=float)
            for task in comparison.TASKS
        }
        point, draws = bootstrap(values, *plan["bootstrap"])
        comparisons[mode] = {
            "counts_child_then_parent": {task: [int(v) for v in arr.sum(axis=1)] for task, arr in values.items()},
            "changed": {key: paired(point[key][0] - point[key][1], draws[key][0] - draws[key][1]) for key in point},
        }
    write_json(ROOT / "scores.json", {
        "protocol_sha256": sha(LOCK), "raw_sha256": {str(p): sha(p) for p in (raw_new, raw_parent)},
        "local_parent_paired": comparisons,
    })
    print("sealed transfer check", comparisons, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "run":
        run(args.device)
    else:
        {"freeze": freeze, "build": build, "report": report}[args.action]()
