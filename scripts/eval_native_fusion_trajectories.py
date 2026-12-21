"""Compare stock-size fusion with and without attenuation on a successful topology."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from query_layered_frontier import write_student
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.query_compact import PROJECTION_CONFIGS, read_weights
from scripts import eval_olmo31_topology_formal as topology_formal
from scripts import eval_rebalanced_fusion_formal as original
from scripts import olmo_swiglu_function_arithmetic as arithmetic
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

NAME = "olmo_native_fusion_trajectories"
REPORT = REPORTS / NAME
WORK = Path("results/ifeval_fusion") / NAME
ART = Path("/tmp/dry_disutil_20261218") / NAME
LOCK = REPORT / "protocol.json"
PARAMETERS = 7_298_011_136
COMPACT = original.TARGET
MASKS = original.budget.REPORT / "ffn128.json"
MODELS = {
    "additive31": arithmetic.MODELS["control"],
    "lift_legacy": ART / "lift_legacy",
    "lift_current": ART / "lift_current",
}
PARENTS = {
    "lift_legacy": original.budget.energy.DENSE,
    "lift_current": topology_formal.transfer.SOURCE["fused31"],
}
FFN_ATTENUATION = 0.25
QK_ATTENUATION = 0.5


def freeze():
    if LOCK.is_file():
        plan = read_json(LOCK)
        for file, digest in plan["sources"].items():
            verify(Path(file), digest)
        return plan
    base = read_json(original.REFERENCE)
    common = base["common_settings"]
    roots = original.cached_paths(base)
    roots["dense31"] = topology_formal.transfer.revision.OUTPUTS / topology_formal.transfer.revision.STUDENT
    controls = {}
    for role, folder in roots.items():
        raw = folder / "formal.jsonl"
        verify(raw, read_json(folder / "formal.done.json")["sha256"])
        cfg = read_json(folder / "formal.config.json")
        if {k: v for k, v in cfg.items() if k not in ("name", "model_hash")} != common:
            raise ValueError(f"Inconsistent formal settings for {role}")
        controls[role] = {str(folder / f): sha(folder / f)
                          for f in ("formal.jsonl", "formal.done.json", "formal.config.json")}
    _, digest, cases = topology_formal.prompt_batches(common, base["expected_ids"])
    if digest != base["prompt_token_sequences_sha256"]:
        raise ValueError("Canonical formal prompt IDs changed")
    manifest_paths = (arithmetic.REPORT / "control.json", *(p / "fusion.json" for p in PARENTS.values()))
    for path in (MODELS["additive31"], *PARENTS.values()):
        native = Tokenizer.from_file(str(path / "tokenizer.json"))
        if any(ids != native.encode(text, add_special_tokens=False).ids for _, ids, _, text in cases):
            raise ValueError(f"Prompt token IDs differ at {path}")
    expected_mask = read_json(MASKS)
    verify(COMPACT / "config.json", expected_mask["config_sha256"])
    verify(original.budget.LOCK, expected_mask["protocol_sha256"])
    sources = (Path(__file__), original.REFERENCE, MASKS, original.budget.LOCK, COMPACT / "config.json",
               Path(generation.__file__), *(p / "tokenizer.json" for p in (*PARENTS.values(), MODELS["additive31"])),
               arithmetic.PLAN, arithmetic.REPORT / "scores.json", *manifest_paths)
    plan = {"sources": {str(p): sha(p) for p in sources}, "controls": controls, "expected_ids": base["expected_ids"],
            "common": common, "prompt_sha256": digest, "parameters": PARAMETERS,
            "bootstrap": [base["bootstrap_reps"], base["bootstrap_seed"]],
            "weights": {"ffn_deleted_column_scale": FFN_ATTENUATION, "qk_deleted_gain_scale": QK_ATTENUATION},
            "mapping": "Both lifts keep all full Q/K projections and original RMS energy, all gate/up matrices, "
                       "and original native stock architecture. Use old FFN128 geometry only to attenuate affected "
                       "down columns and Q/K gains. All source coordinates present before lifting remain active. "
                       "Neither build uses new input tokens, teacher passes or backward. Control is previously frozen "
                       "Code3.1+Math-Base FFN addition, evaluated at official scale without new fitting.",
            "inference": "All three evaluated on the prespecified full GSM8K and executable HumanEval. Compare "
                         "to the strongest source teacher per draw, newest Code/Math pair reported for all. "
                         "Report simultaneous conservative intervals across the three new candidates."}
    return original.budget.energy.previous.seal(LOCK, plan)


def check_parent(path, manifest):
    proof = read_json(manifest)
    for filename, digest in (proof["shards"] | proof["extra_files"]).items():
        verify(path / filename, digest)
    return proof


@torch.inference_mode()
def export(role):
    plan = freeze()
    parent = PARENTS[role]
    manifest = parent / "fusion.json"
    receipt = REPORT / f"{role}.json"
    target = MODELS[role]
    if receipt.exists():
        verify(target / "model.safetensors", read_json(receipt)["weights_sha256"])
        return
    check_parent(parent, manifest)
    started = monotonic()
    state = read_weights(parent)
    cfg = read_json(parent / "config.json")
    compact = read_json(COMPACT / "config.json")
    masks = read_json(MASKS)
    changes = []
    for kind, group in PROJECTION_CONFIGS.items():
        for layer, scheme in enumerate(compact[group]):
            key = f"model.layers.{layer}.self_attn.{kind}_norm.weight"
            before = state[key]
            selected = torch.ones(before.numel(), dtype=torch.bool)
            selected[scheme["keep"]] = False
            after = before.clone()
            after[selected] *= plan["weights"]["qk_deleted_gain_scale"]
            state[key] = after
            changes.append(summarize(key, before, after, before[selected], after[selected]))
    for row in masks["ffn"]:
        key = f"model.layers.{row['layer']}.mlp.down_proj.weight"
        before = state[key]
        selected = torch.tensor(row["removed"], dtype=torch.long)
        after = before.clone()
        after[:, selected] *= plan["weights"]["ffn_deleted_column_scale"]
        state[key] = after
        changes.append(summarize(key, before, after, before[:, selected], after[:, selected]))
    if len(state) != 355 or sum(t.numel() for t in state.values()) != plan["parameters"]:
        raise ValueError("Stock dimensions have changed")
    digest = write_student(state, cfg, parent, target)
    copyfile(parent / "chat_template.jinja", target / "chat_template.jinja")
    with safe_open(target / "model.safetensors", framework="pt", device="cpu") as exported:
        if any(not torch.equal(v.view(torch.int16), exported.get_tensor(k).view(torch.int16)) for k, v in state.items()):
            raise ValueError("Wrong reloaded weights")
    proof = {"protocol_sha256": sha(LOCK), "parent_sha256": sha(manifest), "weights_sha256": digest,
             "parameters": plan["parameters"], "config_sha256": sha(target / "config.json"),
             "tokenizer_sha256": sha(target / "tokenizer.json"), "calibration_tokens": 0,
             "seconds": monotonic() - started, "tensor_changes": changes}
    write_json(receipt, proof)
    write_json(target / "fusion.json", proof)
    print(role, "exported", digest, flush=True)


def summarize(key, before, after, selected_before, selected_after):
    original_active = selected_before.count_nonzero().item()
    active = selected_after.count_nonzero().item()
    if active != original_active:
        raise ValueError(f"Attenuation disabled an originally active coordinate at {key}")
    return {"key": key, "selected": selected_before.numel(), "active": active,
            "changed": (before != after).count_nonzero().item(),
            "dose": (selected_before.float() - selected_after.float()).square().sum(dtype=torch.float64).item()}


def run(role, device):
    plan = freeze()
    folder = MODELS[role]
    if role == "additive31":
        check_parent(folder, arithmetic.REPORT / "control.json")
    else:
        proof = read_json(REPORT / f"{role}.json")
        verify(LOCK, proof["protocol_sha256"])
        for name, key in (("model.safetensors", "weights_sha256"), ("config.json", "config_sha256"),
                          ("tokenizer.json", "tokenizer_sha256")):
            verify(folder / name, proof[key])
    with patch.object(generation, "source_path", lambda _: folder), decoder_layer_rope():
        receipt = generation.run(role, "formal", device, plan["common"]["batch"], output=WORK)
    if receipt.get("resumed", 0) == 0 and receipt["parameters"] != PARAMETERS:
        raise ValueError(f"Physical parameter check failed for {role}")


def report():
    plan = freeze()
    rows, fingerprints = {}, {}
    for role, files in plan["controls"].items():
        for file, digest in files.items():
            verify(Path(file), digest)
        raw = next(Path(f) for f in files if f.endswith("formal.jsonl"))
        rows[role] = [json.loads(line) for line in raw.read_text().splitlines()]
    for role, model in MODELS.items():
        folder = WORK / role
        receipt = read_json(folder / "formal.done.json")
        cfg = read_json(folder / "formal.config.json")
        if {k: v for k, v in cfg.items() if k not in ("name", "model_hash")} != plan["common"]:
            raise ValueError(f"Formal config differs for {role}")
        verify(model / "fusion.json", cfg["model_hash"])
        verify(folder / "formal.jsonl", receipt["sha256"])
        if not all(receipt["verification"]["top1"]) or receipt["parameters"] != PARAMETERS:
            raise ValueError(f"Stock preflight failed for {role}")
        rows[role] = [json.loads(line) for line in (folder / "formal.jsonl").read_text().splitlines()]
        fingerprints[role] = receipt
    ids = plan["expected_ids"]
    required = {(task, i) for task, examples in ids.items() for i in examples}
    indexed = {role: {(r["task"], r["id"]): r for r in values} for role, values in rows.items()}
    if any(set(v) != required or len(rows[role]) != len(required) for role, v in indexed.items()):
        raise ValueError("Different formal prompt coverage")
    scores = {}
    for mode in ("raw", "completed"):
        outcomes = {task: np.array([[v[task, i]["correct"] and (task != "gsm8k" or mode == "raw"
                                    or v[task, i]["finish"] != "length") for i in ids[task]]
                                   for v in indexed.values()], dtype=float) for task in generation.FORMAL}
        point, draws = bootstrap(outcomes, *plan["bootstrap"])
        all_roles = list(indexed)
        comparisons = {}
        for role in MODELS:
            i = all_roles.index(role)
            references = {"newest_teachers": ("code31", "math"), "legacy_teachers": ("code", "math"),
                          "dense_parent": ("dense" if role == "lift_legacy" else
                                           "dense31" if role == "lift_current" else "code31",)}
            comparisons[role] = {}
            for label, reference in references.items():
                selection = [all_roles.index(r) for r in reference]
                values = {}
                for k in point:
                    d = draws[k][i] - draws[k][selection].max(axis=0)
                    values[k] = paired(point[k][i] - point[k][selection].max(), d) | {
                        "simultaneous_95_pp": np.quantile(d * 100, [0.025 / len(MODELS), 1 - 0.025 / len(MODELS)]).tolist()}
                comparisons[role][label] = values
        scores[mode] = {"counts": {k: dict(zip(indexed, map(int, v.sum(1)), strict=True)) for k, v in outcomes.items()},
                        "paired": comparisons}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "runs": fingerprints, "scores": scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "run", "report"))
    parser.add_argument("--role", choices=MODELS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "build" and args.role in PARENTS:
        export(args.role)
    elif args.action == "run" and args.role:
        run(args.role, args.device)
    elif args.action == "report":
        report()
    else:
        parser.error("select the role required for that stage")
