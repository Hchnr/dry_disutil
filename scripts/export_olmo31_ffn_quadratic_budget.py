"""Build near-5.1% same-lineage FFN students without new calibration data."""

import argparse
import fcntl
import time
from pathlib import Path

import torch
from safetensors import safe_open

from drydistill import ffn_quadratic_moments as quadratic
from drydistill import moment_repair, single_export, weight_moments
from drydistill.width_search import load_variable
from scripts import eval_olmo31_compact_arithmetic_holdout as arithmetic
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_transport_validation as code
from scripts import export_olmo31_projected_axes_larger_transfer as anchor
from scripts import fit_olmo31_projected_math_margin_transport as margin
from scripts import olmo31_verified_program_branch as branch
from scripts.ifeval_run import sha, verify, write_json

REPORT = margin.REPORT / "ffn_quadratic_budget"
WORK = margin.WORK / "ffn_quadratic_budget"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "checkpoints.json"
EARLIER_LOCK = REPORT / "protocol_pre_bf16_bound_fix.json"
SOURCE = margin.REPORT / margin.ROLES[0] / "checkpoints.json"
ROLE_SLICE, ROLE_LINEAR, ROLE_QUADRATIC = ("math31_ffn_slice", "math31_ffn_linear", "math31_ffn_quadratic")
ROLES = (ROLE_SLICE, ROLE_LINEAR, ROLE_QUADRATIC)
READ = native.read
SOURCE_COUNT, COMPARISON_REMOVED = 7_298_011_136, 372_039_680


def freeze():
    original = READ(SOURCE)
    verify(margin.LOCK, original["protocol_sha256"])
    construction = margin.REPORT / f"{margin.ROLES[0]}.json"
    verify(construction, original["construction_sha256"])
    model = original["models"][margin.ROLES[0]]
    parent, _, _ = anchor.registered(anchor.DENSE)
    source = native.model_record(model)
    if (model["changed_keys"] != ["lm_head.weight"] or model["parameters"] != SOURCE_COUNT
            or parent["parameters"] != SOURCE_COUNT
            or source["metadata"]["tokenizer.json"] != parent["metadata"]["tokenizer.json"]):
        raise ValueError("The source must be the exact dense margin head on the Math3.1 body")
    config = Path(source["path"]) / "config.json"
    cfg = READ(config)
    h, n, old_width = (cfg[k] for k in ("hidden_size", "num_hidden_layers", "intermediate_size"))
    if (h, n, old_width) != (4096, 32, 11008) or cfg["tie_word_embeddings"]:
        raise ValueError("Unexpected Math3.1 dense shape")
    removed = round(COMPARISON_REMOVED / (3 * h))
    widths = [old_width - ((i + 1) * removed // n - i * removed // n) for i in range(n)]
    dependencies = (Path(__file__), Path(quadratic.__file__), Path(weight_moments.__file__),
                    Path(moment_repair.__file__), Path(single_export.__file__), margin.LOCK, SOURCE,
                    construction, anchor.DENSE, code.LOCK, arithmetic.LOCK, config, EARLIER_LOCK)
    plan = {"pins": {str(p): sha(p) for p in dependencies}, "source": source, "roles": list(ROLES),
            "widths": widths, "removed_channels": removed, "removed_parameters": removed * 3 * h,
            "matched_budget_removed_parameters": COMPARISON_REMOVED, "quadratic_rank": 24,
            "quadrature_order": 24, "covariance_seed": 20261221, "attention_self_mass": .25,
            "independent_context_neighbors": 8, "relative_ridge": .10, "stored_down_update_limit": .030,
            "revision": "Initial fit stopped on a BF16 movement overshoot before checkpoint export. Choose the "
                        "largest feasible scalar with a fixed bracket using physical BF16 weights. All other "
                        "arithmetic, mask, and acceptance settings remain the same; no outcome was scored.",
            "construction_input_tokens": 0, "construction_model_forward_passes": 0,
            "scope": "Same Math3.1 lineage and 4096 residual coordinates. Hold full Q/K and native margin head. "
                     "Use one physical FFN mask from dense propagated weight moments. Compare exact slicing, "
                     "linear Gaussian reconstruction, and linear plus rank-24 projected second Gaussian chaos. "
                     "The existing margin head retains its separately disclosed low-sample provenance. Neither "
                     "benchmark outcomes nor any synthetic or textual model input enter this construction."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not LOCK.exists():
            write_json(LOCK, plan)
        if READ(LOCK) != plan:
            raise ValueError("The frozen FFN-only budget or original checkpoint changed")
    return plan


def fit_down(features, second, down, keep, ridge, limit):
    innovation = (second - features.square().sum(1)).clamp_min(0)
    fitted, fit = moment_repair.ridge_from_features(features, innovation, down, keep, ridge)
    original = down[:, keep]
    delta = fitted.float() - original.float()
    base = float(original.double().norm())
    if float(delta.double().norm()) <= limit * base:
        return fitted, fit | {"strength": 1.0}
    low, high = 0.0, 1.0
    stored = original
    for _ in range(14):
        scale = (low + high) / 2
        candidate = (original.float() + scale * delta).to(down.dtype)
        if float((candidate.double() - original.double()).norm()) <= limit * base:
            low, stored = scale, candidate
        else:
            high = scale
    strength = low
    return stored, fit | {"strength": strength}


def audit(plan, root, checkpoints, common, notes):
    manifests, expected = {}, SOURCE_COUNT - plan["removed_parameters"]
    for role in ROLES:
        folder = root / role
        path = folder / "model.safetensors"
        mapping = checkpoints[role]
        if (mapping["parameters"] != expected or mapping["forward_passes"] != 0
                or mapping["calibration_tokens"] != 0):
            raise ValueError("A physical FFN arm violated the exact count or weight-only construction")
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key, value in common.items():
                if not torch.equal(shard.get_tensor(key), value):
                    raise ValueError(f"Physical non-FFN tensor differs at {key}")
            keys = set(shard.keys())
            if keys != set(common) | {k for i in range(len(notes)) for k in single_export.keys(i)}:
                raise ValueError("The published state added or lost an original tensor")
        check = load_variable(folder, "cpu")
        if sum(p.numel() for p in check.parameters()) != expected:
            raise ValueError("The normal variable-width loader did not recover the saved physical count")
        del check
        manifests[role] = native.model_record(
            {"path": folder, "shards": {path.name: mapping["model_sha256"]}, "parameters": expected}
        )
        if manifests[role]["metadata"]["tokenizer.json"] != plan["source"]["metadata"]["tokenizer.json"]:
            raise ValueError("Unexpected tokenizer change in an FFN-only arm")
    with safe_open(root / ROLE_SLICE / "model.safetensors", framework="pt", device="cpu") as base:
        for role in (ROLE_LINEAR, ROLE_QUADRATIC):
            with safe_open(root / role / "model.safetensors", framework="pt", device="cpu") as arm:
                for i in range(len(notes)):
                    g, u, d = single_export.keys(i)
                    if any(not torch.equal(base.get_tensor(k), arm.get_tensor(k)) for k in (g, u)):
                        raise ValueError("Slice and repairs used different retained nonlinear channels")
                    actual = (arm.get_tensor(d).double() - base.get_tensor(d).double()).norm()
                    expected_step = notes[str(i)][role]["stored_relative_step"]
                    norm = base.get_tensor(d).double().norm()
                    if abs(float(actual / norm) - expected_step) > 1e-7:
                        raise ValueError("Physical repair delta disagrees with the frozen fit receipt")
    return manifests


@torch.inference_mode()
def export(plan, gpu):
    if RECEIPT.exists():
        proof = READ(RECEIPT)
        verify(LOCK, proof["protocol_sha256"])
        for model in proof["models"].values():
            for filename, digest in model["shards"].items():
                verify(Path(model["path"]) / filename, digest)
        return proof
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    started = time.monotonic()
    model, _ = branch.load({"parent": plan["source"]}, device)
    nodes, probabilities = weight_moments.quadrature(device, dtype=torch.float64, order=plan["quadrature_order"])
    residual = weight_moments.embedding_gaussian(model.model.embed_tokens.weight)
    students = {role: single_export.Student(role, plan["widths"]) for role in ROLES}
    notes = {}
    for i, block in enumerate(model.model.layers):
        clock = single_export.clock(device)
        dist = weight_moments.add_attention(residual, block, True, plan["attention_self_mass"],
                                            plan["independent_context_neighbors"])
        g, u, d = (p.weight for p in (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj))
        eg, eu, ed = g.float(), u.float(), d.float()
        moments = weight_moments.swiglu_moments(eg, eu, dist, nodes.float(), probabilities.float())
        metric, residual = weight_moments.ff_metric_and_residual(
            dist, dist, eg, eu, ed, moments, None, block.post_feedforward_layernorm
        )
        keep = weight_moments.ordered_keep(moments.second * metric, plan["widths"][i])
        kept_g, kept_u, kept_d = single_export.keep_only(g, u, d, keep)
        factor, jitter = quadratic.gaussian_factor(dist.covariance)
        basis = quadratic.covariance_subspace(factor, plan["quadratic_rank"], plan["covariance_seed"] + i)
        first, expanded, second = quadratic.swiglu_coordinates(g, u, dist.mean, factor, basis, nodes, probabilities)
        row = {"covariance_jitter": jitter, "keep": keep.cpu().tolist()}
        fields = (None, first, expanded)
        for role, features in zip(ROLES, fields, strict=True):
            fitted, status = ((kept_d, {}) if features is None else fit_down(
                features, second, d, keep, plan["relative_ridge"], plan["stored_down_update_limit"]
            ))
            evidence = quadratic.reconstruction_risk(expanded, second, d, keep, fitted)
            row[role] = evidence | status
            students[role].add(i, (kept_g, kept_u, fitted), row[role], clock)
        notes[str(i)] = row
        print(i, plan["widths"][i], {r: row[r]["relative_risk"] for r in ROLES}, flush=True)
    common = single_export.common_state(model)
    del model
    cfg = {"protocol_sha256": sha(LOCK), "sequence_length": 0}
    source = Path(plan["source"]["path"])
    exported = {r: student.save(WORK, common, cfg, source) for r, student in students.items()}
    models = audit(plan, WORK, exported, common, notes)
    layer_path = REPORT / "layer_evidence.json"
    write_json(layer_path, {"protocol_sha256": sha(LOCK), "layers": notes})
    receipt = {"protocol_sha256": sha(LOCK), "layer_evidence_sha256": sha(layer_path), "models": models,
               "construction_wall_seconds": time.monotonic() - started, "non_ffn_bitwise_equal": True,
               "all_arms_same_ffn_indices": True, "zero_new_tokens": True}
    write_json(RECEIPT, receipt)
    print(RECEIPT, sha(RECEIPT), flush=True)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "export"))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    else:
        lease = native.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with (WORK / "export.lease").open("a") as exclusive, lease.open("a") as device:
            fcntl.flock(exclusive, fcntl.LOCK_EX)
            fcntl.flock(device, fcntl.LOCK_EX)
            export(plan, args.gpu)
