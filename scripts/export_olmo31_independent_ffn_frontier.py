"""Export matched FFN slice and moment-fold descendants of the global independent Q/K artifact."""

import argparse
import fcntl
import gc
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from drydistill.olmo_independent_qk_residual import FACTOR_FILE, load_independent_qk_residual
from drydistill.weight_moments import quadrature
from scripts import export_olmo31_global_independent_qk as parent
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo2_ffn_diagonal_propagation import (
    attention_marginals,
    embedding_marginals,
    ffn_marginals,
    swiglu_marginals,
)
from scripts.olmo2_ffn_gaussian_fold import joint_second
from scripts.olmo3_ffn_position_marginals import moment_rank

ROOT = parent.REPORT.parent / "independent_ffn_frontier"
WORK = parent.WORK.parent / "independent_ffn_frontier"
LOCK, RECEIPT = ROOT / "protocol.json", ROOT / "checkpoint.json"
SLICE, FOLD = "global_independent_6477_ffn_slice", "global_independent_6477_ffn_fold"
ARMS = (SLICE, FOLD)
MODEL = parent.MODEL
NATIVE = parent.local.NATIVE


def freeze():
    manifest = parent.READ(parent.RECEIPT)
    verify(parent.LOCK, manifest["protocol_sha256"])
    model = manifest["models"][parent.ROLE]
    config = parent.READ(Path(model["path"]) / "config.json")
    hidden, layers = config["hidden_size"], config["num_hidden_layers"]
    if (hidden, layers, config["num_attention_heads"], config["num_key_value_heads"]) != (4096, 32, 32, 32):
        raise ValueError("The frozen study is registered for the paired 32-layer OLMo3 artifact")
    count = 256
    utility = parent.REPORT / "common_utility" / "comparison.json"
    original = parent.REPORT.parent / "original_distance" / "cross_cohort" / "comparison.json"
    inputs = (
        Path(__file__), parent.LOCK, parent.RECEIPT, utility, original,
        Path("scripts/olmo2_ffn_diagonal_propagation.py"), Path("scripts/olmo2_ffn_gaussian_fold.py"),
        Path("scripts/olmo3_ffn_position_marginals.py"), Path("src/drydistill/weight_moments.py"),
        Path("src/drydistill/olmo_independent_qk_residual.py"),
    )
    plan = {
        "pins": {str(path): sha(path) for path in inputs},
        "parent": model, "arms": list(ARMS), "dense_parameters": 7_298_011_136,
        "channels_removed_per_layer": count, "new_parameters": model["parameters"] - 3 * hidden * layers * count,
        "marginal_nodes": 24, "pair_nodes": 16, "self_mass_body": 0.25, "other_tokens": 8,
        "fold_candidates": 12, "pair_batch": 128, "physical_donor_step_cap": 0.15,
        "relative_ridge": 0.1, "fold_both_regimes_recovery_floor": 0.05,
        "construction_tokens": 0, "construction_model_forward_passes": 0, "construction_backwards": 0,
        "scope": (
            "Freeze a standalone exact-budget paired comparison from the fixed global independent Q/K student. "
            "Hold all non-FFN parameters, especially both residual factor files and full native output head. "
            "Propagate first/body marginal priors solely from model weights using the original SwiGLU quadrature. "
            "Remove the 256 channels per layer with the lowest max of post-RMS response mass across the two "
            "layer-sum-matched regimes. Compare direct slicing with a unique donor per cut, restricted to "
            "donors reducing relative two-channel error in both regimes. Check actual charged BF16 writebacks. "
            "Run every predeclared utility task for both arms, then use the same official paired arithmetic "
            "and code gates as the fixed parent, with no scored examples used in construction."
        ),
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    parent.WRITE(LOCK, plan)
    return plan


def joint_diagonal(gate, up, inputs, left, right, nodes, weights, chunk):
    """Exact conditional two-gate quadrature under one diagonal Gaussian approximation."""
    result = []
    for l, r in zip(left.split(chunk), right.split(chunk), strict=True):
        pair = torch.stack((l, r), dim=-1)
        g, u = gate[pair], up[pair]
        weighted_g = g * inputs.variance
        std = (weighted_g * g).sum(-1).clamp_min(1e-20).sqrt()
        gate_cross = (weighted_g[:, 0] * g[:, 1]).sum(-1)
        up_cross = ((u[:, 0] * inputs.variance) * u[:, 1]).sum(-1)
        up_gate = torch.bmm(u, weighted_g.transpose(-1, -2))
        result.append(joint_second(g @ inputs.mean, std, u @ inputs.mean,
                                   gate_cross, up_cross, up_gate, nodes, weights))
    return torch.cat(result)


def select_donors(gate, up, down, regimes, removed, plan, rules):
    proxy = None
    for inputs, moments, _ in regimes:
        linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
        dot = (linear[removed] * inputs.variance) @ linear.T
        dot += moments.mean[removed, None] * moments.mean[None]
        scale = moments.second.clamp_min(1e-20).sqrt()
        normalized = dot / (scale[removed, None] * scale[None])
        proxy = normalized if proxy is None else proxy + normalized
    proxy[:, removed] = 0
    preference = proxy.abs()
    preference[:, removed] = -torch.inf
    donors = preference.topk(plan["fold_candidates"], dim=1, sorted=True).indices
    left = removed[:, None].expand_as(donors).reshape(-1)
    right = donors.reshape(-1)
    magnitudes, crosses = [], []
    for inputs, moments, _ in regimes:
        drop = moments.second[removed, None].clamp_min(1e-20)
        kept = moments.second[donors].clamp_min(1e-20)
        cross = joint_diagonal(gate, up, inputs, left, right, *rules, plan["pair_batch"]).reshape_as(donors)
        bound = (drop * kept).sqrt()
        crosses.append(cross.clamp(-bound, bound) / drop)
        magnitudes.append(kept / drop)
    # A scalar on a donor feature can be used simultaneously in both regimes.
    candidate = sum(crosses) / (sum(magnitudes) * (1 + plan["relative_ridge"]))
    norms = down.square().sum(dim=0).clamp_min(1e-20).sqrt()
    guard = plan["physical_donor_step_cap"] * (norms[donors] / norms[removed, None])
    candidate = candidate.clamp(-guard, guard)
    candidate = torch.where(candidate * crosses[0] > 0, candidate, 0)
    candidate = torch.where(candidate * crosses[1] > 0, candidate, 0)
    recovery = [2 * x * candidate - y * candidate.square() for x, y in zip(crosses, magnitudes, strict=True)]
    quality = torch.minimum(*recovery)
    if not all(torch.isfinite(x).all() for x in (candidate, quality)):
        raise FloatingPointError("Nonfinite donor objective")
    ranking = quality.argsort(descending=True, stable=True).cpu()
    donor_ids, coeff, gains = donors.cpu(), candidate.cpu(), quality.cpu()
    recovered = [x.cpu() for x in recovery]
    used, matches = set(), []
    for i, cut in enumerate(removed.tolist()):
        for j in ranking[i].tolist():
            donor = int(donor_ids[i, j])
            if float(gains[i, j]) < plan["fold_both_regimes_recovery_floor"]:
                break
            if donor in used:
                continue
            used.add(donor)
            matches.append([cut, donor, float(coeff[i, j]), [float(x[i, j]) for x in recovered]])
            break
    return matches


@torch.inference_mode()
def fit(plan, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_independent_qk_residual(Path(plan["parent"]["path"]), device)
    rules = quadrature(device, order=plan["marginal_nodes"])
    pair_rules = quadrature(device, order=plan["pair_nodes"])
    states = [embedding_marginals(model.model.embed_tokens.weight, chunk=8192)] * 2
    fits = []
    for layer, block in enumerate(model.model.layers):
        gate, up, down = (getattr(block.mlp, f"{part}_proj").weight.float()
                          for part in ("gate", "up", "down"))
        regimes, scores, updated = [], [], []
        for current, mass in zip(states, (plan["self_mass_body"], 1.0), strict=True):
            inputs = attention_marginals(current, block, mass, plan["other_tokens"])
            moments = swiglu_marginals(gate, up, inputs, *rules)
            metric, residual = ffn_marginals(inputs, gate, up, down, moments, block.post_feedforward_layernorm)
            scores.append((moments.second * metric).clamp_min(0))
            regimes.append((inputs, moments, metric))
            updated.append(residual)
        states = updated
        importance, _ = moment_rank(scores[1], scores[0])
        removed = importance.argsort(stable=True)[:plan["channels_removed_per_layer"]]
        folds = select_donors(gate, up, down, regimes, removed, plan, pair_rules)
        mass = [float(x[removed].sum() / x.sum()) for x in scores]
        fits.append({"layer": layer, "removed": removed.tolist(), "folds": folds, "risk_share": mass})
        print(f"L{layer:02d} {len(folds):3d} matches; cut-risk shares: {mass}", flush=True)
    return fits


def narrow(source, state, rows, role, tolerance):
    stem = f"model.layers.{rows['layer']}.mlp."
    down_key = stem + "down_proj.weight"
    live = torch.ones(source[down_key].shape[1], dtype=torch.bool)
    live[rows["removed"]] = False
    keep = live.nonzero().flatten()
    names = {stem + f"{part}_proj.weight" for part in ("gate", "up", "down")}
    for key in names - {down_key}:
        state[key] = source[key].index_select(0, keep)
    down = source[down_key].index_select(1, keep)
    actual = []
    if role == FOLD:
        for cut, donor, scale, _ in rows["folds"]:
            before = source[down_key][:, donor].float()
            step = scale * source[down_key][:, cut].float()
            position = torch.searchsorted(keep, donor).item()
            # Quantization must obey the same donor cap used in the estimator.
            cap = tolerance * before.norm()
            after = (before + step).to(down.dtype)
            if (after.float() - before).norm() > cap:
                lo, hi = 0., 1.
                after = before.to(down.dtype)
                for _ in range(14):
                    strength = (lo + hi) / 2
                    candidate = (before + strength * step).to(down.dtype)
                    if (candidate.float() - before).norm() <= cap:
                        after, lo = candidate, strength
                    else:
                        hi = strength
            down[:, position] = after
            actual.append(float((after.float() - before).norm() / before.norm().clamp_min(1e-20)))
    state[down_key] = down
    return names, actual


@torch.inference_mode()
def export(plan, gpu):
    if RECEIPT.exists():
        verify(LOCK, parent.READ(RECEIPT)["protocol_sha256"])
        return
    base = plan["parent"]
    source = Path(base["path"])
    files = [(source / f, digest) for f, digest in (base["metadata"] | base["shards"]).items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pair: verify(*pair), files))
    audit = ROOT / "layer_receipt.json"
    if audit.exists():
        layer_proof = parent.READ(audit)
        verify(LOCK, layer_proof["protocol_sha256"])
        fits = layer_proof["layers"]
    else:
        fits = fit(plan, gpu)
        parent.WRITE(audit, {"protocol_sha256": sha(LOCK), "layers": fits})
        gc.collect()
        torch.cuda.empty_cache()
    tensors = load_file(source / MODEL)
    config = parent.READ(source / "config.json")
    config["intermediate_sizes"] = [w - plan["channels_removed_per_layer"]
                                    for w in config["intermediate_sizes"]]
    config["independent_qk_residual_parameters"] = plan["new_parameters"]
    models = {}
    for role in ARMS:
        target = WORK / role
        arm_receipt = ROOT / f"{role}_export.json"
        if arm_receipt.exists():
            previous = parent.READ(arm_receipt)
            verify(LOCK, previous["protocol_sha256"])
            models[role] = previous["model"]
            for name, digest in models[role]["shards"].items():
                verify(target / name, digest)
            continue
        if target.exists():
            raise ValueError(f"An unregistered descendant already exists at {target}")
        state, touched, steps = tensors.copy(), set(), []
        for row in fits:
            names, actual = narrow(tensors, state, row, role, plan["physical_donor_step_cap"])
            touched |= names
            steps.extend(actual)
        with TemporaryDirectory(prefix=".export-", dir=WORK) as tmp:
            stage = Path(tmp) / role
            stage.mkdir()
            for path in source.iterdir():
                if path.is_file() and path.name not in (MODEL, "config.json", "mapping.json"):
                    shutil.copyfile(path, stage / path.name)
            verify(stage / FACTOR_FILE, base["shards"][FACTOR_FILE])
            save_file(state, stage / MODEL, metadata={"format": "pt"})
            write_json(stage / "config.json", config)
            checkpoints = {MODEL: sha(stage / MODEL), FACTOR_FILE: base["shards"][FACTOR_FILE]}
            built = NATIVE.model_record({"path": stage, "shards": checkpoints, "parameters": plan["new_parameters"]})
            with safe_open(stage / MODEL, framework="pt", device="cpu") as saved:
                if set(saved.keys()) != set(tensors) or any(
                    not torch.equal(saved.get_tensor(key).view(torch.uint8), tensors[key].view(torch.uint8))
                    for key in tensors.keys() - touched
                ):
                    raise ValueError("A saved non-FFN tensor differs from the frozen parent")
            del state
            cold = load_independent_qk_residual(stage, "cpu")
            if sum(p.numel() for p in cold.parameters()) != plan["new_parameters"]:
                raise ValueError("The standard independent-factor loader sees a different parameter count")
            del cold
            stage.rename(target)
        models[role] = built | {"path": str(target), "changed_ffn_tensors": sorted(touched),
                                "folds": len(steps), "largest_physical_donor_step": max(steps, default=0.0)}
        parent.WRITE(arm_receipt, {"protocol_sha256": sha(LOCK), "model": models[role]})
        print(f"exported {role} with {plan['new_parameters']:,} total parameters", flush=True)
    parent.WRITE(RECEIPT, {"protocol_sha256": sha(LOCK), "layer_receipt_sha256": sha(audit),
                           "models": models, "cold_load": True, "matched_actual_ffn_mask": True,
                           "all_non_ffn_weights_bitwise_equal_to_parent": True,
                           "removed_parameters": base["parameters"] - plan["new_parameters"]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "export"))
    cli.add_argument("--gpu", type=int, choices=(6, 7), default=6)
    args = cli.parse_args()
    torch.set_num_threads(4)
    protocol = freeze()
    if args.stage == "export":
        lease = NATIVE.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with (WORK / "export.lease").open("a") as only, lease.open("a") as device:
            fcntl.flock(only, fcntl.LOCK_EX)
            fcntl.flock(device, fcntl.LOCK_EX)
            export(protocol, args.gpu)
    else:
        print(LOCK, sha(LOCK), flush=True)
