"""Fold verified receiver branch actions into two existing BF16 matrices."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_full_outcome_transfer as full
from scripts import olmo31_reachable_fork_merge as exp

io, trial, native = exp.io, exp.trial, exp.native
LOCK = exp.REPORT / "fit_protocol.json"
TARGET, SEED = 0.25, 202612210827


def freeze():
    if LOCK.exists():
        info = trial.read(LOCK)
        for path, digest in info["pins"].items():
            io.verify(path, digest)
        return info
    pins = (Path(__file__), exp.LOCK, exp.REPORT / "scout.json", exp.WORK / "native_branches.json")
    info = {
        "pins": {str(p): io.sha(p) for p in pins}, "target_native_logit_margin": TARGET, "control_seed": SEED,
        "displacement_match": "per physical BF16 weight matrix within 0.5% relative squared displacement",
        "derivative": (
            "Exact FP32 accumulation of passing-vs-natural-native-action derivative through BF16 receiver "
            "with reference SDPA layered RoPE. Joint minimum-norm equality solve targets one additional 0.25 "
            "over native greedy for every verified author action. All guard chosen-token-vs-native-runner-up "
            "margins get zero linear change. Verify each actual BF16 target using original Flash KV path."
        ),
        "control": "Per-matrix fixed row permutation followed by projection off that matrix's guard span.",
        "frozen_author_entry": "Same strict joint gate in the already-frozen mining protocol; no hyperparameter sweep.",
    }
    io.write_json(LOCK, info)
    return info


def pullbacks(model, rows, device):
    model.requires_grad_(False)
    activations, outputs, hooks = {}, {}, []
    for key in exp.EDIT:
        def tap(_module, args, value, key=key):
            if not value.requires_grad:
                value = value.requires_grad_(True)
            activations[key], outputs[key] = args[0].detach(), value
            return value

        hooks.append(model.get_submodule(key).register_forward_hook(tap))
    weights = [[] for _ in exp.EDIT]
    details = []
    try:
        with olmo_layer_rope(model):
            for row in rows:
                ids = row["input_ids"] + row["prefix"]
                h = model.model(
                    input_ids=torch.tensor([ids], device=device), use_cache=False
                ).last_hidden_state[0, -1]
                z = model.lm_head(h).float()
                score = z[row["chosen"]] - z[row["rival"]]
                signals = torch.autograd.grad(score, [outputs[w] for w in exp.EDIT])
                for j, (key, signal) in enumerate(zip(exp.EDIT, signals, strict=True)):
                    a = activations[key].reshape(-1, activations[key].shape[-1]).float()
                    b = signal.reshape(-1, signal.shape[-1]).float()
                    weights[j].append((b.T @ a).flatten())
                details.append({
                    "id": row["id"], "kind": row["kind"], "input_positions": len(ids),
                    "native_margin": row["native_margin"], "sdpa_pair_margin": float(score.detach()),
                })
                activations.clear()
                outputs.clear()
                print("decision pullback", row["id"], row["kind"], len(ids), flush=True)
    finally:
        for handle in hooks:
            handle.remove()
    return [torch.stack(x) for x in weights], details


def multiplier(gram, target):
    inv = gram.diag().clamp_min(1e-30).rsqrt()
    correlation = inv[:, None] * gram * inv[None, :]
    eig, basis = torch.linalg.eigh(correlation)
    use = eig > eig[-1] * 1e-7
    sliced = basis[:, use]
    alpha = inv * (sliced @ ((sliced.T @ (target * inv)) / eig[use]))
    return alpha, eig, float((gram @ alpha - target).abs().max())


@torch.no_grad()
def solve(net, rows, matrices, n, device):
    gram = sum((x @ x.T).double() for x in matrices)
    target = torch.zeros(len(rows), dtype=torch.float64, device=device)
    target[:n] = torch.tensor([TARGET - r["native_margin"] for r in rows[:n]], device=device)
    alpha, eig, residual = multiplier(gram, target)
    stats = {"singular_values": eig.tolist(), "max_constraint_residual": residual, "target_gain": target.tolist()}
    if residual > 0.01:
        return None, stats | {"blocked": "incompatible simultaneous linear guard/positive commands"}
    params = [net.get_submodule(k).weight for k in exp.EDIT]
    dirs = [(alpha.float() @ mat).view_as(w) for mat, w in zip(matrices, params, strict=True)]
    scale = min(1.0, *[
        float(w.float().norm()) * exp.REL / max(1e-12, float(d.norm()))
        for w, d in zip(params, dirs, strict=True)
    ])
    stats["cap_scale"] = scale
    result = {"candidate": {}, "shuffled": {}}
    doses = {}
    generator = torch.Generator(device=device).manual_seed(SEED)
    for key, mat, delta, w in zip(exp.EDIT, matrices, dirs, params, strict=True):
        after = (w.float() + scale * delta).bfloat16()
        displacement = after.float() - w.float()
        desired = float(displacement.square().sum(dtype=torch.float64))
        if not desired:
            return None, stats | {"blocked": f"BF16 writeback vanished at {key}"}
        shuffle = delta[torch.randperm(delta.shape[0], device=device, generator=generator)].flatten()
        constraints = mat[n:]
        gram_guard = (constraints @ constraints.T).double()
        coeff, _, _ = multiplier(gram_guard, (constraints @ shuffle).double())
        control = (shuffle - coeff.float() @ constraints).view_as(delta)
        if not float(control.norm()):
            return None, stats | {"blocked": f"matched projected control vanished at {key}"}
        actual, other, match = trial.long.selection.matched(
            w, control * (desired**0.5 / float(control.norm())), desired
        )
        if abs(actual / desired - 1.0) > 0.005:
            return None, stats | {"blocked": f"matched BF16 energy outside preregistered tolerance at {key}"}
        doses[key] = {
            "candidate": desired, "shuffled": actual, "match": match,
            "actual_candidate_margin_change_by_state": (mat @ displacement.flatten()).tolist(),
            "actual_control_margin_change_by_state": (mat @ (other.float() - w.float()).flatten()).tolist(),
        }
        result["candidate"][key + ".weight"] = after.cpu()
        result["shuffled"][key + ".weight"] = other.cpu()
    return result, stats | {"dose": doses}


def questions(plan, phase):
    return {q["id"]: q for rows in plan[phase].values() for q in rows}


def design(plan, evidence):
    source, guard = questions(plan, "construction"), questions(plan, "guard")
    positive = [
        v | {
            "id": v["own_raw"]["id"], "input_ids": source[v["own_raw"]["id"]]["input_ids"], "kind": "verified-fork",
            "chosen": v["alternative"], "rival": v["recipient"], "native_margin": -v["logit_deficit"],
        }
        for v in evidence["verified"]
    ]
    protected = [
        v | {"input_ids": guard[v["id"]]["input_ids"]}
        for v in evidence["guards"]
    ]
    return positive, protected


@torch.inference_mode()
def validate_anchor_actions(model, tok, plan, positive, guards):
    out = {}
    for domain in exp.ROLES:
        subsets = (
            (plan["construction"][domain], [r for r in positive if r["domain"] == domain]),
            (plan["guard"][domain], [r for r in guards if r["domain"] == domain and r["kind"] == "weak"]),
            (plan["guard"][domain], [r for r in guards if r["domain"] == domain and r["kind"] == "eos"]),
        )
        for queue, group in subsets:
            if not group:
                continue
            wanted = {q["id"]: {q["index"]: q["chosen"]} for q in group}
            supplied = {q["id"]: q["prefix"] for q in group}
            _, obs = exp.trace(model, tok, plan, domain, queue, wanted, supplied)
            for q in group:
                z = obs[q["id"]][q["index"]]
                is_action = z["ids"][0] == q["chosen"]
                competitor = z["scores"][1] if is_action else z["scores"][0]
                out[q["id"] + "/" + q["kind"]] = {
                    "domain": domain, "same_expected_action": is_action,
                    "actual_margin": z["proposal_score"] - competitor,
                    "native_competitor": z["ids"][1] if is_action else z["ids"][0],
                }
    return out


@torch.inference_mode()
def adjudicate(model, tok, plan, positive, guards):
    actual, protected = {}, {}
    ref = exp.read_pinned(plan["originals"]["guard"], full.LOCK)
    for domain in exp.ROLES:
        actual[domain], _ = exp.trace(model, tok, plan, domain, plan["construction"][domain])
        protected[domain], _ = exp.trace(model, tok, plan, domain, plan["guard"][domain])
    losses = sorted(
        k for d, rows in protected.items() for k, r in rows.items() if ref[d][k]["pass"] and not r["pass"]
    )
    recovered = [
        r["id"] for r in positive
        if actual[r["domain"]][r["id"]]["pass"]
        and actual[r["domain"]][r["id"]]["actual_stop"] in plan["stops"]
    ]
    observed = validate_anchor_actions(model, tok, plan, positive, guards)
    confirmed = {
        z["domain"] for k, z in observed.items()
        if k.endswith("/verified-fork") and z["same_expected_action"] and z["actual_margin"] > 0
    }
    return {
        "qualified": not losses and len(recovered) >= 2 and confirmed == set(exp.ROLES),
        "guard_losses": losses, "recovered_verified_ids": recovered,
        "native_action_flip_domains": sorted(confirmed),
        "native_action_observations": observed,
        "guard": {d: sum(ref[d][k]["pass"] and r["pass"] for k, r in rows.items())
                  for d, rows in protected.items()},
        "construction": {d: sum(r["pass"] for r in rows.values()) for d, rows in actual.items()},
    }, {"construction": actual, "guard": protected}


def run(plan, device):
    scout_path = exp.REPORT / "scout.json"
    scout = trial.read(scout_path)
    io.verify(exp.LOCK, scout["protocol_sha256"])
    if not scout["eligible_to_fit"]:
        print("causal reachability failed the frozen two-domain eligibility", flush=True)
        return
    freeze()
    p = exp.WORK / "native_branches.json"
    io.verify(p, scout["raw_sha256"])
    evidence = trial.read(p)
    positive, guards = design(plan, evidence)
    if len(guards) != 20:
        raise ValueError("Require both sampled action and terminal protection for each of ten author successes")
    torch.set_float32_matmul_precision("highest")
    model, tok = native.load_model(plan["anchor"], device)
    matrices, detail = pullbacks(model, positive + guards, device)
    edits, stats = solve(model, positive + guards, matrices, len(positive), device)
    io.write_json(exp.REPORT / "fit.json", {
        "protocol_sha256": io.sha(LOCK), "states": detail,
        "total_gradient_input_positions": sum(q["input_positions"] for q in detail), **stats,
    })
    del matrices
    gc.collect()
    torch.cuda.empty_cache()
    if edits is None:
        print("linear or physical dose feasibility failed", stats, flush=True)
        return
    for role, changes in edits.items():
        with torch.inference_mode():
            for key, value in changes.items():
                model.get_parameter(key).copy_(value.to(device))
        gate, raw = adjudicate(model, tok, plan, positive, guards)
        io.write_json(exp.REPORT / f"{role}_author.json", {"protocol_sha256": io.sha(LOCK), **gate})
        io.write_json(exp.WORK / f"{role}_author_raw.json", {"protocol_sha256": io.sha(LOCK), "rows": raw})
        print("physical author gate", role, {k: v for k, v in gate.items() if k != "native_action_observations"}, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(trial, WORK=exp.WORK, REPORT=exp.REPORT, LOCK=exp.LOCK):
        for role, changed in edits.items():
            trial.physical_copy(role, plan["anchor"], changed, stats["dose"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    run(exp.freeze(), args.device)
