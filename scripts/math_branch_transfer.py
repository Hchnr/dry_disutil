"""Fold early arithmetic token margins into the Code teacher's last down projection."""

import argparse
import ast
import gc
from collections import Counter
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation_report import bootstrap
from drydistill.phase_transfer import rmsnorm_vjp
from scripts import math_branch_protocol as protocol
from scripts import math_phase_transfer as phase
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import CALC, arithmetic
from scripts.math_rollout_transfer import WORD_EQUATION

FIT = REPORTS / "math_branch_transfer_fit.json"
SCORES = REPORTS / "math_branch_transfer_scores.json"


def first_difference(tokenizer, good, bad, base, role, original=None):
    a, b = (phase.ids(tokenizer, text) for text in (good, bad))
    for i, (yes, no) in enumerate(zip(a, b, strict=False)):
        if yes == no:
            continue
        natural = {"code_wrong_equation": b, "math_correct_equation": a}.get(role)
        if i == 0 or (natural is not None and list(original[:i + 1]) != natural[:i + 1]):
            return None
        return {"input": base + a[:i], "good": yes, "bad": no, "kind": role, "emitted_prefix": i}
    return None


def branches(case, traces, tok, early_tokens):
    row, base = case["row"], case["ids"]
    lhs, foil = row["expression"], row["wrong_expression"]
    verified = {Fraction(row["answer"])}
    for node in ast.walk(ast.parse(lhs, mode="eval")):
        if isinstance(node, ast.BinOp):
            verified.add(arithmetic(ast.unparse(node)))
    natural = {}
    for role in ("code", "math31"):
        trace = traces[role][row["id"]]
        text = tok.decode(trace["ids"][:early_tokens], skip_special_tokens=False)
        full_text = trace["text"]
        if not full_text.startswith(text):
            continue
        matches = sorted([*CALC.finditer(text), *WORD_EQUATION.finditer(text)], key=lambda m: m.start())
        for match in matches:
            computed = arithmetic(match["expr"])
            if match.end() == len(text) or computed is None or computed not in verified or computed.denominator != 1:
                continue
            stated = Fraction(match["value"].replace(",", ""))
            if (role == "code") == (stated == computed):
                continue
            start, end = match.span("value")
            if role == "code":
                good, bad = full_text[:start] + str(computed) + full_text[end:], full_text
                kind = "code_wrong_equation"
            else:
                good, bad = full_text, full_text[:start] + str(computed + 1) + full_text[end:]
                kind = "math_correct_equation"
            candidate = first_difference(tok, good, bad, base, kind, trace["ids"])
            if candidate is not None and candidate["emitted_prefix"] < early_tokens:
                natural[role] = candidate | {"equation": match.group(), "story": row["id"]}
                break
    prefix = "The first calculation is "
    structural = first_difference(tok, prefix + lhs + " = ", prefix + foil + " = ", base, "expression")
    if structural is not None:
        structural |= {"equation": [lhs, foil], "story": row["id"]}
    return natural.get("code"), natural.get("math31"), structural


def choose_cases(frozen, cfg, tok):
    traces = {}
    for role in ("code", "math31"):
        path = protocol.WORK / f"trace_{role}.json"
        result = read_json(path)
        verify(protocol.LOCK, result["lock_sha256"])
        traces[role] = {item["id"]: item for item in result["rows"]}
    fit = frozen["fit"]
    candidates = [[], [], []]
    for case in fit:
        for bucket, item in zip(candidates, branches(case, traces, tok, cfg["early_tokens"]), strict=True):
            if item is not None:
                bucket.append(item)
    rollouts = sum(len(case["ids"]) + len(rows[case["row"]["id"]]["ids"])
                   for rows in traces.values() for case in fit)
    guard = frozen["guard"] + [fit[index]["ids"] for index in (0, 4, 8, 12)]
    spent = {"natural_rollout": rollouts, "code_and_prompt_guard": sum(map(len, guard)), "shared_replay": 0}
    chosen, used = [], set()
    for round_cases in zip_longest(*candidates):
        for item in round_cases:
            if item is None:
                continue
            key = tuple(item["input"]), item["good"], item["bad"]
            cost = 2 * len(item["input"])
            if key in used or sum(spent.values()) + cost > cfg["construction_budget"]:
                continue
            chosen.append(item)
            used.add(key)
            spent["shared_replay"] += cost
            if len(chosen) == cfg["max_states"]:
                return chosen, guard, spent, list(map(len, candidates))
    return chosen, guard, spent, list(map(len, candidates))


def margins(rows, pairs):
    return torch.stack([r["logits"][good] - r["logits"][bad]
                        for r, (good, bad) in zip(rows, pairs, strict=True)])


def margin_directions(code, pairs, rows):
    head = code.lm_head.weight
    cotangent = head[pairs[:, 0]].float() - head[pairs[:, 1]].float()
    final = code.model.norm
    post = code.model.layers[-1].post_feedforward_layernorm
    residual = torch.stack([r["residual"] for r in rows])
    raw = torch.stack([r["raw"] for r in rows])
    at_residual = rmsnorm_vjp(residual, final.weight.float(), final.variance_epsilon, cotangent)
    return rmsnorm_vjp(raw, post.weight.float(), post.variance_epsilon, at_residual)


def protected_margin_system(keys, gradients, guard, cfg):
    keys = keys.double()
    protect = torch.nn.functional.normalize(guard.double(), dim=1)
    values, vectors = torch.linalg.eigh(protect @ protect.T)
    kept = values > values[-1] * cfg["guard_rank_floor"] ** 2
    basis = vectors[:, kept].T @ protect / values[kept].sqrt()[:, None]
    projected = keys - (keys @ basis.T) @ basis
    gradients = gradients.double()
    gram = (gradients @ gradients.T) * (projected @ projected.T)
    scale = gram.diagonal().mean()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("No finite editable arithmetic margin remains after protection")
    matrix = gram + torch.eye(len(keys), dtype=gram.dtype, device=gram.device) * cfg["ridge_relative"] * scale
    info = {"protected_rank": int(kept.sum()), "protected_positions": len(guard),
            "projected_key_energy_fraction": float(projected.square().sum() / keys.square().sum()),
            "gram_diagonal": gram.diagonal().tolist()}
    return projected, gradients, matrix, info


def rounded_at_dose(original, update, norm_limit):
    """Scale one fixed update, accounting for true displacement on the BF16 grid."""
    def at(scale):
        weight = (original + scale * update).bfloat16()
        shift = weight.float() - original
        return weight, float(shift.norm())

    high = 2 * norm_limit / max(float(update.norm()), 1e-12)
    low = 0.0
    while at(high)[1] < norm_limit:
        high *= 2
    for _ in range(18):
        mid = 0.5 * (low + high)
        if at(mid)[1] <= norm_limit:
            low = mid
        else:
            high = mid
    weight, norm = at(low)
    return weight, {"fitted_scale": low, "written_frobenius": norm}


def export(which, fitted, audit):
    source = Weights(Path("data/models/olmo-code"))
    folder = protocol.ARTIFACTS / which
    folder.mkdir(parents=True, exist_ok=True)
    receipts = protocol.WORK / "manifests"
    receipts.mkdir(parents=True, exist_ok=True)
    record = {
        "method": "protected_early_math_branch_" + which, "lock_sha256": sha(protocol.LOCK),
        "fit_script_sha256": sha(__file__), "fit_audit_sha256": sha(audit), "changed_tensors": [phase.KEY],
        "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    hashes = read_json(phase.SOURCE)["sources"]["code"]["verified_weights_sha256"]
    fixed = 0
    for shard in sorted(set(source.mapping.values())):
        original = source.path / shard
        with safe_open(original, framework="pt", device="cpu") as stored:
            keys = stored.keys()
            weights = {k: fitted if k == phase.KEY else stored.get_tensor(k) for k in keys}
            shared = (original, hashes[shard]) if phase.KEY not in weights else None
            _serialize(folder, shard, weights, record, shared=shared)
            with safe_open(folder / shard, framework="pt", device="cpu") as saved:
                for key, value in weights.items():
                    if not torch.equal(saved.get_tensor(key), value):
                        raise ValueError(f"Unexpected weight change at {key}")
                    fixed += key != phase.KEY
    if fixed != 354 or record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("An unrelated tensor or physical budget changed")
    record["fixed_tensors_bitwise"] = fixed
    finalize(which, source, folder, {"results": str(receipts)}, record)
    print("Native BF16 export sealed", which, sha(folder / "fusion.json"), flush=True)


@torch.inference_mode()
def construct(device):
    if any((protocol.ARTIFACTS / which / "fusion.json").exists() for which in ("donor", "label")):
        raise FileExistsError(protocol.ARTIFACTS)
    torch.cuda.set_device(device)
    cfg = read_json(protocol.PLAN)
    frozen, tok = protocol.freeze(cfg)
    selected, guards, tokens, eligible = choose_cases(frozen, cfg, tok)
    if not selected:
        raise ValueError("No early arithmetic branches were recoverable")
    sequences = [r["input"] for r in selected]
    pairs = torch.tensor([(r["good"], r["bad"]) for r in selected], device=device)
    teacher = phase.load("math31", device)
    donor = margins(phase.capture(teacher, sequences), pairs)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    print("Replayed", dict(Counter(r["kind"] for r in selected)), tokens, flush=True)

    code = phase.load("code", device)
    code_rows = phase.capture(code, sequences)
    before = margins(code_rows, pairs)
    target = (donor - before).clamp(0, cfg["teacher_margin_cap"])
    active = (donor > 0) & (target > 0.125)
    if not bool(active.any()):
        write_json(FIT, {"selected": selected, "eligible": eligible, "construct_tokens": tokens,
                         "anchor_margins": before.tolist(), "teacher_margins": donor.tolist(), "active": 0})
        raise ValueError("The Math teacher did not favor any selected correct branch above the teacher-gap threshold")
    protect_rows = phase.capture(code, guards, all_keys=True)
    protect = torch.cat([r["key"] for r in protect_rows])
    gradients = margin_directions(code, pairs, code_rows)[active]
    keys = torch.stack([r["key"] for r in code_rows])[active]
    projected, grams_gradients, system, geometry = protected_margin_system(keys, gradients, protect, cfg)
    theta = dict(code.named_parameters())[phase.KEY]
    original = theta.float().clone()
    teacher_target = target[active]
    label_target = torch.nn.functional.softplus(-before[active]).clamp(max=cfg["teacher_margin_cap"])

    def direction(y):
        dual = torch.linalg.solve(system, y.double())
        return ((grams_gradients.T * dual) @ projected).float()

    donor_direction = direction(teacher_target)
    unscaled = (original + donor_direction).bfloat16()
    ceiling = float(original.norm()) * cfg["dose_norm_cap_fraction"]
    unscaled_norm = float((unscaled.float() - original).norm())
    matched_norm = min(unscaled_norm, ceiling)
    if not matched_norm > 0:
        raise ValueError("The teacher edit is zero on the BF16 grid")
    record = {
        "lock_sha256": sha(protocol.LOCK), "selected": selected, "eligible_before_budget": eligible,
        "construct_tokens": tokens, "active": active.tolist(), "anchor_margins": before.tolist(),
        "teacher_margins": donor.tolist(), "active_teacher_targets": teacher_target.tolist(),
        "active_label_targets": label_target.tolist(), "geometry": geometry, "norm_ceiling": ceiling,
        "label_control": "Uses correct-token pressure on the same teacher-gated states, with no teacher margin targets.",
        "arms": {},
    }
    exports = {}
    for name, update in (("donor", donor_direction), ("label", direction(label_target))):
        weight, dose = rounded_at_dose(original, update, matched_norm)
        if abs(dose["written_frobenius"] / matched_norm - 1) > 0.005:
            raise ValueError("BF16 edit norm did not match the controlled dose")
        shift = weight.float() - original
        fit_drift = (gradients * (keys @ shift.T)).sum(dim=1)
        theta.copy_(weight)
        after = margins(phase.capture(code, sequences), pairs)
        guards_after = phase.capture(code, guards)
        record["arms"][name] = dose | {
            "margins": after.tolist(), "active_linear_effect": fit_drift.tolist(),
            "edited_coordinates": int(shift.count_nonzero()),
            "raw_guard_response_rms": float((protect @ shift.T).square().mean().sqrt()),
            "guard_endpoints": phase.compare_code(protect_rows, guards_after),
        }
        exports[name] = weight.cpu().contiguous()
    write_json(FIT, record)
    print("Selected", int(active.sum()), "teacher-positive branches at matched written norm", matched_norm, flush=True)
    del code, theta
    gc.collect()
    torch.cuda.empty_cache()
    for name, weight in exports.items():
        export(name, weight, FIT)


def summarize():
    names = protocol.ARM_NAMES
    frozen, _ = protocol.freeze(read_json(protocol.PLAN))
    receipts, outputs = {}, {}
    for name in names:
        path = protocol.WORK / f"assess_{name}.json"
        result = read_json(path)
        verify(protocol.LOCK, result["lock_sha256"])
        outputs[name] = {r["id"]: r for r in result["rows"]}
        receipts[name] = {"output_sha256": sha(path), "checkpoint_sha256": result["checkpoint_sha256"]}
    scores = {}
    for completed in (False, True):
        indicators = {}
        for task, metric in (("gsm_diag", "math"), ("mbpp_diag", "code")):
            ids = [r["row"]["id"] for r in frozen["assess"] if r["row"]["task"] == task]
            paired = [[outputs[name][k] for k in ids] for name in names]
            indicators[metric] = np.asarray([
                [bool(r["correct"]) and (task != "gsm_diag" or not completed or r["finish"] != "length")
                 for r in arm] for arm in paired], dtype=np.float64)
        point, draws = bootstrap(indicators, 10_000, 20261219)
        macro = point["specialty"]
        draw = draws["specialty"]
        scores["completed_math" if completed else "numeric_math"] = {
            "counts": {metric: dict(zip(names, a.sum(axis=1).tolist(), strict=True))
                       for metric, a in indicators.items()},
            "macro_percent": dict(zip(names, macro.tolist(), strict=True)),
            "donor_vs_best_teacher_pp": float(macro[2] - max(macro[:2])),
            "paired_donor_vs_best_teacher_95_pp": np.quantile(draw[2] - draw[:2].max(axis=0), [.025, .975]).tolist(),
            "paired_donor_vs_label_95_pp": np.quantile(draw[2] - draw[3], [.025, .975]).tolist(),
        }
    counts = {k: v["counts"] for k, v in scores.items()}
    passes = all(v["math"]["donor"] > v["math"]["code"] and v["code"]["donor"] >= v["code"]["code"]
                 for v in counts.values())
    passes &= all(v["donor_vs_best_teacher_pp"] >= 0 for v in scores.values())
    receipt = {"lock_sha256": sha(protocol.LOCK), "fit_sha256": sha(FIT), "qualifies": passes,
               "checks": receipts, "scores": scores}
    write_json(SCORES, receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("construct", "summarize"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "construct":
        construct(args.device)
    else:
        summarize()
