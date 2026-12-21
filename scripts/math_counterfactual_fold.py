"""Write a confirmed donor span into one existing BF16 FFN down projection."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_counterfactual_protocol as protocol
from scripts import math_counterfactual_replay as replay
from scripts import math_phase_transfer as phase
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_branch_transfer import margin_directions, protected_margin_system, rounded_at_dose
from scripts.math_code_readiness import read_json

FIT_LOCK = REPORTS / "math_counterfactual_fold_lock.json"
FIT = REPORTS / "math_counterfactual_fold_fit.json"
SCORES = REPORTS / "math_counterfactual_fold_scores.json"
MARGIN = 0.35
MAX_NORM_FRACTION = 0.006
MATRIX_CONFIG = {"guard_rank_floor": 0.0001, "ridge_relative": 0.005}


def freeze():
    study, settings, tok = protocol.freeze()
    result = read_json(replay.OUTCOME)
    verify(protocol.BRANCHES, result["lock_sha256"])
    paired = {(r["case"], r["width"]): r for r in result["pairs"]}
    witnessed = {}
    for trial in read_json(protocol.BRANCHES)["chosen"]:
        endpoint = paired[trial["case"], trial["width"]]
        if endpoint["rescue"]:
            witnessed.setdefault(trial["case"], trial)
    if not witnessed:
        raise ValueError("No branch passed replay verification")
    fit = list(witnessed.values())
    discovery = read_json(protocol.WORK / "discovery_code.json")
    verify(protocol.LOCK, discovery["lock_sha256"])
    done = {r["id"]: r for r in discovery["rows"] if r["correct"] and r["finish"] != "length"}
    math_guards = [
        row["input"] + done[row["row"]["id"]]["generated"][:160]
        for row in study["discovery"] if row["row"]["id"] in done
    ][:3]
    replay_lock = read_json(protocol.BRANCHES)
    spent = {
        "paired_discovery": replay_lock["discovery_input_tokens"],
        "paired_branch_replay": result["replay_input_tokens"],
        "anchor_linearization": sum(len(row["prompt"]) + len(row["target_donor"]) for row in fit),
        "math_and_code_guards": sum(map(len, math_guards + study["code_guard"])),
    }
    if sum(spent.values()) > protocol.CONSTRUCTION_LIMIT:
        raise ValueError("The analytic fold would exceed the frozen construction budget")
    lock = {"script_sha256": sha(__file__), "baseline_lock_sha256": sha(protocol.LOCK),
            "causal_replay_sha256": sha(replay.OUTCOME), "closed_form_helper_sha256": sha(Path("scripts/math_branch_transfer.py")),
            "chosen": fit, "guards": math_guards + study["code_guard"], "spent": spent, "margin": MARGIN,
            "ridge": MATRIX_CONFIG, "max_weight_norm_fraction": MAX_NORM_FRACTION,
            "control": "First split token only at the same state, with actual BF16 norm matched."}
    if FIT_LOCK.exists() and read_json(FIT_LOCK) != lock:
        raise ValueError("The analytic fold changed after it was frozen")
    if not FIT_LOCK.exists():
        write_json(FIT_LOCK, lock)
    return lock, settings, tok


def capture(model, trial):
    """Compute all donor span readouts from a single ordinary causal forward."""
    device = model.lm_head.weight.device
    seq = trial["prompt"] + trial["target_donor"]
    start = len(trial["prompt"]) + trial["split"] - 1
    positions = torch.arange(start, start + trial["width"], device=device)
    saved = {}

    def hook_down(_, args, out):
        saved["key"] = args[0][0, positions].float()
        saved["raw"] = out[0, positions].float()

    def hook_final(_, args):
        saved["residual"] = args[0][0, positions].float()

    block = model.model.layers[-1]
    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(model))
        stack.callback(block.mlp.down_proj.register_forward_hook(hook_down).remove)
        stack.callback(model.model.norm.register_forward_pre_hook(hook_final).remove)
        logits = model(torch.tensor([seq], device=device), logits_to_keep=positions, use_cache=False).logits[0].float()
    saved["logits"] = logits
    return [{k: v[i] for k, v in saved.items()} for i, _ in enumerate(positions)]


def export(name, fitted):
    source = Weights(Path("data/models/olmo-code"))
    folder = protocol.ARTIFACTS / name
    folder.mkdir(parents=True, exist_ok=True)
    receipts = protocol.WORK / "manifests"
    receipts.mkdir(parents=True, exist_ok=True)
    record = {"method": "causal_arithmetic_span_" + name, "lock_sha256": sha(protocol.LOCK),
              "fit_lock_sha256": sha(FIT_LOCK), "fit_audit_sha256": sha(FIT), "changed_tensors": [phase.KEY],
              "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    expected = read_json(phase.SOURCE)["sources"]["code"]["verified_weights_sha256"]
    unchanged = 0
    for shard in sorted(set(source.mapping.values())):
        original = source.path / shard
        with safe_open(original, framework="pt", device="cpu") as stored:
            keys = stored.keys()
            mapping = {k: fitted if k == phase.KEY else stored.get_tensor(k) for k in keys}
            shared = (original, expected[shard]) if phase.KEY not in mapping else None
            _serialize(folder, shard, mapping, record, shared=shared)
            with safe_open(folder / shard, framework="pt", device="cpu") as exported:
                for key, value in mapping.items():
                    if not torch.equal(exported.get_tensor(key), value):
                        raise ValueError(f"Unexpected saved tensor value: {key}")
                    unchanged += key != phase.KEY
    if unchanged != 354 or record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("Other weights or parameter count changed")
    record["tensors_unchanged"] = unchanged
    finalize(name, source, folder, {"results": str(receipts)}, record)
    print("Native weights", name, sha(folder / "fusion.json"), flush=True)


def margin_rows(rows, good):
    scores = torch.stack([r["logits"] for r in rows])
    arange = torch.arange(len(good), device=good.device)
    positive = scores[arange, good].clone()
    scores[arange, good] = -torch.inf
    other, competitors = scores.max(dim=1)
    return positive - other, torch.stack((good, competitors), dim=1)


@torch.inference_mode()
def fit(device):
    conf, settings, tok = freeze()
    torch.cuda.set_device(device)
    model = protocol.load("code", device)
    current = dict(model.named_parameters())[phase.KEY]
    original = current.float()
    trials = conf["chosen"]
    rows = [r for trial in trials for r in capture(model, trial)]
    good = torch.tensor([v for t in trials for v in t["target_donor"][t["split"]:]], device=device)
    before, pair = margin_rows(rows, good)
    needed = (MARGIN - before).clamp_min(0)
    offsets = [sum(t["width"] for t in trials[:i]) for i, _ in enumerate(trials)]
    guards = phase.capture(model, conf["guards"], all_keys=True)
    protected = torch.cat([r["key"][::4] for r in guards])
    keys = torch.stack([r["key"] for r in rows])
    gradients = margin_directions(model, pair, rows)
    updates = {}
    for name, selected in (("witness", list(range(len(rows)))), ("unfiltered", offsets)):
        key_span, grad_span = keys[selected], gradients[selected]
        proj, grads, system, metric = protected_margin_system(key_span, grad_span, protected, MATRIX_CONFIG)
        dual = torch.linalg.solve(system, needed[selected].double())
        delta = ((grads.T * dual) @ proj).float()
        if not torch.isfinite(delta).all() or float(delta.norm()) == 0:
            raise ValueError(f"No finite corrective weight direction for {name}")
        updates[name] = delta, metric
    natural = updates["witness"][0]
    norm = min(float(original.norm()) * MAX_NORM_FRACTION, float(((original + natural).bfloat16().float() - original).norm()))
    if norm <= 0:
        raise ValueError("The predefined edit dose disappeared on the BF16 weight grid")
    audit = {"lock_sha256": sha(FIT_LOCK), "initial_margins": before.tolist(), "tokens": good.tolist(),
             "needed_margin_shift": needed.tolist(), "maximum_matched_displacement": norm, "arms": {}}
    variants = {}
    for name, (delta, metric) in updates.items():
        weight, dose = rounded_at_dose(original, delta, norm)
        if abs(dose["written_frobenius"] / norm - 1) > 0.005:
            raise ValueError("The two arms did not match their actual BF16 dose")
        patch = weight.float() - original
        current.copy_(weight)
        revised = [r for trial in trials for r in capture(model, trial)]
        after, _ = margin_rows(revised, good)
        code_drift = phase.capture(model, conf["guards"])
        same_prompts = [{"row": t["row"], "input": t["prompt"], "limit": t["budget"]} for t in trials]
        observed, preflight = protocol.generate(model, same_prompts, tok, settings)
        audit["arms"][name] = {
            "dose": dose, "solve": metric, "after_margins": after.tolist(), "edited_coordinates": int(patch.count_nonzero()),
            "guard_drift": phase.compare_code(guards, code_drift), "natural_construction_rows": observed,
            "natural_construction_preflight": preflight,
        }
        variants[name] = weight.cpu().contiguous()
    write_json(FIT, audit)
    print("Before and after span margins", before.tolist(),
          {n: r["after_margins"] for n, r in audit["arms"].items()}, flush=True)
    for name, weight in variants.items():
        export(name, weight)


def score():
    frozen, _, _ = protocol.freeze()
    outputs, receipts = {}, {}
    names = protocol.SCORED_NAMES
    for name in names:
        path = protocol.WORK / f"screen_{name}.json"
        data = read_json(path)
        verify(protocol.LOCK, data["lock_sha256"])
        verify(protocol.receipt(name), data["checkpoint_sha256"])
        outputs[name] = {r["id"]: r for r in data["rows"]}
        receipts[name] = {"trace_sha256": sha(path), "checkpoint_sha256": data["checkpoint_sha256"]}
    scores = {}
    for complete in (False, True):
        indicators = {}
        for task, group in (("gsm_diag", "math"), ("mbpp_diag", "code")):
            ids = [x["row"]["id"] for x in frozen["screen"] if x["row"]["task"] == task]
            paired = [[outputs[name][k] for k in ids] for name in names]
            indicators[group] = np.asarray([
                [bool(r["correct"]) and (not complete or task != "gsm_diag" or r["finish"] != "length")
                 for r in arm] for arm in paired], dtype=np.float64)
        point, boot = bootstrap(indicators, 10_000, 20261219)
        macro = point["specialty"]
        draws = boot["specialty"]
        scores["completed" if complete else "raw"] = {
            "counts": {g: dict(zip(names, a.sum(axis=1).tolist(), strict=True)) for g, a in indicators.items()},
            "macro_percent": dict(zip(names, macro.tolist(), strict=True)),
            "witness_vs_best_teacher_pp": float(macro[2] - max(macro[:2])),
            "witness_vs_best_teacher_paired_95": np.quantile(draws[2] - draws[:2].max(axis=0), [.025, .975]).tolist(),
            "witness_vs_first_token_paired_95": np.quantile(draws[2] - draws[3], [.025, .975]).tolist(),
        }
    eligible = all(s["counts"]["math"]["witness"] > s["counts"]["math"]["code"]
                   and s["counts"]["code"]["witness"] >= s["counts"]["code"]["code"]
                   and s["witness_vs_best_teacher_pp"] > 0 for s in scores.values())
    write_json(SCORES, {"lock_sha256": sha(protocol.LOCK), "fold_lock_sha256": sha(FIT_LOCK),
                        "qualifies": eligible, "scores": scores, "receipts": receipts})
    print("qualifies", eligible, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.device)
    else:
        score()
