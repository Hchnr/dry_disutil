"""Choose exact BF16 teacher deltas using whole-trajectory directional gradients."""

import argparse
import gc
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_delta_path_protocol as protocol
from scripts import math_phase_transfer as phase
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

FIT_LOCK = REPORTS / "math_delta_path_fit_lock.json"
FIT = REPORTS / "math_delta_path_fit.json"
LAYERS_PER_BAND = 8
GROUPS = 8
DOSE = 0.625
MAX_ENERGY = 0.55
MIN_ADVANTAGE = 0.001
CODE_GUARD_MEAN_MAX = 0.006
CODE_GUARD_CASE_MAX = 0.030
SEED = 20261219
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
FEED_FORWARD = ("gate_proj", "up_proj", "down_proj")


def task_groups():
    result = {}
    for layer in range(32):
        for sub, projections, index in (("self_attn", ATTENTION, 0), ("mlp", FEED_FORWARD, 1)):
            group = 2 * (layer // LAYERS_PER_BAND) + index
            for name in projections:
                result[f"model.layers.{layer}.{sub}.{name}.weight"] = group
    return result


def choose_trajectories():
    frozen, _, tok = protocol.plan()
    bases = {role: protocol.checked_run("trace", role) for role in protocol.ROLES[:2]}
    traces = {role: {r["id"]: r for r in data["rows"]} for role, data in bases.items()}
    cases = frozen["cohort"]["trace"]
    prior_cost = sum(len(case["input"]) + len(traces[n][case["row"]["id"]]["generated"])
                     for n in protocol.ROLES[:2] for case in cases)
    historic = read_json(protocol.counter.LOCK)["discovery"]
    old_files = {}
    history_cost = 0
    for role in protocol.ROLES[:2]:
        file = protocol.counter.WORK / f"discovery_{role}.json"
        prior = read_json(file)
        verify(protocol.counter.LOCK, prior["lock_sha256"])
        verify(protocol.receipt(role), prior["checkpoint_sha256"])
        reused = {r["id"]: r for r in prior["rows"]}
        history_cost += sum(len(r["input"]) + len(reused[r["row"]["id"]]["generated"]) for r in historic)
        traces[role].update(reused)
        old_files[role] = sha(file)
    guards = [{"id": r["row"]["id"], "input": r["ids"], "continuation": r["ref_ids"][len(r["ids"]):],
               "terminal": None, "kind": "Code natural and executed"} for r in frozen["guards"]]
    options, math_guard = [], []

    def path(which, stop, kind):
        return {"continuation": which, "terminal": stop, "kind": kind}

    for case in cases + historic:
        row = case["row"]
        code, math = (traces[role][row["id"]] for role in protocol.ROLES[:2])
        anchor_complete = bool(code["correct"] and code["finish"] != "length")
        donor_complete = bool(math["correct"] and math["finish"] != "length")
        base = {"id": row["id"], "input": case["input"]}
        negative = path(code["generated"], code["finish"], "Code native")
        if anchor_complete:
            math_guard.append(base | negative)
            continue
        if donor_complete:
            positive = path(math["generated"], math["finish"], "Math native and complete")
        elif "author_solution" not in row:
            continue
        else:
            positive = path(phase.ids(tok, row["author_solution"]), None, "dataset author solution")
        if not positive["continuation"] or not negative["continuation"]:
            continue
        cost = 2 * len(case["input"]) + len(positive["continuation"]) + len(negative["continuation"])
        options.append(base | {"good": positive, "bad": negative, "cost": cost})
    options.sort(key=lambda r: (r["good"]["kind"] != "Math native and complete", r["cost"], r["id"]))
    math_guard.sort(key=lambda r: (len(r["continuation"]), r["id"]))
    guards += [r | {"kind": "Code math and complete"} for r in math_guard[:2]]
    guard_cost = sum(len(g["input"]) + len(g["continuation"]) for g in guards)
    budget = protocol.TRIAL_TOKEN_CAP - prior_cost - guard_cost
    selected = []
    for option in options:
        if option["cost"] <= budget:
            selected.append(option)
            budget -= option["cost"]
        if len(selected) == 6:
            break
    if len(selected) < 2 or not any(r["good"]["kind"] == "Math native and complete" for r in selected):
        raise ValueError(f"No adequate verified trajectories inside the calibration budget: {len(selected)} pairs")
    manifest = {
        "script_sha256": sha(__file__), "protocol_sha256": sha(protocol.LOCK),
        "traces_sha256": {r: sha(protocol.data_path("trace", r)) for r in protocol.ROLES[:2]},
        "reused_old_construction_trace_sha256": old_files, "history_screen_tokens": history_cost,
        "pairs": selected, "guards": guards, "discovery_tokens": prior_cost,
        "guard_tokens": guard_cost, "paired_replay_tokens": sum(r["cost"] for r in selected),
        "config": {"dose": DOSE, "energy_fraction_max": MAX_ENERGY, "groups": task_groups(),
                   "code_guard_mean_max": CODE_GUARD_MEAN_MAX, "code_guard_max": CODE_GUARD_CASE_MAX,
                   "minimum_predicted_mean_advantage": MIN_ADVANTAGE},
    }
    if FIT_LOCK.exists() and read_json(FIT_LOCK) != manifest:
        raise ValueError("The directional protocol changed after its lock")
    if not FIT_LOCK.exists():
        write_json(FIT_LOCK, manifest)
    return manifest


def log_score(model, item, device, stop_ids):
    prefix, predicted = item["input"], item["continuation"]
    if not prefix or not predicted:
        raise ValueError("Every weighted trajectory requires a prompt and actual continuation")
    sequence = torch.tensor([prefix + predicted], device=device)
    targets = torch.tensor(predicted, device=device)
    start = len(prefix) - 1
    stop = item["terminal"] == "eos"
    positions = torch.arange(start, start + len(targets) + stop, device=device)
    logits = model(sequence, logits_to_keep=positions, use_cache=False).logits[0].float()
    base_losses = torch.logsumexp(logits, dim=-1)
    chosen = logits[:len(targets), :].gather(1, targets[:, None]).squeeze(1)
    token_sum = (chosen - base_losses[:len(targets)]).sum()
    if stop:
        token_sum = token_sum + torch.logsumexp(logits[-1, stop_ids], dim=0) - base_losses[-1]
    return token_sum / len(positions)


def rounded_source(anchor, teacher):
    """Return the physically stored endpoint of each source direction."""
    return torch.lerp(anchor.float(), teacher.float(), DOSE).bfloat16()


def contributions(model, fit, stop_ids, device):
    source = Weights(Path("data/models/olmo-math31"))
    parameters = dict(model.named_parameters())
    groups = task_groups()
    group_energy = torch.zeros(GROUPS, dtype=torch.float64, device=device)
    controls = torch.zeros(GROUPS, device=device, dtype=torch.float32, requires_grad=True)
    grad_data, anchor_data = {}, {}
    tensor_energy = {}

    def add_delta(index, difference):
        def edit(_, inputs, output):
            # At zero perturbation, only the coefficient derivative needs this projection.
            target = F.linear(inputs[0].detach().float(), difference)
            return output + (controls[index] * target).to(output.dtype)
        return edit

    def probe(entry):
        value = log_score(model, entry, device, stop_ids)
        grad, = torch.autograd.grad(value, (controls,))
        return float(value.detach()), grad.detach().double().cpu().numpy()

    with ExitStack() as handlers, olmo_layer_rope(model):
        for filename, digest in read_json(phase.SOURCE)["sources"]["math31"]["verified_weights_sha256"].items():
            verify(source.path / filename, digest)
            with safe_open(source.path / filename, framework="pt", device="cpu") as shard:
                keys = shard.keys()
                for key in keys:
                    if key not in groups:
                        continue
                    original = parameters[key]
                    stored = rounded_source(original, shard.get_tensor(key).to(device))
                    difference = stored.float() - original.float()
                    energy = difference.square().sum(dtype=torch.float64)
                    group_energy[groups[key]] += energy
                    tensor_energy[key] = float(energy)
                    module = model.get_submodule(key.removesuffix(".weight"))
                    handlers.callback(module.register_forward_hook(add_delta(groups[key], difference)).remove)
        if set(groups) != set(tensor_energy):
            raise ValueError("A source-defined directional tensor is missing")
        for case in fit["pairs"]:
            pair = [{"input": case["input"]} | case[part] for part in ("good", "bad")]
            good_score, good_gradient = probe(pair[0])
            bad_score, bad_gradient = probe(pair[1])
            anchor_data[case["id"]] = {"good": good_score, "bad": bad_score}
            grad_data[case["id"]] = {"good": good_gradient, "bad": bad_gradient}
            print("Path derivative", case["id"], (good_gradient - bad_gradient).round(4), flush=True)
        for guard in fit["guards"]:
            anchor, grad = probe(guard)
            anchor_data[guard["id"]] = {"guard": anchor}
            grad_data[guard["id"]] = {"guard": grad}
    return grad_data, anchor_data, group_energy.tolist(), tensor_energy


def select(fit, gradients, energy):
    math_good = np.stack([gradients[r["id"]]["good"] for r in fit["pairs"]])
    math_diff = math_good - np.stack([gradients[r["id"]]["bad"] for r in fit["pairs"]])
    guards = np.stack([gradients[r["id"]]["guard"] for r in fit["guards"]])
    candidates = []
    for state in product((0, 1), repeat=GROUPS):
        mask = np.asarray(state)
        fraction = float(mask @ energy / sum(energy))
        gain = math_diff @ mask
        safety = guards @ mask
        chosen = (
            0 < fraction <= MAX_ENERGY and gain.mean() >= MIN_ADVANTAGE
            and (math_good @ mask).mean() >= 0
            and safety.mean() >= -CODE_GUARD_MEAN_MAX and safety.min() >= -CODE_GUARD_CASE_MAX
        )
        if chosen:
            utility = 0.65 * gain.mean() + 0.35 * np.quantile(gain, 0.25)
            candidates.append((float(utility), -fraction, state))
    if not candidates:
        return None, 0
    return max(candidates)[2], len(candidates)


@torch.no_grad()
def weights_for(original, teacher, name, group, selected, density, generator):
    if name == "directional" and selected[group] == 0:
        return original
    target = rounded_source(original, teacher)
    if name == "uniform":
        keep = torch.rand(target.shape, device=target.device, generator=generator) < density
        return torch.where(keep, target, original)
    return target


@torch.inference_mode()
def export(name, selected, density, audit):
    source, math = (Weights(Path("data/models") / alias) for alias in ("olmo-code", "olmo-math31"))
    folder = protocol.ARTIFACTS / name
    folder.mkdir(parents=True, exist_ok=True)
    receipts = protocol.WORK / "manifests"
    receipts.mkdir(parents=True, exist_ok=True)
    groups = task_groups()
    native_hashes = read_json(phase.SOURCE)["sources"]["code"]["verified_weights_sha256"]
    math_hashes = read_json(phase.SOURCE)["sources"]["math31"]["verified_weights_sha256"]
    generator = torch.Generator().manual_seed(SEED)
    energy = np.zeros(GROUPS, dtype=np.float64)
    record = {"method": "trajectory_direction_" + name, "lock_sha256": sha(protocol.LOCK),
              "fit_lock_sha256": sha(FIT_LOCK), "fit_sha256": sha(audit), "shards": {},
              "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    changed, unchanged = [], 0
    for shard in sorted(set(source.mapping.values())):
        base_path = source.path / shard
        verify(base_path, native_hashes[shard])
        with ExitStack() as files:
            base = files.enter_context(safe_open(base_path, framework="pt", device="cpu"))
            donor = {}
            weights = {}
            keys = base.keys()
            changed_shard = False
            for key in keys:
                original = base.get_tensor(key)
                group = groups.get(key)
                if group is None or (name == "directional" and not selected[group]):
                    weights[key] = original
                    unchanged += 1
                    continue
                filename = math.mapping[key]
                if filename not in donor:
                    verify(math.path / filename, math_hashes[filename])
                    donor[filename] = files.enter_context(safe_open(math.path / filename, framework="pt", device="cpu"))
                weights[key] = weights_for(original, donor[filename].get_tensor(key), name, group,
                                           selected, density, generator)
                shift = weights[key].float() - original.float()
                value = float(shift.square().sum(dtype=torch.float64))
                energy[group] += value
                if value:
                    changed_shard = True
                    changed.append(key)
                else:
                    unchanged += 1
            _serialize(folder, shard, weights, record, shared=None if changed_shard else (base_path, native_hashes[shard]))
            with safe_open(folder / shard, framework="pt", device="cpu") as check:
                if any(not torch.equal(value, check.get_tensor(key)) for key, value in weights.items()):
                    raise ValueError("Physical export disagrees with the selected teacher tensors")
    if record["index"]["metadata"]["total_parameters"] != 7_298_011_136 or len(changed) + unchanged != 355:
        raise ValueError("Physical student budget or tensor inventory changed")
    record |= {"actual_squared_displacement": energy.tolist(), "changed_tensors": changed, "unchanged": unchanged}
    finalize(name, source, folder, {"results": str(receipts)}, record)
    print(name, len(changed), energy.sum(), sha(folder / "fusion.json"), flush=True)
    return float(energy.sum())


def construct(device):
    frozen, settings, _ = protocol.plan()
    fit = choose_trajectories()
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    model = phase.load("code", device).requires_grad_(False)
    gradients, baseline, energy, per_tensor = contributions(model, fit, settings["stops"], device)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    chosen, feasible = select(fit, gradients, energy)
    audit = {"fit_lock_sha256": sha(FIT_LOCK), "gradient": {k: {q: x.tolist() for q, x in v.items()}
                                                         for k, v in gradients.items()},
             "anchor_scores": baseline, "group_energy": energy, "matrix_energy": per_tensor,
             "selected": chosen, "feasible_subsets": feasible,
             "gradient_calls": 2 * len(fit["pairs"]) + len(fit["guards"]),
             "primary_fit_tokens": fit["guard_tokens"] + fit["paired_replay_tokens"],
             "earlier_screen_tokens": fit["discovery_tokens"],
             "reused_experiment_screen_tokens": fit["history_screen_tokens"],
             "source_trajectory_cost_separately_reported": frozen["guard_source_sha256"]}
    write_json(FIT, audit)
    if chosen is None:
        print("Held the Code anchor: no feasible improvement in a source-defined BF16 direction", flush=True)
        return
    density = float(np.asarray(chosen) @ energy / sum(energy))
    directional = export("directional", chosen, density, FIT)
    uniform = export("uniform", chosen, density, FIT)
    if abs(uniform / directional - 1) >= 0.01:
        raise ValueError("The same-direction random control did not match realized edit energy")


def score(stage):
    frozen, _, _ = protocol.plan()
    names = protocol.ROLES
    outcomes = {r: protocol.checked_run(stage, r) for r in names}
    output = {r: {y["id"]: y for y in data["rows"]} for r, data in outcomes.items()}
    scores = {}
    for require_complete in (False, True):
        metrics = {}
        for task, family in (("gsm_diag", "math"), ("mbpp_diag", "code")):
            ids = [x["row"]["id"] for x in frozen["cohort"][stage] if x["row"]["task"] == task]
            metrics[family] = np.asarray([
                [bool(output[n][i]["correct"]) and (not require_complete or family != "math" or
                                                    output[n][i]["finish"] != "length") for i in ids]
                for n in names], dtype=np.float64)
        point, draws = bootstrap(metrics, 10_000, SEED)
        macro = point["specialty"]
        pairs = draws["specialty"]
        scores["completed" if require_complete else "raw"] = {
            "counts": {k: dict(zip(names, a.sum(axis=1).tolist(), strict=True)) for k, a in metrics.items()},
            "macro_percent": dict(zip(names, macro.tolist(), strict=True)),
            "vs_best_teacher_pp": float(macro[2] - max(macro[:2])),
            "paired_vs_best_teacher_95_pp": np.quantile(pairs[2] - pairs[:2].max(axis=0), [.025, .975]).tolist(),
            "paired_vs_uniform_95_pp": np.quantile(pairs[2] - pairs[3], [.025, .975]).tolist(),
        }
    qualifies = all(r["counts"]["math"]["directional"] > r["counts"]["math"]["code"]
                    and r["counts"]["code"]["directional"] >= r["counts"]["code"]["code"]
                    and r["vs_best_teacher_pp"] > 0 for r in scores.values())
    write_json(REPORTS / f"math_delta_path_{stage}_scores.json",
               {"lock_sha256": sha(protocol.LOCK), "fit_sha256": sha(FIT), "scores": scores, "qualifies": qualifies,
                "receipts": {n: sha(protocol.data_path(stage, n)) for n in names}})
    print(stage, "qualifies", qualifies, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("construct", "develop", "holdout"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "construct":
        construct(args.device)
    else:
        score(args.action)
