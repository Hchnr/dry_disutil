"""Select revised-anchor weight groups with verified trajectories and guarded token margins."""

import argparse
import gc
from collections import Counter
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import score as grade
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_delta_path_fold as previous
from scripts import math_revision_trajectory_protocol as protocol
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events
from scripts.report_math_code_channel_formal import paired

INITIAL_LOCK = protocol.FOLDER / "fit_plan.json"
INITIAL_TRACE = protocol.FOLDER / "selected_trajectories.json"
INITIAL_FIT = protocol.FOLDER / "fit.json"
LOCK = protocol.FOLDER / "supplemented_fit_plan.json"
TRACE = protocol.FOLDER / "supplemented_trajectories.json"
FIT = protocol.FOLDER / "supplemented_fit.json"
SUPPLEMENT = protocol.REPORTS / "tf_opd_code31_reference/fit_verified.json"
SUPPLEMENT_RUN = Path("results/ifeval_fusion/tf_opd_code31_reference/trace_code.json")
ROLES = ("guarded-code31", "guarded-direct-code31")
KINDS = ("interpolation", "upgrade_perpendicular")
DOSE = 0.625
ENERGY_LIMIT = 0.55


def seal(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Frozen record differs: {path}")
    else:
        write_json(path, data)
    return data


def freeze():
    protocol.freeze()
    return seal(LOCK, {"source_sha256": sha(Path(__file__)), "protocol_sha256": sha(protocol.LOCK),
                       "initial_fit_sha256": sha(INITIAL_FIT), "initial_lock_sha256": sha(INITIAL_LOCK),
                       "initial_trace_sha256": sha(INITIAL_TRACE), "supplement_sha256": sha(SUPPLEMENT),
                       "guard_top_up": "The initial run found only three code successes and produced no weight. "
                       "Reuse other verified, disjoint MBPP training executions from the identical anchor, "
                       "keeping the original lower bound and original mathematics. No additional generations.",
                       "endpoints": list(KINDS), "coefficient": DOSE, "direct_full_energy_fraction": ENERGY_LIMIT,
                       "avoidance": "Each protected FP32 update is orthogonal to Code3.1 minus Code3 per tensor.",
                       "fit_pairs_limit": 8, "minimum_pairs": 3, "guards_per_task": 6, "minimum_guards_per_task": 4,
                       "prioritize": "Math native, correct and EOS when Code fails to complete correctly; prioritize "
                       "truthful explicit final, then shorter verified natural paths.",
                       "objective": "Paired mean log probability gain and lower quartile across full trajectories. "
                       "Guard the mean of each successful replay's eight smallest matching greedy token margins.",
                       "guard_mean_floor": -0.025, "guard_case_floor": -0.10,
                       "fallback": "If constraints fail, diagnose the lowest violation with positive paired mean, "
                       "or record that all such edits are absent.", "physical_candidates": list(ROLES)})


def native_path(row):
    return {"continuation": row["generated"], "terminal": row["finish"]}


def supplemental_guards(data, plan):
    verify(SUPPLEMENT, plan["supplement_sha256"])
    source = read_json(SUPPLEMENT)
    verify(SUPPLEMENT_RUN, source["checksums"][str(SUPPLEMENT_RUN)])
    observed = read_json(SUPPLEMENT_RUN)
    verify(protocol.receipt("code"), observed["checkpoint_sha256"])
    raw = {r["id"]: r for r in observed["rows"]}
    wanted = {protocol.normalized(r["row"]["question"]) for v in data["cohorts"].values() for r in v}
    groups = set().union(*(protocol.grams(protocol.words(r["row"]["question"]))
                           for v in data["cohorts"].values() for r in v))
    tok = Tokenizer.from_file(data["settings"]["tokenizer"])
    guards = []
    for x in source["inputs"]["code"]:
        row = x["row"]
        name = row["id"]
        official_id = int(name.rsplit("-", 1)[1])
        if not 601 <= official_id <= 974 or not raw[name]["correct"] or raw[name]["finish"] == "length":
            raise ValueError("Only validated native training programs may supplement the guard")
        if protocol.normalized(row["question"]) in wanted or protocol.grams(protocol.words(row["question"])) & groups:
            continue
        target = x["completion"]
        if target != raw[name]["generated"][:len(target)] or not grade(row, tok.decode(target, skip_special_tokens=False))["correct"]:
            raise ValueError(f"Supplementary raw code prefix failed verification: {name}")
        guards.append({"id": name, "input": x["input"], "continuation": target,
                       "terminal": "stop", "domain": "code", "prefer": False})
    return guards, source["counts"]["code"]


def select_traces(plan):
    data = protocol.freeze()
    outputs = {n: protocol.checked("trace", n) for n in ("code", "math")}
    lookups = {n: {r["id"]: r for r in x["rows"]} for n, x in outputs.items()}
    pairs = []
    guard_options = {"math": [], "code": []}
    witness = Counter()
    for wrapped in data["cohorts"]["trace"]:
        item = wrapped["row"]
        uid = item["id"]
        base = {"id": uid, "input": wrapped["input"]}
        code = lookups["code"][uid]
        code_ok = code["correct"] and code["finish"] != "length"
        if item["task"] == "mbpp_diag":
            if code_ok:
                guard_options["code"].append(base | native_path(code) | {"domain": "code", "prefer": True})
            continue
        math = lookups["math"][uid]
        math_ok = math["correct"] and math["finish"] == "eos"
        witness["code_naturally_correct"] += code_ok
        witness["math_eos_correct"] += math_ok
        if code_ok:
            guard_options["math"].append(base | native_path(code) | {"domain": "math", "prefer": not math_ok})
        elif math_ok and code["generated"] and math["generated"]:
            explicit = any(e["category"] == "explicit_final" for e in events(math["text"], item["answer"]))
            pairs.append(base | {"good": native_path(math), "bad": native_path(code), "explicit_final": explicit})
    pairs.sort(key=lambda r: (not r["explicit_final"], len(r["good"]["continuation"]) + len(r["bad"]["continuation"]),
                              r["id"]))
    witness["original_code_guards"] = len(guard_options["code"])
    extra, extra_cost = supplemental_guards(data, plan)
    guard_options["code"].extend(extra)
    witness["verified_disjoint_supplemental_code_guards"] = len(extra)
    guards = []
    for domain, entries in guard_options.items():
        entries.sort(key=lambda r: (not r["prefer"], len(r["continuation"]), r["id"]))
        witness["available_" + domain + "_guards"] = len(entries)
        guards.extend(entries[:plan["guards_per_task"]])
    witness["eligible_pairs"] = len(pairs)
    witness["explicit_pairs"] = sum(p["explicit_final"] for p in pairs)
    pairs = pairs[:plan["fit_pairs_limit"]]
    ready = len(pairs) >= plan["minimum_pairs"] and all(
        len(g) >= plan["minimum_guards_per_task"] for g in guard_options.values())
    steps = sum(2 * len(r["input"]) + len(r["good"]["continuation"]) + len(r["bad"]["continuation"]) for r in pairs)
    steps += sum(len(r["input"]) + len(r["continuation"]) for r in guards)
    trace = seal(TRACE, {"fit_plan_sha256": sha(LOCK), "witness": dict(witness), "qualified_fit": ready,
                         "pairs": pairs, "guards": guards, "replay_positions_with_forward_inputs": steps,
                         "reused_companion_code_screen_cost": extra_cost,
                         "screen_cost": {n: {k: r[k] for k in ("input_positions", "generated_positions")}
                                         for n, r in outputs.items()},
                         "traces_sha256": {n: sha(protocol.WORK / f"trace_{n}.json") for n in outputs}})
    print("qualified trajectories", trace["witness"], "ready", ready, "replay positions", steps, flush=True)
    return trace


def endpoints(w, old, donor):
    base = w.float()
    upgrade = base - old.float()
    move = donor.float() - base
    energy = upgrade.square().sum(dtype=torch.float64)
    scale = (move * upgrade).sum(dtype=torch.float64) / energy.clamp_min(1e-30)
    direct = torch.lerp(base, donor.float(), DOSE).bfloat16()
    protected = (base + DOSE * (move - scale.float() * upgrade)).bfloat16()
    shifts = [p.float() - base for p in (direct, protected)]
    measures = torch.stack([torch.stack((d.square().sum(dtype=torch.float64),
                                         (d * upgrade).sum(dtype=torch.float64))) for d in shifts])
    return (direct, protected), measures, energy


def guard_score(model, entry, device, stop_ids):
    prompt_tokens, answer = entry["input"], entry["continuation"]
    tokens = torch.tensor([prompt_tokens + answer], device=device)
    target = torch.tensor(answer, device=device)
    eos = entry["terminal"] == "eos"
    start = len(prompt_tokens) - 1
    idx = torch.arange(start, start + len(answer) + eos, device=device)
    logits = model(tokens, logits_to_keep=idx, use_cache=False).logits[0].float()
    values, chosen = logits[:len(answer)].topk(2, dim=-1)
    rival = torch.where(chosen[:, 0] == target, values[:, 1], values[:, 0])
    margins = logits[:len(answer)].gather(1, target[:, None]).squeeze(1) - rival
    if eos:
        final = logits[-1]
        indices = torch.arange(final.numel(), device=device)
        stop = torch.isin(indices, stop_ids)
        margin = final[stop].max() - final.masked_fill(stop, -torch.inf).max()
        margins = torch.cat((margins, margin[None]))
    valid = margins[margins.detach() >= 0]
    if valid.numel() < 4:
        raise ValueError(f"Replay contains fewer than four matching token decisions for {entry['id']}")
    return valid.topk(min(8, valid.numel()), largest=False).values.mean(), valid.numel()


def select_mask(gain, good, guards, energies, domains, direct_only=False):
    g = energies.shape[0]
    states = np.asarray(list(product((0, 1) if direct_only else (0, 1, 2), repeat=g)), dtype=np.int8)
    choice = np.stack((states == 1, states == 2), axis=-1).reshape(len(states), -1)
    spent = choice @ energies.ravel()
    effects = choice @ gain.T
    protected = choice @ guards.T
    means = effects.mean(axis=1)
    quartile = np.quantile(effects, 0.25, axis=1)
    good_mean = (choice @ good.T).mean(axis=1)
    code = protected[:, domains == "code"]
    math = protected[:, domains == "math"]
    budget = (spent > 0) & (spent <= ENERGY_LIMIT * energies[:, 0].sum()) & (means > 0)
    violation = np.maximum(-good_mean, 0) + np.maximum(-0.025 - code.mean(1), 0)
    violation += np.maximum(-0.025 - math.mean(1), 0)
    violation += np.maximum(-0.10 - protected.min(axis=1), 0)
    feasible = budget & (violation <= 1e-10)
    allowed = np.flatnonzero(feasible if feasible.any() else budget)
    if not len(allowed):
        return None
    utility = 0.65 * means + 0.35 * quartile
    i = min(allowed, key=lambda j: (float(violation[j]), -float(utility[j]), float(spent[j])))
    return {"state": states[i].tolist(), "feasible_count": int(feasible.sum()),
            "feasible": bool(feasible[i]), "violation": float(violation[i]), "predicted_movement": float(spent[i]),
            "predicted_math_mean": float(means[i]), "predicted_math_quartile": float(quartile[i]),
            "predicted_good_mean": float(good_mean[i]), "predicted_code_guard_mean": float(code[i].mean()),
            "predicted_math_guard_mean": float(math[i].mean()), "predicted_guard_worst": float(protected[i].min())}


def measure(model, trace, device, settings):
    groups = previous.task_groups()
    params = dict(model.named_parameters())
    weights = [Weights(protocol.MODELS[k]) for k in ("legacy", "math")]
    controls = torch.zeros((previous.GROUPS, 2), dtype=torch.float32, device=device, requires_grad=True)
    stops = torch.tensor(settings["stops"], device=device)
    stats = torch.zeros((previous.GROUPS, 2, 2), dtype=torch.float64, device=device)
    upgrade_energy = torch.zeros(previous.GROUPS, dtype=torch.float64, device=device)
    scores, slopes = {}, {}

    def hook(group, anchor, stored):
        def apply(_, inputs, out):
            with torch.no_grad():
                state = inputs[0].detach().float()
                base = anchor.float()
                delta_values = [F.linear(state, x.float() - base) for x in stored]
            edit = controls[group, 0] * delta_values[0] + controls[group, 1] * delta_values[1]
            return out + edit.to(out.dtype)
        return apply

    def measure_value(value):
        grad, = torch.autograd.grad(value, controls)
        if not torch.isfinite(grad).all() or not torch.isfinite(value):
            raise ValueError("Nonfinite directional measure")
        return float(value.detach()), grad.detach().cpu().numpy().ravel()

    torch.cuda.reset_peak_memory_stats(device)
    with ExitStack() as stack, olmo_layer_rope(model):
        raw = [{p: stack.enter_context(safe_open(s.path / p, framework="pt", device="cpu"))
                for p in sorted(set(s.mapping.values()))} for s in weights]
        for key, group in groups.items():
            with torch.no_grad():
                old, donor = [r[s.mapping[key]].get_tensor(key).to(device) for r, s in zip(raw, weights, strict=True)]
                stored, audit, upgrade = endpoints(params[key], old, donor)
                stats[group] += audit
                upgrade_energy[group] += upgrade
            layer = model.get_submodule(key.removesuffix(".weight"))
            stack.callback(layer.register_forward_hook(hook(group, params[key], stored)).remove)
        for row in trace["pairs"]:
            name = row["id"]
            scores[name], slopes[name] = {}, {}
            for kind in ("good", "bad"):
                entry = {"input": row["input"]} | row[kind]
                score, grad = measure_value(previous.log_score(model, entry, device, stops))
                scores[name][kind], slopes[name][kind] = score, grad
            print("pair", name, row["explicit_final"], scores[name], flush=True)
        for row in trace["guards"]:
            name = row["id"]
            value, matched = guard_score(model, row, device, stops)
            score, grad = measure_value(value)
            scores[name], slopes[name] = {"guard": score, "matching": matched}, {"guard": grad}
            print("guard", name, score, matched, flush=True)
    return scores, slopes, stats.cpu().numpy(), upgrade_energy.cpu().tolist(), torch.cuda.max_memory_allocated(device)


def fit(plan, device):
    traces = select_traces(plan)
    if FIT.exists():
        prior = read_json(FIT)
        verify(LOCK, prior["fit_plan_sha256"])
        verify(TRACE, prior["trajectories_sha256"])
        return prior
    result = {"fit_plan_sha256": sha(LOCK), "trajectories_sha256": sha(TRACE), "choices": {}}
    if not traces["qualified_fit"]:
        write_json(FIT, result | {"disposition": "insufficient naturally verified construction trajectories"})
        return read_json(FIT)
    frozen = protocol.freeze()
    for r in protocol.MODELS:
        protocol.verify_checkpoint(r, frozen)
    torch.cuda.set_device(device)
    model = load_model(protocol.MODELS["code"], device)
    model.requires_grad_(False)
    scores, slopes, stats, upgrade_energy, peak = measure(model, traces, device, frozen["settings"])
    del model
    gc.collect()
    torch.cuda.empty_cache()
    good = np.stack([slopes[r["id"]]["good"] for r in traces["pairs"]])
    bad = np.stack([slopes[r["id"]]["bad"] for r in traces["pairs"]])
    guard = np.stack([slopes[r["id"]]["guard"] for r in traces["guards"]])
    domains = np.asarray([r["domain"] for r in traces["guards"]])
    energy = stats[:, :, 0]
    choices = {r: select_mask(good - bad, good, guard, energy, domains, direct_only=i == 1)
               for i, r in enumerate(ROLES)}
    if all(choices.values()) and choices[ROLES[0]]["state"] == choices[ROLES[1]]["state"]:
        choices[ROLES[1]]["same_state_as"] = ROLES[0]
    result.update(choices=choices, anchor_replay=scores,
                  derivatives={key: {k: v.tolist() for k, v in entry.items()} for key, entry in slopes.items()},
                  group_move_energy=energy.tolist(), group_dot_with_upgrade=stats[:, :, 1].tolist(),
                  upgrade_energy=upgrade_energy, peak_allocated_bytes=peak)
    write_json(FIT, result)
    print("selected states", choices, flush=True)
    return result


@torch.inference_mode()
def export(role, state, device):
    destination = protocol.ARTIFACTS / role
    if (destination / "fusion.json").exists():
        verify(FIT, read_json(destination / "fusion.json")["fit_sha256"])
        return
    source, legacy, donor = [Weights(protocol.MODELS[r]) for r in ("code", "legacy", "math")]
    groups = previous.task_groups()
    destination.mkdir(parents=True, exist_ok=True)
    protocol.WORK.mkdir(parents=True, exist_ok=True)
    record = {"method": role, "lock_sha256": sha(protocol.LOCK), "fit_sha256": sha(FIT), "chosen_states": state,
              "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    physical = torch.zeros((previous.GROUPS, 2), dtype=torch.float64, device=device)
    with ExitStack() as stack:
        opened = [{p: stack.enter_context(safe_open(w.path / p, framework="pt", device="cpu"))
                   for p in sorted(set(w.mapping.values()))} for w in (source, legacy, donor)]
        for name, file in opened[0].items():
            keys = file.keys()
            tensors = {}
            changed = False
            for key in keys:
                old = file.get_tensor(key)
                group = groups.get(key)
                if group is None or not state[group]:
                    tensors[key] = old
                    continue
                before, teacher = [r[w.mapping[key]].get_tensor(key).to(device)
                                   for r, w in zip(opened[1:], (legacy, donor), strict=True)]
                options, audit, _ = endpoints(old.to(device), before, teacher)
                picked = state[group] - 1
                tensors[key] = options[picked].cpu()
                physical[group] += audit[picked]
                changed = True
            same = None if changed else (source.path / name, source.source["weights"][name])
            saved, _ = _serialize(destination, name, tensors, record, shared=same)
            with safe_open(saved, framework="pt", device="cpu") as reloaded:
                if any(not torch.equal(weight, reloaded.get_tensor(key)) for key, weight in tensors.items()):
                    raise ValueError(f"Reload verification differs in {name}")
    if record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("The final model needs the anchor parameter count")
    record["actual_group_squared_movement"] = physical[:, 0].cpu().tolist()
    record["actual_group_dot_with_upgrade"] = physical[:, 1].cpu().tolist()
    finalize(role, source, destination, {"results": str(protocol.WORK)}, record)
    print("exported", role, sum(record["actual_group_squared_movement"]), sha(destination / "fusion.json"), flush=True)


def report(stage):
    frozen = protocol.freeze()
    fitting = read_json(FIT)
    verify(LOCK, fitting["fit_plan_sha256"])
    active = [r for r, candidate in fitting["choices"].items() if candidate and "same_state_as" not in candidate]
    roles = ("code", "math", *active)
    model_rows = [protocol.checked(stage, n) for n in roles]
    lookups = [{r["id"]: r for r in model["rows"]} for model in model_rows]
    cohort = frozen["cohorts"][stage]
    expected = {r["row"]["id"] for r in cohort}
    if any(set(r) != expected or len(r) != len(m["rows"]) for r, m in zip(lookups, model_rows, strict=True)):
        raise ValueError("The assessment did not use exactly the frozen IDs")
    arithmetic = [item["row"]["id"] for item in cohort if item["row"]["task"] == "gsm_diag"]
    programs = [item["row"]["id"] for item in cohort if item["row"]["task"] == "mbpp_diag"]
    raw = np.asarray([[r[i]["correct"] for i in arithmetic] for r in lookups], dtype=float)
    complete = np.asarray([[r[i]["correct"] and r[i]["finish"] != "length" for i in arithmetic] for r in lookups],
                          dtype=float)
    executions = np.asarray([[r[i]["correct"] for i in programs] for r in lookups], dtype=float)
    clear_final = {item["row"]["id"]: item["row"]["answer"] for item in cohort if item["row"]["task"] == "gsm_diag"}
    strict = [sum(lookups[j][i]["correct"] and any(e["category"] == "explicit_final"
                  for e in events(lookups[j][i]["text"], clear_final[i])) for i in arithmetic)
              for j in range(len(lookups))]
    point, draws = bootstrap({"raw_math": raw, "mbpp_execution": executions}, 10_000, 20261219)
    comp, comp_draw = bootstrap({"completed_math": complete}, 10_000, 20261219)
    gates = {}
    for i, role in enumerate(roles[2:], 2):
        passed = (raw[i].sum() >= raw[0].sum() and complete[i].sum() >= complete[0].sum()
                  and (raw[i].sum() > raw[0].sum() or complete[i].sum() > complete[0].sum())
                  and executions[i].sum() >= executions[0].sum()
                  and point["specialty"][i] > point["specialty"][:2].max())
        gates[role] = {"passed_assessment": bool(passed), "passed_fit": fitting["choices"][role]["feasible"],
                       "raw_math_vs_code": paired(point["raw_math"][i]-point["raw_math"][0],
                                                  draws["raw_math"][i]-draws["raw_math"][0]),
                       "complete_math_vs_code": paired(comp["completed_math"][i]-comp["completed_math"][0],
                                                       comp_draw["completed_math"][i]-comp_draw["completed_math"][0]),
                       "macro_vs_best_teacher": paired(point["specialty"][i]-point["specialty"][:2].max(),
                                                       draws["specialty"][i]-draws["specialty"][:2].max(axis=0)),
                       "code_gains": int(((executions[i] == 1) & (executions[0] == 0)).sum()),
                       "code_losses": int(((executions[i] == 0) & (executions[0] == 1)).sum())}
    metrics = {"raw": raw.sum(1), "completed": complete.sum(1), "execution": executions.sum(1), "explicit": strict}
    result = {"stage": stage, "protocol_sha256": sha(protocol.LOCK), "fit_sha256": sha(FIT),
              "denominators": [len(arithmetic), len(programs)], "gates": gates,
              "counts": {m: dict(zip(roles, map(int, v), strict=True)) for m, v in metrics.items()},
              "specialty_percent": dict(zip(roles, point["specialty"].tolist(), strict=True)),
              "generation_sha256": {r: sha(protocol.WORK / f"{stage}_{r}.json") for r in roles}}
    write_json(protocol.FOLDER / f"{stage}_scores.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "select", "fit", "report"))
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--assessment", choices=("development", "reserve"), default="development")
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    elif args.stage == "select":
        select_traces(plan)
    elif args.stage == "fit":
        result = fit(plan, args.device)
        for role, candidate in result["choices"].items():
            if candidate and "same_state_as" not in candidate:
                export(role, candidate["state"], args.device)
    else:
        report(args.assessment)
