"""Mine proven native joint histories and fold a shared low-rank expert writeback."""

import argparse
import gc
import hashlib
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_expert_branch_writeback as exp

io, trial = exp.io, exp.support
LOCK = exp.REPORT / "fit_protocol.json"


def freeze(plan):
    if LOCK.exists():
        d = trial.read(LOCK)
        io.verify(exp.LOCK, d["baseline_protocol_sha256"])
        io.verify(Path(__file__), d["fit_script_sha256"])
        return d
    lock = {
        "baseline_protocol_sha256": io.sha(exp.LOCK),
        "fit_script_sha256": io.sha(Path(__file__)),
        "selection": "Per failed anchor domain item choose first successful teacher from frozen expert order containing a genuine divergence. Test exactly 1, then up to 4 native actions in original cache, if safe. Keep only anchor traces strictly successful after release and that still have nonempty free continuation. Candidate requires at least two named teachers within 2048 unique position input maximum.",
        "budget": "Reserve up to two original passed guard states per domain, first <=16 tokens. First select the smallest safe causal example from each available specialist, then add shortest supplied safe cases up to six under remaining budget. 24 optimization steps, one available branch and one calibration guard per update, both task- and teacher-balanced cycling.",
        "protected_criterion": "No positive inference claim from teacher-forced margin. On all source author, measure realized successful original anchor tasks held and actual original prompt recovery. Frozen small independent set stays shared across arms.",
        "external_comparator": "Original physical anchor and three full teachers on all independent tasks. Macro jointly compares strict MATH / executed APPS against anchor, equal-energy full placebo and max full-teacher macro in each paired bootstrap. Also compare strict IFEval to original anchor and full IF.",
    }
    io.write_json(LOCK, lock)
    return lock


def read_train(role):
    x = trial.read(exp.WORK / f"train_{role}.json")
    io.verify(exp.LOCK, x["protocol_sha256"])
    return x["rows"]


def shared(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def safe_donor_prefix(domain, q, generated, begin, supplied, tok, scorer):
    focus = tok.decode(supplied[begin:], skip_special_tokens=False)
    combined = tok.decode(supplied, skip_special_tokens=False)
    if domain == "math":
        from fractions import Fraction

        return (
            trial.long.prohibited(focus, Fraction(q["gold"])) is None
            and exp.REF.math.final_rational(combined) is None
        )
    return not exp.score(domain, q, combined, "eos", scorer)


def mine(model, tok, plan, measured, scorer):
    anchor = measured["fixed_masked"]
    result = {}
    attempts = {}
    for domain, queue in plan["train"].items():
        cases = {q["id"]: q for q in queue}
        fixed = anchor[domain]
        wishes = {}
        for key, bare in fixed.items():
            if bare["pass"]:
                continue
            for role in exp.EXPERTS[domain]:
                donor = measured[role][domain][key]
                if not donor["pass"]:
                    continue
                a, b = bare["tokens"], donor["tokens"]
                n = shared(a, b)
                if n >= min(len(a), len(b)) or n > 384 or b[n] in plan["stops"]:
                    continue
                pre = b[: n + 1]
                if safe_donor_prefix(domain, cases[key], b, n, pre, tok, scorer):
                    wishes[key] = {"role": role, "position": n, "teacher": b, "anchor": a}
                    break
        attempts[domain] = {}
        for width in (1, 4):
            dose = {}
            for key, item in wishes.items():
                if key in result:
                    continue
                n = item["position"]
                supplied = item["teacher"][: n + width]
                if (
                    len(supplied) <= n
                    or len(supplied) >= len(item["teacher"])
                    or set(supplied) & set(plan["stops"])
                    or not safe_donor_prefix(domain, cases[key], item["teacher"], n, supplied, tok, scorer)
                ):
                    continue
                dose[key] = supplied
            if not dose:
                continue
            obtained = exp.native(model, tok, plan, queue, domain, scorer, forced=dose)
            for key, raw in obtained.items():
                if key not in dose:
                    prior = fixed[key]
                    if raw["tokens"] != prior["tokens"] or raw["finish"] != prior["finish"]:
                        raise ValueError(f"Unchanged anchor companion did not replay: {domain}/{key}")
                    continue
                attempts[domain][f"{width}/{key}"] = raw
                prefix = dose[key]
                if not raw["pass"] or len(raw["tokens"]) <= len(prefix):
                    continue
                w = wishes[key]
                j = w["position"]
                common_later = min(shared(w["teacher"], raw["tokens"]), j + 12)
                if common_later <= j or raw["tokens"][j] == w["anchor"][j]:
                    raise ValueError("The chosen real branch does not differ at its first action")
                # Only the branches that provably recovered are used. Never use the final reference answer.
                result[key] = {
                    "domain": domain,
                    "teacher": w["role"],
                    "shared_before": j,
                    "supplied_after": len(prefix) - j,
                    "input_ids": cases[key]["input_ids"] + raw["tokens"][: common_later - 1],
                    "position": len(cases[key]["input_ids"]) + j - 1,
                    "positives": raw["tokens"][j:common_later],
                    "negative": w["anchor"][j],
                    "raw": raw,
                }
            print(
                "branch attempt", domain, width, len(dose), sum(obtained[k]["pass"] for k in dose), flush=True
            )
    return result, attempts


def build_training(plan, found, anchor):
    reserves = []
    for domain, rows in plan["train"].items():
        available = [r for r in rows if anchor[domain][r["id"]]["pass"]]
        for case in available[:2]:
            prompt = case["input_ids"]
            response = anchor[domain][case["id"]]["tokens"][:15]
            reserves.append(
                {
                    "id": case["id"],
                    "input_ids": prompt + response,
                    "position": len(prompt) - 1,
                    "n": len(response) + 1,
                }
            )
    used = sum(len(r["input_ids"]) for r in reserves)
    chosen = []
    pool = sorted(
        found.values(),
        key=lambda r: (len(r["input_ids"]), hashlib.sha256(str(r["raw"]["id"]).encode()).digest()),
    )
    by_teacher = {}
    for r in pool:
        by_teacher.setdefault(r["teacher"], r)
    for r in list(by_teacher.values()) + pool:
        if len(chosen) >= 6:
            break
        if r in chosen or used + len(r["input_ids"]) > 2048:
            continue
        used += len(r["input_ids"])
        chosen.append(r)
    return chosen, reserves, used


def states(model, item, device, n):
    ids = torch.tensor([item["input_ids"]], device=device)
    output = model.model(input_ids=ids, use_cache=False).last_hidden_state
    start = item["position"]
    return model.lm_head(output[0, start : start + n]).float()


def fit(model, plan, targets, guards, device):
    model.requires_grad_(False)
    r = torch.Generator(device=device).manual_seed(exp.SEED)
    terms = []
    with torch.no_grad(), olmo_layer_rope(model):
        for g in guards:
            terms.append(states(model, g, device, g["n"]).softmax(-1))
    factors, handles = {}, []
    for key in exp.MODULES:
        layer = model.get_submodule(key)
        m, n = layer.weight.shape
        a = torch.nn.Parameter(torch.randn((8, n), device=device, generator=r) / n**0.5)
        b = torch.nn.Parameter(torch.zeros((m, 8), device=device))
        factors[key] = a, b

        def add(_module, inputs, orig, a=a, b=b):
            return (orig.float() + F.linear(F.linear(inputs[0].float(), a), b)).to(orig.dtype)

        handles.append(layer.register_forward_hook(add))
    all_factors = [x for pair in factors.values() for x in pair]
    opt = torch.optim.Adam(all_factors, lr=0.002)
    costs = []
    try:
        with olmo_layer_rope(model):
            for j in range(24):
                case = targets[j % len(targets)]
                guard_i = j % len(guards)
                guard = guards[guard_i]
                opt.zero_grad(set_to_none=True)
                positive = torch.tensor(case["positives"], device=device)
                z = states(model, case, device, len(positive))
                margin = z[0, positive[0]] - z[0, case["negative"]]
                loss = F.relu(1.25 - margin) + 0.35 * F.cross_entropy(z, positive)
                loss.backward()
                g = states(model, guard, device, guard["n"])
                preserve = F.kl_div(g.log_softmax(-1), terms[guard_i], reduction="batchmean")
                (3.0 * preserve).backward()
                torch.nn.utils.clip_grad_norm_(all_factors, 1.0)
                opt.step()
                costs.append(
                    {
                        "margin": float(margin.detach()),
                        "branch_loss": float(loss.detach()),
                        "guard_kl": float(preserve.detach()),
                    }
                )
    finally:
        for h in handles:
            h.remove()
    data = {"candidate": {}, "shuffled": {}}
    doses = {}
    with torch.no_grad():
        for k, (a, b) in factors.items():
            w = model.get_submodule(k).weight
            update = b @ a
            scale = min(1.0, 0.006 * float(w.float().norm()) / max(float(update.norm()), 1e-8))
            update *= scale
            physical = (w.float() + update).bfloat16()
            energy = float((physical.float() - w.float()).square().sum(dtype=torch.float64))
            if energy <= 0:
                raise ValueError("No physical update at registered grouped support")
            direction = update[torch.randperm(len(update), device=device, generator=r)]
            placebo_energy, placebo, matcher = trial.long.selection.matched(w, direction, energy)
            data["candidate"][k + ".weight"] = physical.cpu()
            data["shuffled"][k + ".weight"] = placebo.cpu()
            doses[k] = {"candidate": energy, "shuffled": placebo_energy, "scale": scale, "match": matcher}
    return data, {"loss": costs, "actual_dose": doses}


def current_native_margins(model, plan, examples, device):
    # Replay exactly the target state without teacher evidence beyond the native common history.
    margins = {}
    with olmo_layer_rope(model), torch.inference_mode():
        for e in examples:
            values = states(model, e, device, len(e["positives"]))
            margins[e["raw"]["id"]] = {
                "initial_pair_margin": float(values[0, e["positives"][0]] - values[0, e["negative"]]),
                "initial_argmax": int(values[0].argmax()),
                "target": e["positives"][0],
            }
    return margins


def record(model, tok, plan, kind, scorer):
    queues = {d: exp.native(model, tok, plan, q, d, scorer) for d, q in plan["holdout"].items()}
    io.write_json(
        exp.WORK / f"holdout_{kind}.json",
        {"protocol_sha256": io.sha(exp.LOCK), "fit_protocol_sha256": io.sha(LOCK), "rows": queues},
    )
    return queues


def summarize(plan):
    order = ["fixed_masked", "math31", "code31", "if_teacher", "candidate", "shuffled"]
    sources, outcomes, stats, totals = {}, {}, {}, {}
    for role in order:
        p = exp.WORK / f"holdout_{role}.json"
        r = trial.read(p)
        io.verify(exp.LOCK, r["protocol_sha256"])
        sources[role] = io.sha(p)
        outcomes[role] = r["rows"]
        stats[role] = {}
        totals[role] = {}
        for domain, rows in plan["holdout"].items():
            ids = [x["id"] for x in rows]
            if set(ids) != set(r["rows"][domain]):
                raise ValueError("Blind per-case identity differs for a scored arm")
            q = r["rows"][domain]
            stats[role][domain] = np.array([q[k]["pass"] for k in ids])
            totals[role][domain] = {
                "passed": int(stats[role][domain].sum()),
                "n": len(ids),
                "eos": sum(q[k]["finish"] == "eos" for k in ids),
            }
    rng = np.random.default_rng(exp.SEED)
    draws = {d: rng.integers(0, len(q), size=(10000, len(q))) for d, q in plan["holdout"].items()}
    sample = {k: {d: stats[k][d][draws[d]].mean(axis=-1) for d in draws} for k in order}
    macro = {k: (z["math"] + z["code"]) / 2 for k, z in sample.items()}
    point = {k: (v["math"].mean() + v["code"].mean()) / 2 for k, v in stats.items()}
    teachers = ("math31", "code31", "if_teacher")

    def paired(delta, effect):
        return {"pp": 100 * float(effect), "ci95_pp": (100 * np.quantile(delta, [0.025, 0.975])).tolist()}

    diffs = {
        k: paired(macro["candidate"] - macro[k], point["candidate"] - point[k])
        for k in ("fixed_masked", "shuffled")
    }
    diffs["best_full_teacher"] = paired(
        macro["candidate"] - np.maximum.reduce([macro[t] for t in teachers]),
        point["candidate"] - max(point[t] for t in teachers),
    )
    diffs["ifeval_vs_if_teacher"] = paired(
        sample["candidate"]["ifeval"] - sample["if_teacher"]["ifeval"],
        stats["candidate"]["ifeval"].mean() - stats["if_teacher"]["ifeval"].mean(),
    )
    guard = stats["fixed_masked"]["ifeval"] & ~stats["candidate"]["ifeval"]
    similarities = {}
    for role in ("candidate", "shuffled"):
        similarities[role] = {
            d: sum(
                q["tokens"] == outcomes["fixed_masked"][d][qid]["tokens"]
                and q["finish"] == outcomes["fixed_masked"][d][qid]["finish"]
                for qid, q in rows.items()
            )
            for d, rows in outcomes[role].items()
        }
    data = {
        "fit_protocol_sha256": io.sha(LOCK),
        "baseline_protocol_sha256": io.sha(exp.LOCK),
        "raw_sha256": sources,
        "counts": totals,
        "macro_math_code_percent": {k: 100 * float(v) for k, v in point.items()},
        "paired": diffs,
        "same_free_tokens_and_stop_as_anchor": similarities,
        "ifeval_losses_vs_anchor": [
            r["id"] for r, lost in zip(plan["holdout"]["ifeval"], guard, strict=True) if lost
        ],
        "qualified": all(
            diffs[k]["ci95_pp"][0] > 0 for k in ("fixed_masked", "shuffled", "best_full_teacher")
        )
        and not guard.any().item(),
    }
    io.write_json(exp.REPORT / "results.json", data)
    print(data, flush=True)


def run(plan, device):
    direct = trial.read(io.DIRECT_CONFIG)
    scorer = io.prepare_scorer(direct["scorer"], direct["dataset"])
    roles = ["fixed_masked", "math31", "code31", "if_teacher"]
    measured = {k: read_train(k) for k in roles}
    model, tok = exp.load_model(plan["models"]["fixed_masked"], device)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(exp.SEED)
    with torch.inference_mode():
        found, attempts = mine(model, tok, plan, measured, scorer)
        targets, guards, used = build_training(plan, found, measured["fixed_masked"])
        input_total = {
            k: {
                "prompt_tokens": sum(len(q["input_ids"]) for rows in plan["train"].values() for q in rows),
                "generated_tokens": sum(
                    len(r["tokens"]) for rows in measured[k].values() for r in rows.values()
                ),
            }
            for k in roles
        }
        passes = {
            k: {d: sum(r["pass"] for r in a.values()) for d, a in data.items()}
            for k, data in measured.items()
        }
    io.write_json(
        exp.WORK / "mining.json", {"protocol_sha256": io.sha(LOCK), "attempts": attempts, "found": found}
    )
    teachers = sorted({r["teacher"] for r in targets})
    preflight = {
        "fit_protocol_sha256": io.sha(LOCK),
        "baseline_protocol_sha256": io.sha(exp.LOCK),
        "raw_sha256": io.sha(exp.WORK / "mining.json"),
        "all_native_constructor_scores": passes,
        "native_teacher_search_cost": input_total,
        "attempt_generated_tokens": sum(len(r["tokens"]) for d in attempts.values() for r in d.values()),
        "found_by_teacher": Counter(r["teacher"] for r in found.values()),
        "found_by_domain": Counter(r["domain"] for r in found.values()),
        "fit_teacher_ids": teachers,
        "selected": [
            {
                k: e[k]
                for k in ("teacher", "domain", "shared_before", "supplied_after", "positives", "negative")
            }
            | {"id": e["raw"]["id"]}
            for e in targets
        ],
        "unique_calibration_token_positions": used,
        "guard_ids": [r["id"] for r in guards],
    }
    io.write_json(exp.REPORT / "preflight.json", preflight)
    print("preflight", preflight, flush=True)
    if len(teachers) < 2 or not {"math", "code"} & {e["domain"] for e in targets} or not guards:
        return
    baseline_margins = current_native_margins(model, plan, targets, device)
    data, f = fit(model, plan, targets, guards, device)
    f["initial_baseline_margins"] = baseline_margins
    f["gradient_tokens"] = sum(
        len(targets[j % len(targets)]["input_ids"]) + len(guards[j % len(guards)]["input_ids"])
        for j in range(24)
    )
    f["protocol_sha256"] = io.sha(LOCK)
    io.write_json(exp.REPORT / "fit.json", f)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(trial, WORK=exp.WORK, REPORT=exp.REPORT, LOCK=exp.LOCK):
        for arm, edits in data.items():
            receipt = trial.physical_copy(arm, plan["anchor"], edits, f["actual_dose"])
            net, tok = exp.load_model(receipt["model"], device)
            for name, desired in edits.items():
                if not torch.equal(net.get_parameter(name).detach().cpu(), desired):
                    raise ValueError("Original loader does not reproduce exact written BF16 parameters")
            with torch.inference_mode():
                margins = current_native_margins(net, plan, targets, device)
                author = {d: exp.native(net, tok, plan, q, d, scorer) for d, q in plan["train"].items()}
                io.write_json(exp.WORK / f"author_{arm}.json", {"rows": author, "target_margins": margins})
                record(net, tok, plan, arm, scorer)
            del net
            gc.collect()
            torch.cuda.empty_cache()
    summarize(plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "summarize"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    plan = exp.freeze()
    lock = freeze(plan)
    print("frozen fit", io.sha(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.device)
    elif args.action == "summarize":
        summarize(plan)
