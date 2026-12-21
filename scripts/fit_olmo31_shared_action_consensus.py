"""Fit a fixed BF16 consensus for identical successful actions on distinct real histories."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import fit_olmo31_phase_guarded_transfer as phase
from scripts import olmo31_shared_action_consensus as exp

trial, io = exp.trial, exp.io
LOCK = exp.REPORT / "fit_protocol.json"
LIM = 0.004


def freeze():
    if LOCK.exists():
        d = trial.read(LOCK)
        io.verify(exp.LOCK, d["protocol_sha256"])
        io.verify(Path(__file__), d["script_sha256"])
        return d
    z = {
        "protocol_sha256": io.sha(exp.LOCK),
        "script_sha256": io.sha(Path(__file__)),
        "teacher_causal_actions": "Two isolated math contexts sharing the exact successful Math token 779 and two isolated programs sharing exact token 471 supplied by Math and IF independently; established verified full anchor continuations after release. Original candidate certified failed, and actual selected chosen token was not its top token.",
        "target": "Per group fix positive margin lift at maximum original deficit to .35. Set identical linear derivative at both distinct histories and all 30 proven author early/interior/EOS margin derivatives to zero. Solve minimum Euclidean norm subject to these linear targets. If necessary use the single matrix global norm cap .004 times original tensor norm.",
        "fixed_comparator": "Same four full matrices and same four verified shared teacher actions; independent per-context deficits and no original phase protection. Match each matrix actual BF16 squared displacement at .5%. No validation or blind scores guide dose or select alternative support.",
        "actual_gate": "≥3/4 common target advances from wrong to physical native top1, both groups represented. Always share pinned author's unmodified natural templates. All ten author's anchor success traces preserved naturally and 30 monitored action scores remain no more than .0625 below top1. At least a new genuine complete math and executed program among the four construction authors.",
    }
    io.write_json(LOCK, z)
    return z


@torch.inference_mode()
def native_target(model, plan):
    items = list(plan["group_targets"].values())
    with decoder_layer_rope():
        dec = Decoder(model, batch=len(items), context=1024, graph=False)
        scores = dec.prefill([r["shared_context"] for r in items], list(range(len(items)))).float()
    record = {}
    for r, logits in zip(items, scores, strict=True):
        target = r["target"]
        other = logits.clone()
        val = float(other[target])
        other[target] = -torch.inf
        record[r["id"]] = {
            "target": target,
            "actual_top1": int(logits.argmax()),
            "strongest_other": int(other.argmax()),
            "margin": val - float(other.max()),
        }
    return record


def guard_records(plan):
    meta = trial.read(Path(plan["guard_source"]["preflight"]))
    replay = trial.read(Path(plan["guard_source"]["capture"]))["rows"]
    map_rows = {(d, r["id"]): r for d, group in plan["guard_source"]["items"].items() for r in group}
    out = []
    for k in meta["records"]:
        d, name = k["domain"], k["id"]
        prompt = map_rows[d, name]["input_ids"]
        raw = replay[d][name]
        if not raw["pass"] or raw["terminal"] not in plan["stops"]:
            raise ValueError(f"Certified protected native stop unavailable at {name}")
        out.append({"id": name, "domain": d, "seq": prompt + raw["tokens"], "positions": k["positions"]})
    if len(out) != 10 or sum(len(k["positions"]) for k in out) != 30:
        raise ValueError("Historical natural guards differ from registered protective scope")
    return out


def full_pullbacks(model, events, device):
    model.requires_grad_(False)
    snapshots, ins = {}, {}
    hooks = []
    for k in exp.prior.EDIT:

        def watch(_m, x, y, k=k):
            if not y.requires_grad:
                y = y.requires_grad_(True)
            snapshots[k] = y
            ins[k] = x[0].detach()
            return y

        hooks.append(model.get_submodule(k).register_forward_hook(watch))
    result = {k: [] for k in exp.prior.EDIT}
    try:
        with olmo_layer_rope(model):
            for row in events:
                snapshots.clear()
                ins.clear()
                ids = torch.tensor([row["seq"]], device=device)
                h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
                scores = model.lm_head(h[[p["position"] for p in row["positions"]]]).float()
                for j, pos in enumerate(row["positions"]):
                    response = scores[j, pos["chosen"]] - scores[j, pos["competitor"]]
                    grads = torch.autograd.grad(
                        response,
                        [snapshots[k] for k in exp.prior.EDIT],
                        retain_graph=j + 1 < len(row["positions"]),
                    )
                    for k, g in zip(exp.prior.EDIT, grads, strict=True):
                        x = ins[k].reshape(-1, ins[k].shape[-1]).float()
                        dy = g.reshape(-1, g.shape[-1]).float()
                        result[k].append((dy.T @ x).flatten())
    finally:
        for h in hooks:
            h.remove()
    return result


def solve_coefficients(gram, rhs):
    s = gram.diag().clamp_min(1e-20).rsqrt()
    standardized = s[:, None] * gram * s[None, :]
    eig, axes = torch.linalg.eigh(standardized)
    live = eig > eig[-1] * 2e-7
    basis = axes[:, live]
    result = s * (basis @ ((basis.T @ (s * rhs)) / eig[live]))
    difference = gram @ result - rhs
    return result, {
        "rank": int(live.sum()),
        "per_constraint_continuous_residual": difference.tolist(),
        "expected_energy": float(result @ gram @ result),
        "max_abs_residual": float(difference.abs().max()),
    }


@torch.no_grad()
def combine(model, plan, orig, grad, count, device):
    size = len(next(iter(grad.values())))
    gram = torch.zeros((size, size), device=device, dtype=torch.float64)
    for key, items in grad.items():
        g = torch.stack(items)
        gram += (g @ g.T).double()
        del g
    deficits = {k: max(0.0, exp.MARGIN - v["margin"]) for k, v in orig.items()}
    # The desired average action lift is set by the most demanding actual context in the same exact-token family.
    levels = {d: max(deficits[q] for q in keys) for d, keys in exp.GROUPS.items()}
    y = torch.tensor(
        [levels[r["group"]] for r in plan["group_targets"].values()] + [0.0] * (size - count),
        device=device,
        dtype=torch.float64,
    )
    control_y = torch.tensor([deficits[q] for q in plan["group_targets"]], device=device, dtype=torch.float64)
    c, cert = solve_coefficients(gram, y)
    sham_c, sham_cert = solve_coefficients(gram[:count, :count], control_y)
    # Do not silently fall back to unprotected, independently optimized rows if the shared constraints lack a solution.
    if cert["max_abs_residual"] > 0.01 or sham_cert["max_abs_residual"] > 0.01:
        return None, {
            "protected": cert,
            "control": sham_cert,
            "failure": "linear target is not jointly feasible",
        }
    head = {}
    placebo = {}
    for k, g in grad.items():
        x = torch.stack(g)
        base = model.get_parameter(k + ".weight")
        head[k] = (c.float() @ x).view_as(base)
        placebo[k] = (sham_c.float() @ x[:count]).view_as(base)
    scale = min(
        1.0,
        *(
            LIM * float(model.get_parameter(k + ".weight").float().norm()) / max(float(v.norm()), 1e-15)
            for k, v in head.items()
        ),
    )
    edited = {"consensus": {}, "individual": {}}
    energy = {}
    for k, vector in head.items():
        name = k + ".weight"
        w = model.get_parameter(name)
        protected = (w.float() + scale * vector).bfloat16()
        target = float((protected.float() - w.float()).square().sum(dtype=torch.float64))
        p = placebo[k]
        if target <= 0 or float(p.norm()) <= 0:
            return None, {
                "protected": cert,
                "control": sham_cert,
                "failure": "one matched physical tensor has no motion",
            }
        normalized = p * (target**0.5 / float(p.norm()))
        matched, unprotected, receipt = trial.long.selection.matched(w, normalized, target)
        edited["consensus"][name] = protected.cpu()
        edited["individual"][name] = unprotected.cpu()
        energy[k] = {
            "consensus": target,
            "individual": matched,
            "control_match": receipt,
            "relative_consensus_rms": float((protected.float() - w.float()).norm() / w.float().norm()),
        }
    return edited, {
        "matrix_energy": energy,
        "protected": cert,
        "control": sham_cert,
        "required_common_lift": levels,
        "relative_cap_scale": scale,
        "constraint_count": size,
        "gradient_dimensional_rank": cert["rank"],
    }


@torch.inference_mode()
def author(model, tok, plan, guards, device):
    actions = native_target(model, plan)
    phase_result = phase.actual_phase(model, guards, device)
    smallest = min(v["actual_margin"] for rows in phase_result.values() for v in rows)
    true_guard = {}
    for domain, queue in plan["guard_source"]["items"].items():
        true_guard[domain] = exp.prior.old.native(model, tok, plan, queue, domain, None)
    authors = {}
    for domain, keys in exp.GROUPS.items():
        queue = [plan["group_targets"][k]["source_case"] for k in keys]
        authors[domain] = exp.prior.old.native(model, tok, plan, queue, domain, None)
    gates = {d: sum(x["pass"] for x in r.values()) for d, r in authors.items()}
    old_guards = {d: sum(x["pass"] for x in r.values()) for d, r in true_guard.items()}
    winners = {
        d: [q for q in g if actions[q]["target"] == actions[q]["actual_top1"]] for d, g in exp.GROUPS.items()
    }
    good = sum(len(x) for x in winners.values())
    admissible = (
        good >= 3
        and all(winners.values())
        and smallest >= -phase.TIE
        and old_guards == {"math": 6, "code": 4}
        and all(v >= 1 for v in gates.values())
    )
    return {
        "qualified": admissible,
        "author": gates,
        "guard": old_guards,
        "target_success": winners,
        "lowest_guard_phase_margin": smallest,
        "actual_first_fork": actions,
        "guard_phases": phase_result,
    }, {"author": authors, "guard": true_guard}


def summarize(plan):
    roles = ("fixed_masked", "code31", "math31", "if_teacher", "consensus", "individual")
    raw = {}
    scores = {}
    measures = {}
    shas = {}
    for role in roles:
        file = exp.WORK / f"holdout_{role}.json"
        doc = trial.read(file)
        io.verify(exp.LOCK, doc["protocol_sha256"])
        shas[role] = io.sha(file)
        raw[role] = doc["rows"]
        scores[role] = {}
        measures[role] = {}
        for d, cases in plan["holdout"].items():
            by_id = doc["rows"][d]
            ids = [q["id"] for q in cases]
            if set(ids) != set(by_id):
                raise ValueError("New blind IDs differ across physical model roles")
            ordered = [by_id[k] for k in ids]
            scores[role][d] = np.array([x["pass"] for x in ordered])
            measures[role][d] = {
                "pass": int(scores[role][d].sum()),
                "n": len(ids),
                "eos": sum(x["finish"] == "eos" for x in ordered),
            }
    rng = np.random.default_rng(exp.SEED)
    draws = {d: rng.integers(0, len(v), size=(10000, len(v))) for d, v in plan["holdout"].items()}
    b = {r: {d: scores[r][d][i].mean(-1) for d, i in draws.items()} for r in roles}
    macro = {k: (v["code"] + v["math"]) * 0.5 for k, v in b.items()}
    points = {k: float((x["math"].mean() + x["code"].mean()) / 2) for k, x in scores.items()}
    teachers = ("code31", "math31", "if_teacher")
    best = np.maximum.reduce([macro[r] for r in teachers])

    def compare(v, e):
        return {"point_pp": 100 * float(e), "paired95_pp": (100 * np.quantile(v, [0.025, 0.975])).tolist()}

    paired = {
        k: compare(macro["consensus"] - macro[k], points["consensus"] - points[k])
        for k in ("fixed_masked", "individual")
    }
    paired["max_full_teacher"] = compare(
        macro["consensus"] - best, points["consensus"] - max(points[t] for t in teachers)
    )
    paired["IFEval_vs_IF"] = compare(
        b["consensus"]["ifeval"] - b["if_teacher"]["ifeval"],
        scores["consensus"]["ifeval"].mean() - scores["if_teacher"]["ifeval"].mean(),
    )
    paired_ids = {}
    for role in ("consensus", "individual"):
        paired_ids[role] = {}
        for d, rows in raw[role].items():
            anchor = raw["fixed_masked"][d]
            paired_ids[role][d] = {
                "gains": [i for i, x in rows.items() if x["pass"] and not anchor[i]["pass"]],
                "losses": [i for i, x in rows.items() if anchor[i]["pass"] and not x["pass"]],
                "same_ids_and_stop": sum(
                    x["tokens"] == anchor[i]["tokens"] and x["finish"] == anchor[i]["finish"]
                    for i, x in rows.items()
                ),
            }
    qualified = (
        all(paired[k]["paired95_pp"][0] > 0 for k in ("fixed_masked", "individual", "max_full_teacher"))
        and not paired_ids["consensus"]["ifeval"]["losses"]
    )
    out = {
        "protocol_sha256": io.sha(exp.LOCK),
        "fit_protocol_sha256": io.sha(LOCK),
        "raw_sha256": shas,
        "scores": measures,
        "macro_pp": {a: 100 * x for a, x in points.items()},
        "paired": paired,
        "paired_ids": paired_ids,
        "qualified": qualified,
    }
    io.write_json(exp.REPORT / "results.json", out)
    print("final paired outcomes", out, flush=True)


def run(plan, device):
    torch.manual_seed(exp.SEED)
    torch.set_float32_matmul_precision("highest")
    model, tok = exp.prior.old.load_model(plan["anchor"], device)
    guards = guard_records(plan)
    orig = native_target(model, plan)
    if any(r["actual_top1"] == r["target"] for r in orig.values()):
        raise ValueError("Current original target-selection differs from frozen causal source")
    events = []
    for key, row in plan["group_targets"].items():
        origin = orig[key]
        events.append(
            {
                "id": key,
                "seq": row["shared_context"],
                "positions": [
                    {
                        "position": len(row["shared_context"]) - 1,
                        "chosen": origin["target"],
                        "competitor": origin["strongest_other"],
                    }
                ],
            }
        )
    preflight = {
        "protocol_sha256": io.sha(LOCK),
        "target_states": orig,
        "protected_constraints": sum(len(x["positions"]) for x in guards),
        "input_positions": sum(len(x["seq"]) for x in [*events, *guards]),
    }
    io.write_json(exp.REPORT / "preflight.json", preflight)
    print("source phase and action capture", preflight, flush=True)
    grad = full_pullbacks(model, [*events, *guards], device)
    weights, fit = combine(model, plan, orig, grad, len(events), device)
    io.write_json(exp.REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **fit})
    print("paired minimum-motion solve", fit, flush=True)
    del grad
    gc.collect()
    torch.cuda.empty_cache()
    if weights is None:
        return
    with torch.inference_mode():
        for name, w in weights["consensus"].items():
            model.get_parameter(name).copy_(w.to(device))
        admission, raw = author(model, tok, plan, guards, device)
    io.write_json(exp.WORK / "author_consensus_raw.json", {"protocol_sha256": io.sha(LOCK), "rows": raw})
    io.write_json(exp.REPORT / "admission.json", {"protocol_sha256": io.sha(LOCK), **admission})
    print(
        "physical author qualification",
        {k: v for k, v in admission.items() if k not in ("guard_phases", "actual_first_fork")},
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if not admission["qualified"]:
        return
    with patch.multiple(trial, WORK=exp.WORK, REPORT=exp.REPORT, LOCK=exp.LOCK):
        for label, tensors in weights.items():
            receipt = trial.physical_copy(label, plan["anchor"], tensors, fit["matrix_energy"])
            net, tok = exp.prior.old.load_model(receipt["model"], device)
            for key, v in tensors.items():
                if not torch.equal(net.get_parameter(key).detach().cpu(), v):
                    raise ValueError("The original loader changed the BF16 writeback")
            if label == "consensus":
                m = native_target(net, plan)
                g = phase.actual_phase(net, guards, device)
                if m != admission["actual_first_fork"] or g != admission["guard_phases"]:
                    raise ValueError("Reloaded physical gate does not match admitted BF16 model")
                io.write_json(
                    exp.REPORT / "reloaded_gate.json",
                    {
                        "protocol_sha256": io.sha(LOCK),
                        "same_phases": True,
                        "same_actions": True,
                        "receipt": io.sha(exp.REPORT / "consensus.json"),
                    },
                )
            else:
                stats, raw_control = author(net, tok, plan, guards, device)
                io.write_json(
                    exp.WORK / "author_individual_raw.json",
                    {"protocol_sha256": io.sha(LOCK), "rows": raw_control},
                )
                io.write_json(
                    exp.REPORT / "individual_author.json", {"protocol_sha256": io.sha(LOCK), **stats}
                )
                print(
                    "matched individual author",
                    {k: v for k, v in stats.items() if k not in ("guard_phases", "actual_first_fork")},
                    flush=True,
                )
            rows = exp.score(net, tok, plan, device, label)
            io.write_json(
                exp.WORK / f"holdout_{label}.json",
                {"protocol_sha256": io.sha(exp.LOCK), "model": receipt["model"], "rows": rows},
            )
            del net
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run", "report"))
    p.add_argument("--device", default="cuda:4")
    args = p.parse_args()
    plan = exp.freeze()
    freeze()
    print("fit frozen", io.sha(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.device)
    elif args.action == "report":
        summarize(plan)
