"""Write fixed BF16 weights only from two-depth outcome-stable expert windows."""

import argparse
import gc
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import fit_olmo31_expert_branch_writeback as old_fit
from scripts import olmo31_outcome_window_writeback as exp

io, trial = exp.io, exp.trial
LOCK = exp.REPORT / "fit_protocol.json"
TARGET, LIMIT = 0.15, 0.004


def freeze():
    if LOCK.exists():
        z = trial.read(LOCK)
        io.verify(exp.LOCK, z["input_protocol_sha256"])
        io.verify(Path(__file__), z["fit_source_sha256"])
        return z
    z = {
        "input_protocol_sha256": io.sha(exp.LOCK),
        "fit_source_sha256": io.sha(Path(__file__)),
        "anchor": "Same actual fixed 0.75 full model; both full teachers generated from the same original token histories.",
        "selection": "All candidate teacher trajectories must naturally pass; anchor fails originally; two exact live-cache rollouts under 4 and 12 non-terminal source actions must both eventually pass when freed. Use at most three shortest native shared histories per teacher, holding other eligible successful examples outside optimization.",
        "objective": "For each of the four teacher×depth groups, sum exact tape mean log-prob gradients over the first at most sixteen actions from the genuinely completed short-window continuation from that divergence. Equal arithmetic sum of group unit directions. Protect a pooled original positive anchor gradient by projecting its first-order interference away.",
        "dose": "One nonnegative scalar from predicted +0.15 nats/action in worst teacher/depth group, clipped to 0.4% per physical weight tensor Frobenius. BF16 physical permutation per matrix matches observed squared motion to 0.5%.",
        "evaluation": "No blind samples or reported scores are used to select weights. Compare all physical models on frozen new public math and new program assertions; paired bootstrap over prompts with the strongest full teacher selected anew inside each resample.",
    }
    io.write_json(LOCK, z)
    return z


def baseline(k):
    file = exp.WORK / f"train_{k}.json"
    d = trial.read(file)
    io.verify(exp.LOCK, d["protocol_sha256"])
    return d["rows"]


def mine(m, tok, plan, raw):
    source = raw["fixed_masked"]
    valid = []
    all_attempts = {}
    for domain, queue in plan["train"].items():
        items = {q["id"]: q for q in queue}
        pairs = {}
        for k, origin in source[domain].items():
            if origin["pass"]:
                continue
            for role in plan["source_order"][domain]:
                donor = raw[role][domain][k]
                if not donor["pass"]:
                    continue
                before = old_fit.shared(origin["tokens"], donor["tokens"])
                if before > 384 or before + 12 >= len(donor["tokens"]) or before >= len(origin["tokens"]):
                    continue
                supplied = donor["tokens"][: before + 12]
                if not old_fit.safe_donor_prefix(
                    domain, items[k], donor["tokens"], before, supplied, tok, None
                ):
                    continue
                pairs[k] = {"teacher": role, "shared": before, "donor": donor["tokens"]}
                break
        attempts = {}
        for d in (4, 12):
            forced = {k: r["donor"][: r["shared"] + d] for k, r in pairs.items()}
            if not forced:
                attempts[d] = {}
                continue
            ran = exp.old.native(m, tok, plan, queue, domain, None, forced=forced)
            o = {}
            for k, r in ran.items():
                origin = source[domain][k]
                if k not in forced:
                    if (r["tokens"], r["finish"], r["pass"]) != (
                        origin["tokens"],
                        origin["finish"],
                        origin["pass"],
                    ):
                        raise ValueError(f"Nonintervened natural replay differs at {k}")
                    continue
                q = items[k]
                p = pairs[k]
                safe = old_fit.safe_donor_prefix(domain, q, p["donor"], p["shared"], forced[k], tok, None)
                o[k] = r | {
                    "safe": safe,
                    "fully_released_pass": r["pass"] and len(r["tokens"]) > len(forced[k]) and safe,
                }
            print(
                "two-depth probe",
                domain,
                d,
                sum(r["fully_released_pass"] for r in o.values()),
                "/",
                len(o),
                flush=True,
            )
            attempts[d] = o
        all_attempts[domain] = attempts
        for k, p in pairs.items():
            if not all(attempts[d][k]["fully_released_pass"] for d in (4, 12)):
                continue
            before = p["shared"]
            prompt = items[k]["input_ids"]
            windows = {}
            for d in (4, 12):
                ids = attempts[d][k]["tokens"]
                end = min(before + 16, len(ids))
                windows[str(d)] = {
                    "input_ids": prompt + ids[: end - 1],
                    "offset": len(prompt) + before - 1,
                    "actions": ids[before:end],
                    "full_output_tokens": len(ids),
                }
            valid.append(
                {
                    "id": k,
                    "domain": domain,
                    "teacher": p["teacher"],
                    "shared_before": before,
                    "windows": windows,
                }
            )
    return valid, all_attempts


def guards(plan, original):
    protected = []
    for d, rows in plan["train"].items():
        success = [r for r in rows if original[d][r["id"]]["pass"]][:2]
        for r in success:
            ids = original[d][r["id"]]["tokens"][:16]
            if ids:
                protected.append(
                    {
                        "id": r["id"],
                        "domain": d,
                        "input_ids": r["input_ids"] + ids[:-1],
                        "offset": len(r["input_ids"]) - 1,
                        "actions": ids,
                    }
                )
    return protected


def curve(model, item, device):
    ids = torch.tensor([item["input_ids"]], device=device)
    actions = torch.tensor(item["actions"], device=device)
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    n = item["offset"]
    z = model.lm_head(h[0, n : n + len(actions)]).float()
    return -F.cross_entropy(z, actions)


def dot(a, b):
    return sum(float((x * y).sum(dtype=torch.float64)) for x, y in zip(a, b, strict=True))


def one_direction(model, chosen, protection, device):
    model.requires_grad_(False)
    matrix = [model.get_submodule(key).weight for key in exp.EDIT]
    probes = [torch.zeros_like(w, dtype=torch.float32, requires_grad=True) for w in matrix]
    handles = []
    for key, d in zip(exp.EDIT, probes, strict=True):

        def intervene(_m, args, orig, d=d):
            return (orig.float() + F.linear(args[0].float(), d)).to(orig.dtype)

        handles.append(model.get_submodule(key).register_forward_hook(intervene))
    grouped = {}
    before = {}
    cost = 0

    def group(items):
        g = [torch.zeros_like(p) for p in probes]
        for row in items:
            value = curve(model, row, device)
            gradients = torch.autograd.grad(value, probes)
            for o, v in zip(g, gradients, strict=True):
                o.add_(v.detach(), alpha=1 / len(items))
            before[row["label"]] = float(value.detach())
        return g

    try:
        with olmo_layer_rope(model):
            for family in ("math31", "code31"):
                for depth in (4, 12):
                    items = [
                        s["windows"][str(depth)] | {"label": f"{s['id']}/{depth}"}
                        for s in chosen
                        if s["teacher"] == family
                    ]
                    cost += sum(len(x["input_ids"]) for x in items)
                    grouped[f"{family}/{depth}"] = group(items)
            protect = group([q | {"label": f"guard/{q['id']}"} for q in protection]) if protection else None
            cost += sum(len(q["input_ids"]) for q in protection)
    finally:
        for handle in handles:
            handle.remove()
    direction = [torch.zeros_like(z) for z in probes]
    for vec in grouped.values():
        n = max(dot(vec, vec), 1e-20) ** 0.5
        for x, d in zip(direction, vec, strict=True):
            x.add_(d, alpha=1 / n)
    alignment = {}
    if protect:
        gain = dot(direction, protect)
        if gain < 0:
            for d, g in zip(direction, protect, strict=True):
                d.add_(g, alpha=-gain / max(dot(protect, protect), 1e-20))
        alignment = {"guard_before_linear": gain, "guard_after_linear": dot(direction, protect)}
    slopes = {name: dot(direction, grad) for name, grad in grouped.items()}
    if min(slopes.values()) <= 0:
        return None, {
            "directional_slopes": slopes,
            "guard": alignment,
            "before": before,
            "gradient_input_tokens": cost,
        }
    scalar = min(
        TARGET / min(slopes.values()),
        *(
            LIMIT * float(w.float().norm()) / max(float(d.norm()), 1e-12)
            for w, d in zip(matrix, direction, strict=True)
        ),
    )
    gen = torch.Generator(device=device).manual_seed(exp.SEED)
    artifacts = {"candidate": {}, "shuffled": {}}
    energies = {}
    with torch.no_grad():
        for name, w, d in zip(exp.EDIT, matrix, direction, strict=True):
            d.mul_(scalar)
            new = (w.float() + d).bfloat16()
            e = float((new.float() - w.float()).square().sum(dtype=torch.float64))
            if e <= 0:
                raise ValueError(f"No actual BF16 matrix displacement: {name}")
            random_rows = torch.randperm(len(d), device=device, generator=gen)
            c, shuffled, info = trial.long.selection.matched(w, d[random_rows], e)
            for label, value in (("candidate", new), ("shuffled", shuffled)):
                artifacts[label][name + ".weight"] = value.cpu()
            energies[name] = {"candidate": e, "shuffled": c, "match": info}
    return artifacts, {
        "directional_slopes": slopes,
        "lambda": scalar,
        "predicted_step_nats": {k: v * scalar for k, v in slopes.items()},
        "guard": alignment,
        "before": before,
        "gradient_input_tokens": cost,
        "actual_energy": energies,
    }


@torch.inference_mode()
def measure(net, tok, plan, cohort, device, chosen, protected):
    with olmo_layer_rope(net):
        scores = {
            f"{r['id']}/{depth}": float(curve(net, w, device))
            for r in chosen
            for depth, w in r["windows"].items()
        }
        scores.update({f"guard/{r['id']}": float(curve(net, r, device)) for r in protected})
    rows = {d: exp.old.native(net, tok, plan, q, d, None) for d, q in plan[cohort].items()}
    return rows, scores


def publish_report(plan):
    roles = ("fixed_masked", "math31", "code31", "candidate", "shuffled")
    material = {}
    slices = {}
    summaries = {}
    digests = {}
    for name in roles:
        file = exp.WORK / f"holdout_{name}.json"
        evidence = trial.read(file)
        io.verify(exp.LOCK, evidence["protocol_sha256"])
        digests[name] = io.sha(file)
        material[name] = evidence["rows"]
        slices[name] = {}
        summaries[name] = {}
        for d, rows in plan["holdout"].items():
            outputs = evidence["rows"][d]
            keys = [r["id"] for r in rows]
            if set(keys) != set(outputs):
                raise ValueError("Independent task identities differ")
            slices[name][d] = np.array([outputs[k]["pass"] for k in keys])
            summaries[name][d] = {
                "passes": int(slices[name][d].sum()),
                "n": len(keys),
                "real_eos": sum(r["finish"] == "eos" for r in outputs.values()),
            }
    rng = np.random.default_rng(exp.SEED)
    ind = {d: rng.integers(len(q), size=(10000, len(q))) for d, q in plan["holdout"].items()}
    active = {
        a: (v["math"][ind["math"]].mean(-1) + v["code"][ind["code"]].mean(-1)) / 2 for a, v in slices.items()
    }
    mean = {a: float((v["math"].mean() + v["code"].mean()) / 2) for a, v in slices.items()}
    full_best = np.maximum(active["math31"], active["code31"])

    def contrast(delta, point):
        return {"point_pp": 100 * point, "ci95_pp": (np.quantile(delta, [0.025, 0.975]) * 100).tolist()}

    differences = {
        a: contrast(active["candidate"] - active[a], mean["candidate"] - mean[a])
        for a in ("fixed_masked", "shuffled")
    }
    differences["strongest_full_teacher"] = contrast(
        active["candidate"] - full_best, mean["candidate"] - max(mean["math31"], mean["code31"])
    )
    output = {
        "protocol_sha256": io.sha(exp.LOCK),
        "fit_protocol_sha256": io.sha(LOCK),
        "raw_sha256": digests,
        "counts": summaries,
        "macro_pp": {k: 100 * x for k, x in mean.items()},
        "paired": differences,
        "paired_ids": {
            a: {
                d: {
                    "gain": [
                        i for i, v in rows.items() if v["pass"] and not material["fixed_masked"][d][i]["pass"]
                    ],
                    "loss": [
                        i for i, v in rows.items() if not v["pass"] and material["fixed_masked"][d][i]["pass"]
                    ],
                    "same_free_ids": sum(
                        v["tokens"] == material["fixed_masked"][d][i]["tokens"]
                        and v["finish"] == material["fixed_masked"][d][i]["finish"]
                        for i, v in rows.items()
                    ),
                }
                for d, rows in material[a].items()
            }
            for a in ("candidate", "shuffled")
        },
        "qualified": all(q["ci95_pp"][0] > 0 for q in differences.values()),
    }
    io.write_json(exp.REPORT / "results.json", output)
    print("final independent", output, flush=True)


def run(plan, device):
    torch.set_float32_matmul_precision("highest")
    raw = {k: baseline(k) for k in plan["models"]}
    model, tok = exp.old.load_model(plan["anchor"], device)
    with torch.inference_mode():
        options, attempts = mine(model, tok, plan, raw)
    support = []
    for t in ("math31", "code31"):
        support.extend(
            sorted([q for q in options if q["teacher"] == t], key=lambda x: (x["shared_before"], x["id"]))[:3]
        )
    protection = guards(plan, raw["fixed_masked"])
    scope = {k: {d: sum(x["pass"] for x in v.values()) for d, v in r.items()} for k, r in raw.items()}
    receipt = {
        "protocol_sha256": io.sha(exp.LOCK),
        "fit_protocol_sha256": io.sha(LOCK),
        "stable_all": options,
        "chosen": [{"id": q["id"], "teacher": q["teacher"], "domain": q["domain"]} for q in support],
        "guard": [{"id": q["id"], "domain": q["domain"]} for q in protection],
        "baseline_author": scope,
        "bi_depth_counts": Counter(q["teacher"] for q in options),
        "probe_output_tokens": sum(
            len(x["tokens"]) for branch in attempts.values() for d in branch.values() for x in d.values()
        ),
        "baseline_source_tokens": {
            k: sum(len(x["tokens"]) for d in r.values() for x in d.values()) for k, r in raw.items()
        },
    }
    io.write_json(
        exp.WORK / "native_replay.json", {"protocol_sha256": io.sha(exp.LOCK), "attempts": attempts}
    )
    receipt["native_replay_sha256"] = io.sha(exp.WORK / "native_replay.json")
    io.write_json(exp.REPORT / "preflight.json", receipt)
    print("stable support", receipt["bi_depth_counts"], receipt["chosen"], flush=True)
    if {r["teacher"] for r in support} != {"math31", "code31"}:
        return
    changed, f = one_direction(model, support, protection, device)
    io.write_json(exp.REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **f})
    print("fixed-dose fit", {k: v for k, v in f.items() if k != "before"}, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if changed is None:
        return
    with patch.multiple(trial, WORK=exp.WORK, REPORT=exp.REPORT, LOCK=exp.LOCK):
        for role, edits in changed.items():
            receipt = trial.physical_copy(role, plan["anchor"], edits, f["actual_energy"])
            net, tok = exp.old.load_model(receipt["model"], device)
            for key, w in edits.items():
                if not torch.equal(net.get_parameter(key).detach().cpu(), w):
                    raise ValueError("Exact persisted weight does not reappear in original loader")
            for stage in ("train", "holdout"):
                rows, details = measure(net, tok, plan, stage, device, support, protection)
                io.write_json(
                    exp.WORK / f"{stage}_{role}.json",
                    {
                        "protocol_sha256": io.sha(exp.LOCK),
                        "fit_protocol_sha256": io.sha(LOCK),
                        "rows": rows,
                        "conditional_short_log_probability": details,
                    },
                )
                print(
                    stage, role, {d: sum(r["pass"] for r in a.values()) for d, a in rows.items()}, flush=True
                )
            del net
            gc.collect()
            torch.cuda.empty_cache()
    publish_report(plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "report"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    plan = exp.freeze()
    lock = freeze()
    print("fit frozen", io.sha(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.device)
    elif args.action == "report":
        publish_report(plan)
