"""Single protected minimum-norm writeback from verified whole-outcome preferences."""

import argparse
import gc
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_full_outcome_transfer as exp

io, trial = exp.io, exp.trial
LOCK = exp.REPORT / "fit_protocol.json"
EOS_WEIGHT = 0.12
TARGET = 0.20
REL = 0.004


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        io.verify(exp.LOCK, p["protocol_sha256"])
        io.verify(Path(__file__), p["fit_source_sha256"])
        return p
    p = {
        "protocol_sha256": io.sha(exp.LOCK),
        "fit_source_sha256": io.sha(Path(__file__)),
        "eligibility": "Matched teacher passed complete with actual stop, anchor did not pass. Code natural near-miss must have executed to a wrong result, not syntax/unsafe. Math needs explicit wrong scalar or a true cap with at least 64 generated proof tokens. Include <= all six frozen declarations; require actual verified sources spanning both math and code and at least two distinct named teachers.",
        "score": "All emitted action log probabilities averaged per native response; actual emitted EOS, if available, gets a separate .12 times EOS log likelihood. No token hallucinated after cap. Guards select the two shortest actually valid original completions from each domain; their whole-response average and genuine end likelihood receive distinct zero-response constraints.",
        "solve": "Minimum norm full matrix pullbacks for actual source outcome difference, teacher type each receives equal uplift .20. Cap .4% relative per existing tensor, one static edit. Positive-only outcome exact same four matrices and protected rows, but objective only true positive completion; actual BF16 squared displacement matched to within .5% per matrix.",
        "author_gate": "All originally passed 10 anchor safeguards still strictly / executably pass; ≥2 author near-miss losses restored naturally and evidence of higher fixed-outcome gap and positive passage likelihood in both domains. Exact parameter count and original loader equality. No new blind accessed for construction.",
        "author_control_before_blind": "Both candidates are evaluated on the same full fixed author and protection trajectories and archived as actual matched-dose BF16, even when independent blinded evaluation is not authorized by the unchanged author gate.",
        "declared_blind": "All roles on the same held public math, independently checked new programs and strict IFEval. Compare paired macro math/program against the greatest complete teacher by each replicate and the equal-dose positive-only control.",
    }
    io.write_json(LOCK, p)
    return p


def archived(phase, role):
    d = trial.read(exp.WORK / f"{phase}_{role}.json")
    io.verify(exp.LOCK, d["protocol_sha256"])
    return d["rows"]


def pair_data(plan):
    anchor = archived("construction", "fixed_masked")
    g = archived("guard", "fixed_masked")
    positives = {role: archived("construction", role) for role in exp.AUTHORS.values()}
    records = []
    rejected = []
    for d, rows in plan["construction"].items():
        for q in rows:
            k = q["id"]
            role = plan["author_role"][k]
            donor = positives[role][d][k]
            bad = anchor[d][k]
            miss = (
                (bad["answer_or_execution"] == "wrong")
                if d == "code"
                else (
                    bad["answer_or_execution"] is not None
                    or (bad["finish"] == "length" and len(bad["tokens"]) >= 64)
                )
            )
            if not donor["pass"] or donor["actual_stop"] not in plan["stops"] or bad["pass"] or not miss:
                rejected.append(
                    {
                        "id": k,
                        "domain": d,
                        "donor": role,
                        "donor_pass": donor["pass"],
                        "donor_finish": donor["finish"],
                        "anchor_pass": bad["pass"],
                        "anchor_finish": bad["finish"],
                        "anchor_remark": bad["answer_or_execution"],
                    }
                )
                continue
            records.append(
                {
                    "id": k,
                    "domain": d,
                    "teacher": role,
                    "input_ids": q["input_ids"],
                    "good": donor,
                    "bad": bad,
                }
            )
    guards = []
    for d, rows in plan["guard"].items():
        accepted = [
            q for q in rows if g[d][q["id"]]["pass"] and g[d][q["id"]]["actual_stop"] in plan["stops"]
        ]
        for q in sorted(
            accepted, key=lambda q: (len(q["input_ids"]) + len(g[d][q["id"]]["tokens"]), q["id"])
        )[:2]:
            guards.append({"id": q["id"], "domain": d, "input_ids": q["input_ids"], "good": g[d][q["id"]]})
    return records, guards, rejected, anchor, g


def raw_score(model, q, r, device):
    prompt = q["input_ids"]
    actions = r["tokens"]
    if not actions:
        raise ValueError("Actual no-token trajectory cannot be a whole sequence preference")
    tail = r["actual_stop"]
    if (r["finish"] == "eos") != (tail is not None):
        raise ValueError("An actual EOS observation is missing or fabricated")
    seq = prompt + (actions if tail is not None else actions[:-1])
    hidden = model.model(input_ids=torch.tensor([seq], device=device), use_cache=False).last_hidden_state[0]
    start = len(prompt) - 1
    labels = torch.tensor(actions, device=device)
    terms = []
    for j in range(0, len(actions), 192):
        end = min(j + 192, len(actions))
        z = model.lm_head(hidden[start + j : start + end]).float()
        terms.append(F.cross_entropy(z, labels[j:end], reduction="sum"))
    whole = -sum(terms) / len(actions)
    eos = None
    if tail is not None:
        z_stop = model.lm_head(hidden[start + len(actions)]).float()
        eos = z_stop.log_softmax(-1)[tail]
    return whole, eos


def weighted(signal):
    n, e = signal
    return n if e is None else n + EOS_WEIGHT * e


def directional_gradients(model, records, guards, device):
    model.requires_grad_(False)
    names = exp.EDIT
    args = {}
    stages = {}
    hooks = []
    for k in names:

        def watch(_m, x, y, k=k):
            if not y.requires_grad:
                y = y.requires_grad_(True)
            args[k] = x[0].detach()
            stages[k] = y
            return y

        hooks.append(model.get_submodule(k).register_forward_hook(watch))

    def pull(z, retain=False):
        g = torch.autograd.grad(z, [stages[k] for k in names], retain_graph=retain)
        out = []
        for k, signal in zip(names, g, strict=True):
            a = args[k].reshape(-1, args[k].shape[-1]).float()
            b = signal.reshape(-1, signal.shape[-1]).float()
            out.append((b.T @ a).flatten())
        return out

    def on(r, item):
        args.clear()
        stages.clear()
        return raw_score(model, r, item, device)

    teachers = sorted(set(x["teacher"] for x in records))
    good = {
        k: [
            torch.zeros_like(model.get_parameter(w + ".weight"), dtype=torch.float32).flatten() for w in names
        ]
        for k in teachers
    }
    contrast = {k: [torch.zeros_like(t) for t in a] for k, a in good.items()}
    guard_rows = []
    scores = {}
    cost = 0
    counts = Counter(x["teacher"] for x in records)
    try:
        with olmo_layer_rope(model):
            for row in records:
                role = row["teacher"]
                key = row["id"]
                vals = {}
                for stage in ("good", "bad"):
                    z = on(row, row[stage])
                    val = weighted(z)
                    g = pull(val)
                    end_weight = int(row[stage]["actual_stop"] is not None)
                    cost += len(row["input_ids"]) + len(row[stage]["tokens"]) - 1 + end_weight
                    vals[stage] = {
                        "full_mean_logp": float(z[0].detach()),
                        "true_stop_logp": float(z[1].detach()) if z[1] is not None else None,
                        "objective": float(val.detach()),
                    }
                    sign = 1 if stage == "good" else -1
                    for dst, signal in zip(contrast[role], g, strict=True):
                        dst.add_(signal, alpha=sign / counts[role])
                    if stage == "good":
                        for dst, signal in zip(good[role], g, strict=True):
                            dst.add_(signal, alpha=1 / counts[role])
                scores[key] = vals
            for q in guards:
                whole, stop = on(q, q["good"])
                guard_rows.append(pull(whole, retain=True))
                if stop is None:
                    raise ValueError("Guard terminal score required actual EOS")
                guard_rows.append(pull(stop))
                cost += len(q["input_ids"]) + len(q["good"]["tokens"])
                scores["guard/" + q["id"]] = {
                    "full_mean_logp": float(whole.detach()),
                    "true_stop_logp": float(stop.detach()),
                }
    finally:
        for a in hooks:
            a.remove()
    return (
        good,
        contrast,
        guard_rows,
        {
            "base_scores": scores,
            "gradient_forward_input_positions": cost,
            "true_teacher_counts": dict(counts),
            "protected_gradient_count": len(guard_rows),
        },
    )


@torch.no_grad()
def solve_basis(model, positive, contrast, guards, device):
    n = len(positive)
    by_role = sorted(positive)
    branches = {}
    fit = {}
    for label, source in (("candidate", contrast), ("positive_only", positive)):
        complete = [source[k] for k in by_role] + guards
        size = len(complete)
        gram = torch.zeros(size, size, device=device, dtype=torch.float64)
        for j in range(len(exp.EDIT)):
            x = torch.stack([r[j] for r in complete])
            gram += (x @ x.T).double()
            del x
        inv = gram.diag().clamp_min(1e-30).rsqrt()
        normalized = inv[:, None] * gram * inv[None, :]
        w, v = torch.linalg.eigh(normalized)
        m = w > w[-1] * 1e-7
        h = v[:, m]
        goal = torch.tensor([TARGET] * n + [0] * (size - n), device=device, dtype=torch.float64)
        coefficients = inv * (h @ ((h.T @ (inv * goal)) / w[m]))
        residual = float((gram @ coefficients - goal).abs().max())
        if residual > 0.01:
            return None, fit | {"failed": label, "max_constraint_residual": residual}
        directions = {}
        for j, key in enumerate(exp.EDIT):
            x = torch.stack([r[j] for r in complete])
            shape = model.get_submodule(key).weight.shape
            directions[key] = (coefficients.float() @ x).view(shape)
        branches[label] = directions
        fit[label] = {
            "rank": int(m.sum()),
            "max_constraint_residual": residual,
            "objective_energy": float(coefficients @ gram @ coefficients),
        }
    data = {"candidate": {}, "positive_only": {}}
    actual = {}
    gain = branches["candidate"]
    scale = min(
        1.0,
        *(
            REL * float(model.get_submodule(k).weight.float().norm()) / max(float(v.norm()), 1e-15)
            for k, v in gain.items()
        ),
    )
    for k, d in gain.items():
        w = model.get_submodule(k).weight
        row = (w.float() + d * scale).bfloat16()
        desired = float((row.float() - w.float()).square().sum(dtype=torch.float64))
        c = branches["positive_only"][k]
        if desired <= 0 or float(c.norm()) <= 0:
            return None, fit | {"failed": "actual BF16 dose is zero", "tensor": k}
        actual_dose, other, tie = trial.long.selection.matched(
            w, c * (desired**0.5 / float(c.norm())), desired
        )
        actual[k] = {"candidate": desired, "positive_only": actual_dose, "match": tie}
        data["candidate"][k + ".weight"] = row.cpu()
        data["positive_only"][k + ".weight"] = other.cpu()
    return data, fit | {"actual_energy": actual, "relative_candidate_scale": scale}


@torch.inference_mode()
def real_trajectory_scores(model, pairs, guards, device):
    output = {}
    with olmo_layer_rope(model):
        for q in pairs:
            output[q["id"]] = {}
            for key in ("good", "bad"):
                logp, eos = raw_score(model, q, q[key], device)
                output[q["id"]][key] = {
                    "full_mean_logp": float(logp),
                    "true_stop_logp": float(eos) if eos is not None else None,
                    "objective": float(weighted((logp, eos))),
                }
        for q in guards:
            logp, eos = raw_score(model, q, q["good"], device)
            output["guard/" + q["id"]] = {"full_mean_logp": float(logp), "true_stop_logp": float(eos)}
    return output


def effects(pairs, before, after):
    result = {}
    for q in pairs:
        k = q["id"]
        good = after[k]["good"]["objective"] - before[k]["good"]["objective"]
        bad = after[k]["bad"]["objective"] - before[k]["bad"]["objective"]
        result[k] = {
            "domain": q["domain"],
            "teacher": q["teacher"],
            "positive_gain": good,
            "negative_gain": bad,
            "relative_gain": good - bad,
        }
    areas = {}
    for key in ("math", "code"):
        vals = [x for x in result.values() if x["domain"] == key]
        if vals:
            areas[key] = {
                k: float(np.mean([x[k] for x in vals]))
                for k in ("positive_gain", "negative_gain", "relative_gain")
            }
    return result, areas


@torch.inference_mode()
def author_check(model, tok, plan, pairs, guards, original, reference, prior_scores, device):
    after = real_trajectory_scores(model, pairs, guards, device)
    individual, domains = effects(pairs, prior_scores, after)
    raw = {}
    for phase, queues in (("construction", plan["construction"]), ("guard", plan["guard"])):
        raw[phase] = {d: exp.captured_run(model, tok, plan, rows, d) for d, rows in queues.items()}
    lost = [
        k
        for d, rows in reference.items()
        for k, r in rows.items()
        if r["pass"] and not raw["guard"][d][k]["pass"]
    ]
    changed = {
        d: [k for k, r in rows.items() if r["pass"] and not original[d][k]["pass"]]
        for d, rows in raw["construction"].items()
    }
    eligible = {x["id"] for x in pairs}
    recovered = sorted({k for ids in changed.values() for k in ids} & eligible)
    guard_counts = {d: sum(x["pass"] for x in rows.values()) for d, rows in raw["guard"].items()}
    construct_counts = {d: sum(x["pass"] for x in rows.values()) for d, rows in raw["construction"].items()}
    scope_guard = all(guard_counts[d] >= 2 for d in ("math", "code"))
    qualified = (
        not lost
        and scope_guard
        and len(recovered) >= 2
        and len(domains) == 2
        and all(u["relative_gain"] > 0 and u["positive_gain"] >= 0 for u in domains.values())
    )
    data = {
        "qualified": qualified,
        "guard_loss_ids": lost,
        "guard_counts": guard_counts,
        "construction_counts": construct_counts,
        "actual_construction_recovered_of_fit": recovered,
        "all_construction_gains": changed,
        "by_domain_folded_likelihood": domains,
        "verified_source_pair_effects": individual,
        "trajectory_scores": after,
    }
    return data, raw


@torch.inference_mode()
def evaluate(model, tok, plan, role):
    direct = trial.read(io.DIRECT_CONFIG)
    scorer = io.prepare_scorer(direct["scorer"], direct["dataset"])
    out = {}
    for d, rows in plan["holdout"].items():
        out[d] = exp.prior.prior.old.native(model, tok, plan, rows, d, scorer)
        print("blind", role, d, sum(q["pass"] for q in out[d].values()), "/", len(rows), flush=True)
    return out


def summarize(plan):
    roles = ("fixed_masked", "math31", "code31", "if_teacher", "candidate", "positive_only")
    all_rows = {}
    scores = {}
    counts = {}
    sha = {}
    for role in roles:
        f = exp.WORK / f"holdout_{role}.json"
        x = trial.read(f)
        io.verify(exp.LOCK, x["protocol_sha256"])
        sha[role] = io.sha(f)
        all_rows[role] = x["rows"]
        scores[role] = {}
        counts[role] = {}
        for d, q in plan["holdout"].items():
            ids = [r["id"] for r in q]
            if set(ids) != set(x["rows"][d]):
                raise ValueError("Genuinely fresh blind identity is unequal across roles")
            pos = [x["rows"][d][k] for k in ids]
            scores[role][d] = np.array([r["pass"] for r in pos])
            counts[role][d] = {
                "pass": int(scores[role][d].sum()),
                "n": len(q),
                "eos": sum(r["finish"] == "eos" for r in pos),
            }
    rng = np.random.default_rng(exp.SEED)
    draw = {d: rng.integers(len(q), size=(10000, len(q))) for d, q in plan["holdout"].items()}
    mean = {k: float((r["math"].mean() + r["code"].mean()) * 0.5) for k, r in scores.items()}
    sample = {r: {d: v[d][i].mean(axis=-1) for d, i in draw.items()} for r, v in scores.items()}
    boot = {k: (r["math"] + r["code"]) * 0.5 for k, r in sample.items()}
    maxes = np.maximum.reduce([boot[k] for k in ("math31", "code31", "if_teacher")])
    strongest = max(mean[k] for k in ("math31", "code31", "if_teacher"))

    def paired(delta, point):
        return {
            "point_pp": 100 * float(point),
            "paired95_pp": (np.quantile(delta, [0.025, 0.975]) * 100).tolist(),
        }

    tests = {
        k: paired(boot["candidate"] - boot[k], mean["candidate"] - mean[k])
        for k in ("fixed_masked", "positive_only")
    }
    tests["best_full_teacher"] = paired(boot["candidate"] - maxes, mean["candidate"] - strongest)
    tests["ifeval_vs_if"] = paired(
        sample["candidate"]["ifeval"] - sample["if_teacher"]["ifeval"],
        scores["candidate"]["ifeval"].mean() - scores["if_teacher"]["ifeval"].mean(),
    )
    changes = {}
    for k in ("candidate", "positive_only"):
        changes[k] = {
            d: {
                "gains": [
                    i for i, r in q.items() if r["pass"] and not all_rows["fixed_masked"][d][i]["pass"]
                ],
                "losses": [
                    i for i, r in q.items() if not r["pass"] and all_rows["fixed_masked"][d][i]["pass"]
                ],
                "same_free_ids": sum(
                    r["tokens"] == all_rows["fixed_masked"][d][i]["tokens"]
                    and r["finish"] == all_rows["fixed_masked"][d][i]["finish"]
                    for i, r in q.items()
                ),
            }
            for d, q in all_rows[k].items()
        }
    qualified = (
        all(tests[x]["paired95_pp"][0] > 0 for x in ("fixed_masked", "positive_only", "best_full_teacher"))
        and not changes["candidate"]["ifeval"]["losses"]
    )
    out = {
        "protocol_sha256": io.sha(exp.LOCK),
        "fit_protocol_sha256": io.sha(LOCK),
        "scores": counts,
        "macro_pp": {k: 100 * v for k, v in mean.items()},
        "paired": tests,
        "changes": changes,
        "qualified": qualified,
        "raw_sha256": sha,
    }
    io.write_json(exp.REPORT / "results.json", out)
    print("paired independent", out, flush=True)


def run(plan, device):
    pairs, guards, rejected, anchor, reference = pair_data(plan)
    teachers = sorted({r["teacher"] for r in pairs})
    domains = sorted({r["domain"] for r in pairs})
    construction_stats = []
    for q in pairs:
        construction_stats.append(
            {
                "id": q["id"],
                "teacher": q["teacher"],
                "domain": q["domain"],
                "success_tokens": len(q["good"]["tokens"]),
                "success_stop": q["good"]["actual_stop"],
                "failure_tokens": len(q["bad"]["tokens"]),
                "failure_stop": q["bad"]["actual_stop"],
                "failure_remark": q["bad"]["answer_or_execution"],
                "failure_reason": q["bad"]["finish"],
            }
        )
    io.write_json(
        exp.REPORT / "preflight.json",
        {
            "protocol_sha256": io.sha(LOCK),
            "records": construction_stats,
            "excluded": rejected,
            "roles": teachers,
            "domains": domains,
            "guards": [
                {
                    "id": q["id"],
                    "domain": q["domain"],
                    "length": len(q["good"]["tokens"]),
                    "EOS": q["good"]["actual_stop"],
                }
                for q in guards
            ],
        },
    )
    print("verified whole trajectory preflight", construction_stats, rejected, flush=True)
    if len(teachers) < 2 or domains != ["code", "math"] or len(guards) != 4:
        return
    torch.set_float32_matmul_precision("highest")
    net, tok = exp.prior.prior.old.load_model(plan["anchor"], device)
    positive, contrast, protection, stats = directional_gradients(net, pairs, guards, device)
    edits, fit = solve_basis(net, positive, contrast, protection, device)
    io.write_json(exp.REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **stats, **fit})
    print("fit solved", fit, flush=True)
    del positive, contrast, protection
    gc.collect()
    torch.cuda.empty_cache()
    if edits is None:
        return
    with torch.inference_mode():
        for k, w in edits["candidate"].items():
            net.get_parameter(k).copy_(w.to(device))
    admit, raw = author_check(net, tok, plan, pairs, guards, anchor, reference, stats["base_scores"], device)
    io.write_json(exp.WORK / "candidate_author_raw.json", {"protocol_sha256": io.sha(LOCK), "rows": raw})
    io.write_json(exp.REPORT / "admission.json", {"protocol_sha256": io.sha(LOCK), **admit})
    print(
        "actual candidate author",
        {k: v for k, v in admit.items() if k not in ("trajectory_scores", "verified_source_pair_effects")},
        flush=True,
    )
    with torch.inference_mode():
        for k, w in edits["positive_only"].items():
            net.get_parameter(k).copy_(w.to(device))
    author, labeled = author_check(
        net, tok, plan, pairs, guards, anchor, reference, stats["base_scores"], device
    )
    io.write_json(
        exp.WORK / "positive_only_author_raw.json",
        {"protocol_sha256": io.sha(LOCK), "rows": labeled},
    )
    io.write_json(exp.REPORT / "positive_only_author.json", {"protocol_sha256": io.sha(LOCK), **author})
    print(
        "actual positive-only author",
        {k: v for k, v in author.items() if k not in ("trajectory_scores", "verified_source_pair_effects")},
        flush=True,
    )
    del net
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(trial, WORK=exp.WORK, REPORT=exp.REPORT, LOCK=exp.LOCK):
        receipts = {
            role: trial.physical_copy(role, plan["anchor"], changed, fit["actual_energy"])
            for role, changed in edits.items()
        }
        if not admit["qualified"]:
            return
        for role, changed in edits.items():
            receipt = receipts[role]
            model, tok = exp.prior.prior.old.load_model(receipt["model"], device)
            for k, t in changed.items():
                if not torch.equal(model.get_parameter(k).detach().cpu(), t):
                    raise ValueError("Physical model does not preserve actual BF16 closed form")
            reloaded = real_trajectory_scores(model, pairs, guards, device)
            expected = admit if role == "candidate" else author
            if reloaded != expected["trajectory_scores"]:
                raise ValueError("Reloaded actual BF16 trajectory scores differ")
            if role == "candidate":
                io.write_json(
                    exp.REPORT / "reloaded.json",
                    {
                        "protocol_sha256": io.sha(LOCK),
                        "receipt_sha256": io.sha(exp.REPORT / "candidate.json"),
                        "frozen_admission_sha256": io.sha(exp.REPORT / "admission.json"),
                    },
                )
            rows = evaluate(model, tok, plan, role)
            io.write_json(
                exp.WORK / f"holdout_{role}.json",
                {"protocol_sha256": io.sha(exp.LOCK), "model": receipt["model"], "rows": rows},
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "report"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    plan = exp.freeze()
    freeze()
    print("fit frozen", io.sha(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.device)
    elif args.action == "report":
        summarize(plan)
