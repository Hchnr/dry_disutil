"""Probe teacher-donor groups with an output-space Fisher code guard and exact BF16 doses."""

import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import torch

from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_rational_branch_scout as domain_math
from scripts import eval_olmo31_fusion_branch_transport_extension as code_archive
from scripts import eval_olmo31_fusion_independent_domains as physical
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

ROOT = physical.PARENT / "grouped_donor_output_fisher"
LOCK, OUT = ROOT / "protocol.json", ROOT / "results.json"
TRAIN = Path("reports/delta_geometry/olmo_math_code_domain_covariance/plan.json")
TOP, SCALE, RIDGE, RADIUS = 32, .25, .20, .65
SALT = "olmo31-grouped-donor-fisher-v1/"
SEMANTIC = re.compile(r"\d|[+*/=−×÷]|\\(?:frac|cdot|times)")
ORDER = ("math_fit", "gsm_check", "algebra", "number_theory", "code_fit", "code_check", "code_only")
READ = physical.read


def seal(path, value):
    if path.exists() and READ(path) != value:
        raise ValueError(f"Result changed after freeze: {path}")
    if not path.exists():
        write_json(path, value)


def choose(rows, n, stream):
    return sorted(rows, key=lambda c: sha256((SALT + stream + "/" + c["id"]).encode()).digest())[:n]


def speech(c, tok, family):
    ids, start = c["input"], c["prompt_tokens"]
    true_positions = [j for j in range(start + 16, min(len(ids), start + 380))
                      if SEMANTIC.search(tok.decode([ids[j]], skip_special_tokens=False))
                      and "answer" not in tok.decode([ids[j]], skip_special_tokens=False).lower()]
    if len(true_positions) < 6:
        return None
    sample = np.linspace(0, len(true_positions) - 1, 6, dtype=int)
    selected = [true_positions[j] for j in sample]
    return {"id": c["id"], "family": family, "input": ids[:selected[-1]],
            "positions": [i - 1 for i in selected], "targets": [ids[i] for i in selected]}


def programs(tok):
    a = READ(code_archive.LOCK)
    r = {role: {q["id"]: q for q in code_archive.results(a, role)["rows"]} for role in code_archive.ROLES}
    cases = []
    for c, ids, _ in code_archive.entries(a, tok):
        recorded = {role: rows[c["id"]] for role, rows in r.items()}
        if recorded["code"]["verdict"] != "pass":
            continue
        streams = {role: x["tokens"] for role, x in recorded.items() if x["verdict"] == "pass" and len(x["tokens"]) >= 12}
        if "code" not in streams:
            continue
        group = "both" if "fusion" in streams else "code_only"
        t = []
        for role, out in sorted(streams.items()):
            spots = np.linspace(8, min(230, len(out) - 1), 4, dtype=int).tolist()
            if len(set(spots)) != 4:
                raise ValueError("Code span has too few nonduplicate points")
            t.append({"id": c["id"] + "/" + role, "case_id": c["id"], "family": "code", "trajectory": role,
                      "input": ids + out[:spots[-1]], "positions": [len(ids) + k - 1 for k in spots],
                      "targets": [out[k] for k in spots]})
        cases.append({"id": c["id"], "group": group, "streams": t, "assertions_sha256": c["tests_sha256"]})
    common = choose([c for c in cases if c["group"] == "both"], 8, "code-case")
    exclusive = choose([c for c in cases if c["group"] == "code_only"], 2, "code-exclusive")
    return common[:4], common[4:], exclusive


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    m = physical.checkpoint_sources()
    anchor, math, code = (m[k] for k in ("fixed_masked", "math31", "code31"))
    base_path = Path("data/models/olmo-base")
    base = Weights(base_path).provenance()
    tokenizer_path = Path(anchor["path"]) / "tokenizer.json"
    tok = domain_math.Tokenizer.from_file(str(tokenizer_path))
    gsm = READ(TRAIN)["captures"]["math"]
    candidates = {k: [q for a in rows if a["id"].startswith("gsm8k-public-train-")
                      and (q := speech(a, tok, "gsm")) is not None] for k, rows in gsm.items()}
    ref = domain_math.checked()
    paths = domain_math.baselines(ref)["math31"]
    math_holds = []
    for c in ref["cases"]:
        out = paths[c["id"]]
        if not out["strict"]:
            continue
        original = {"id": c["id"], "input": c["input_ids"] + out["tokens"], "prompt_tokens": len(c["input_ids"])}
        if q := speech(original, tok, c["subject"]):
            math_holds.append(q)
    groups = [
        {"id": f"{band}/{kind}/{proj}", "keys": [f"model.layers.{l - 1}.{proj}.weight" for l in layers]}
        for band, kind, layers in (("17-24", "slide", (19, 23)), ("17-24", "full", (20, 24)),
                                   ("25-32", "slide", (27, 31)), ("25-32", "full", (28, 32)))
        for proj in ("self_attn.o_proj", "mlp.down_proj")
    ]
    safe_fit, safe_check, code_only = programs(tok)
    sets = {"math_fit": choose(candidates["fit"], 6, "gsm-fit"), "gsm_check": choose(candidates["check"], 3, "gsm-check"),
            "algebra": choose([q for q in math_holds if q["family"] == "algebra"], 2, "algebra"),
            "number_theory": choose([q for q in math_holds if q["family"] == "number_theory"], 2, "number-theory"),
            "code_fit": [x for s in safe_fit for x in s["streams"]],
            "code_check": [x for s in safe_check for x in s["streams"]],
            "code_only": [x for s in code_only for x in s["streams"]]}
    counts = dict(zip(sets, (6, 3, 2, 2, 8, 8, 2), strict=True))
    if any(len(sets[k]) != n for k, n in counts.items()):
        raise ValueError(f"Insufficient genuinely distinct archived semantic spans: {[(k,len(v)) for k,v in sets.items()]}")
    combined = [q["id"] for v in sets.values() for q in v]
    if len(set(combined)) != len(combined) or not all(q.startswith("math-train-") for k in ("algebra", "number_theory") for q in [r["id"] for r in sets[k]]):
        raise ValueError("Overlapping spans or MATH evaluation inputs in project-scope archives")
    files = (Path(__file__), TRAIN, domain_math.LOCK, domain_math.WORK / "math31.json", code_archive.LOCK,
             code_archive.DATA, *[code_archive.log_path(r) for r in code_archive.ROLES], tokenizer_path,
             *(Path(s["receipt"]) for s in (anchor, math, code)), base_path / "source.json",
             Path("scripts/compression_nll.py"), Path("src/drydistill/olmo_rope.py"))
    p = {"sources": {str(f): sha(f) for f in files}, "anchor": anchor, "teacher": math,
         "base": {"path": str(base_path), "shards": base["weights"]}, "cases": sets, "group_names": groups,
         "old_verified_APPS_case_ids": [q["id"] for q in safe_fit + safe_check + code_only],
         "dose": {"endpoint_times_raw_teacher_minus_base": SCALE, "norm_times_smallest_realized_central_group": RADIUS,
                  "maximum_relative_actual_BF16_error": .01},
         "forward_metric": "At frozen, multi-position semantic arithmetic spans score actual teacher target token logp. "
                           "Math fitting uses old GSM author train paths only; shade neither old MATH author algebra/number-theory "
                           "nor GSM checks nor protected-code check paths into the optimizer. Code fit has both original Code "
                           "and fixed fusion's independently actually executing trajectories. Use anchor top 32 probabilities "
                           "plus exact aggregate tail for output Fisher. Realize symmetric BF16 endpoints per architectural group; "
                           "central full-network derivatives in nats per actual parameter-step norm. Form 8x8 code Gram with "
                           "per-position square-root probability weights and centered log-probability slopes. Compare full Gram "
                           "to diagonal-only, same teacher target vector, ridge, total physical BF16 squared dose, weights and inputs. "
                           "No optimization episodes, no current or official transfer outputs, no new generation or backward.",
         "ridge_relative_mean_diagonal": RIDGE,
         "gate": {"held_algebra_gain": .002, "held_number_theory_gain": .002, "held_gsm_gain": .002,
                  "held_each_math_family_full_not_below_diagonal": True,
                  "held_code_topk_tail_KL_cap": .002, "held_code_KL_relative_max_of_diagonal": .90,
                  "code_exclusive_mean_logp_drop_max": .02,
                  "gsm_loo_at_least_four_predict_positive": True}}
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, p)
    print("frozen grouped output Fisher", sha(LOCK), counts, flush=True)
    return p


def parameters(model, name):
    module = model
    for atom in name.split("."):
        module = getattr(module, atom)
    return module


def evaluate(model, cases, device, top_ids=None):
    table, metrics, supports, target = [], [], [], []
    for case in cases:
        x = torch.tensor([case["input"]], device=device)
        indices = torch.tensor(case["positions"], device=device)
        logits = model(x, use_cache=False, logits_to_keep=indices).logits[0].float()
        logp = logits.log_softmax(-1)
        value = logp[torch.arange(logits.shape[0], device=device), torch.tensor(case["targets"], device=device)].cpu().numpy()
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite full-network target metric")
        metrics.append(float(value.mean()))
        if case["family"] != "code":
            continue
        ix = logits.topk(TOP).indices if top_ids is None else top_ids[case["id"]].to(device)
        y = logp.gather(1, ix).double()
        # The tail is a single probability bucket on the full 100,278-token
        # vocabulary rather than an independently renormalized top-K support.
        z = torch.log1p(-y.exp().sum(1).clamp_max(1 - 1e-12))
        table.append(torch.cat((y, z[:, None]), 1).cpu().numpy())
        supports.append((case["id"], ix.cpu()))
        target.append(value)
    return np.array(metrics), np.concatenate(table, axis=0), dict(supports)


def value_updates(base, direction, coeff):
    return {k: (base[k].float() + coeff * d).bfloat16() for k, d in direction.items()}


def distance(base, other):
    return sum(float((base[k].float() - t.float()).square().sum(dtype=torch.float64)) for k, t in other.items())


def set_weights(model, weights):
    for key, value in weights.items():
        parameters(model, key).copy_(value)


def draw_dosed(base, direction, target):
    lower = (0., base, 0.)
    higher = (1.,) + (None, None)
    high = 1.
    for _ in range(6):
        current = value_updates(base, direction, high)
        val = distance(base, current)
        higher = (high, current, val)
        if val >= target:
            break
        high *= 2
    if higher[2] < target:
        raise ValueError("Actual signed BF16 step cannot meet the fixed experiment dose")
    for _ in range(21):
        middle = (lower[0] + higher[0]) / 2
        trial = value_updates(base, direction, middle)
        dose = distance(base, trial)
        if dose > target:
            higher = middle, trial, dose
        else:
            lower = middle, trial, dose
        if abs(dose - target) / target < .0025:
            return trial, dose, middle
    best = min((lower, higher), key=lambda x: abs(x[2] - target))
    return best[1], best[2], best[0]


def fit(gsm_gradient, fisher):
    penalty = RIDGE * float(np.trace(fisher)) / len(fisher)
    if not np.isfinite(penalty) or penalty < 1e-14:
        raise ValueError("No measurable code Fisher response on the frozen anchors")
    identity = np.eye(len(fisher))
    u = np.linalg.solve(fisher + penalty * identity, gsm_gradient.mean(axis=0))
    v = np.linalg.solve(np.diag(np.diag(fisher)) + penalty * identity, gsm_gradient.mean(axis=0))
    loo = []
    for i, y in enumerate(gsm_gradient):
        x = np.linalg.solve(fisher + penalty * identity, np.delete(gsm_gradient, i, axis=0).mean(axis=0))
        loo.append(float(y @ x / max(np.linalg.norm(x), 1e-15)))
    if min(np.linalg.norm(u), np.linalg.norm(v)) == 0:
        raise ValueError("No donor direction under the teacher target")
    return {"full": u / np.linalg.norm(u), "diagonal": v / np.linalg.norm(v)}, loo, penalty


def comparisons(p, cases, fit_rows, anchor, current):
    result = {}
    for name, (m, buckets) in current.items():
        idx = 0
        scores = {}
        for split in ORDER:
            cohort = p["cases"][split]
            gap = m[idx:idx + len(cohort)] - anchor[0][idx:idx + len(cohort)]
            scores[split] = {"per_trace_target_logp_delta": dict(zip([c["id"] for c in cohort], gap.tolist(), strict=True)),
                             "mean": float(gap.mean())}
            idx += len(cohort)
        middle = fit_rows + 4 * len(p["cases"]["code_check"])
        kl = (np.exp(anchor[1]) * (anchor[1] - buckets)).sum(1)
        scores["held_code_KL"] = float(kl[fit_rows:middle].mean())
        scores["fit_code_KL"] = float(kl[:fit_rows].mean())
        result[name] = scores
    full, diag, policy = result["full"], result["diagonal"], p["gate"]
    gate = all(full[k]["mean"] >= policy[f"held_{k.replace('gsm_check','gsm')}_gain"]
               and full[k]["mean"] >= diag[k]["mean"] for k in ("gsm_check", "algebra", "number_theory"))
    gate &= (full["held_code_KL"] <= policy["held_code_topk_tail_KL_cap"]
             and full["held_code_KL"] <= policy["held_code_KL_relative_max_of_diagonal"] * diag["held_code_KL"]
             and full["code_only"]["mean"] >= -policy["code_exclusive_mean_logp_drop_max"])
    return result, bool(gate)


@torch.inference_mode()
def run(index):
    p = freeze()
    device = f"cuda:{index}"
    torch.set_num_threads(4)
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        if torch.cuda.mem_get_info(index)[0] < 25 * 1024**3:
            raise ValueError("Insufficient memory for frozen dense endpoint perturbations")
        for spec in (p["anchor"], p["teacher"], p["base"]):
            for f, digest in spec["shards"].items():
                verify(Path(spec["path"]) / f, digest)
        model = load_checkpoint(Path(p["anchor"]["path"]), device)
        if sum(w.numel() for w in model.parameters()) != physical.PARAMETERS or model.dtype != torch.bfloat16:
            raise ValueError("Anchor serialization is no longer the registered full BF16 architecture")
        reader, common = (Weights(p[k]["path"]) for k in ("teacher", "base"))
        blocks = p["group_names"]
        frozen = {k: parameters(model, k).detach().clone() for v in blocks for k in v["keys"]}
        cases = [c for split in ORDER for c in p["cases"][split]]
        fit_rows = 4 * len(p["cases"]["code_fit"])
        derivatives, code_slopes, norm, raw_basis = [], [], [], []
        with olmo_layer_rope(model):
            q, z, top = evaluate(model, cases, device)
            for j, group in enumerate(blocks):
                base = {k: frozen[k] for k in group["keys"]}
                donor = {k: (reader.tensor(k, device).float() - common.tensor(k, device).float()) * SCALE for k in base}
                pos, neg = value_updates(base, donor, 1.), value_updates(base, donor, -1.)
                raw = {k: (pos[k].float() - neg[k].float()) * .5 for k in base}
                size = sum(float(v.square().sum(dtype=torch.float64)) for v in raw.values()) ** .5
                if size <= 0:
                    raise ValueError(f"No physical BF16 endpoint displacement: {group['id']}")
                for sign, vals in ((1, pos), (-1, neg)):
                    set_weights(model, vals)
                    y, w, _ = evaluate(model, cases, device, top)
                    if sign == 1:
                        first, first_code = y, w
                derivatives.append((first - y) / (2 * size))
                code_slopes.append((first_code - w) / (2 * size))
                norm.append(size)
                raw_basis.append({k: v / size for k, v in raw.items()})
                set_weights(model, base)
                print("physical ± endpoint group", j + 1, "/", len(blocks), group["id"], size, flush=True)
            d = np.stack(derivatives, axis=1)
            slope = np.stack(code_slopes, axis=-1)[:fit_rows]
            prob = np.exp(z[:fit_rows])
            center = slope - (prob[..., None] * slope).sum(1, keepdims=True)
            factor = (prob[..., None] ** .5 * center).reshape(-1, len(blocks))
            fisher = factor.T @ factor / fit_rows
            math_fit = len(p["cases"]["math_fit"])
            coeff, loo, ridge = fit(d[:math_fit], fisher)
            budget = (RADIUS * min(norm)) ** 2
            phases, current = {}, {}
            for name, w in coeff.items():
                direction = {k: v * float(w[j]) for j, block in enumerate(raw_basis) for k, v in block.items()}
                final, achieved, alpha = draw_dosed(frozen, direction, budget)
                error = abs(achieved - budget) / budget
                phases[name] = {"coefficients": w.tolist(), "dose": achieved, "target_relative_gap": error, "alpha": alpha,
                                "changed_coordinates": sum(int((v != frozen[k]).count_nonzero()) for k, v in final.items())}
                if error > p["dose"]["maximum_relative_actual_BF16_error"]:
                    seal(ROOT / "dose_failure.json", {"protocol_sha256": sha(LOCK), "wanted": budget, "actual": phases})
                    raise ValueError(f"Physical dose gate failed before interpreting held paths: {name} {error}")
                set_weights(model, final)
                v, guard, _ = evaluate(model, cases, device, top)
                current[name] = (v, guard)
                phases[name]["actual_group_doses"] = [distance(frozen, {k: final[k] for k in g["keys"]}) for g in blocks]
                set_weights(model, frozen)
                print("actual BF16 comparison", name, achieved, error, flush=True)
    difference, gate = comparisons(p, cases, fit_rows, (q, z), current)
    same_dose = abs(phases["full"]["dose"] - phases["diagonal"]["dose"]) / budget
    gate = gate and sum(x > 0 for x in loo) >= 4 and same_dose <= p["dose"]["maximum_relative_actual_BF16_error"]
    res = {"protocol_sha256": sha(LOCK), "goal_dose": budget, "actual_comparison_relative_dose_gap": same_dose,
           "groups_bf16_central_norms": norm, "ridge_actual": ridge, "code_fisher": fisher.tolist(),
           "code_fisher_relative_offdiag_frobenius": float(np.linalg.norm(fisher - np.diag(np.diag(fisher))) / np.linalg.norm(fisher)),
           "train_GSM_leave_one_out_predicted_nats": loo, "output_endpoints": phases, "paired_evaluation": difference,
           "anchor_target_logp": dict(zip([c["id"] for c in cases], q.tolist(), strict=True)), "passed": gate,
           "fixed_forward_calls": len(cases) * (1 + 2 * len(blocks) + 2),
           "replayed_tokens": sum(len(c["input"]) for c in cases) * (1 + 2 * len(blocks) + 2)}
    seal(OUT, res)
    print("Fisher causal gate", gate, same_dose, sha(OUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--gpu", default=5, type=int)
    args = parser.parse_args()
    freeze() if args.stage == "freeze" else run(args.gpu)
