"""Fit broad donor responses inside the same complete author protection space."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo31_reachable_fork_merge as evaluator
from scripts import eval_olmo31_whole_teacher_null_merge as fresh
from scripts import olmo31_whole_teacher_null_merge as whole

io, trial = whole.io, whole.trial
REPORT = whole.REPORT.parent / "broad_response_null_merge"
WORK = whole.WORK.parent / "olmo31_broad_response_null_merge"
LOCK = REPORT / "protocol.json"
SEED = 202612212021


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(Path(path), digest)
        return plan
    prior = whole.freeze()
    whole_fit = whole.REPORT / "fit.json"
    stats = trial.read(whole_fit)
    io.verify(whole.LOCK, stats["protocol_sha256"])
    # This mechanistic audit uses fit responses only. It cannot alter the prior arm, its gate, or either blind.
    for d in whole.ROLES:
        audit = stats["candidate"]["domain_response"][d]
        if audit["mean_relative_response_error"] < 1.0 or audit["mean_response_cosine"] >= 0.1:
            raise ValueError("Do not add a broad-response arm when the whole directions already transfer responses")
    pins = (Path(__file__), Path(whole.__file__), whole.LOCK, whole_fit, fresh.LOCK, Path(fresh.__file__))
    plan = prior | {
        "pins": {str(p): io.sha(p) for p in pins},
        "reason": "The physical whole-direction blend has <=0.1 fit-response cosine in both tasks, with error >= the zero map.",
        "fit": (
            "Use the identical full 8 math + 8 code teacher-success author trajectories and same 16 time "
            "samples per author, reference receiving states and all 7211 protected states. Predict each "
            "teacher's whole down-weight-difference response at the original receiving inputs with a shared "
            "static linear map on projected inputs. Author response Frobenius weight with equal per-task "
            "author count. Minimum residual-matching ridge; the unique nonnegative lambda bracketing to "
            "meet 0.4% is calculated solely from the weighted Gram eigenvalues, before any output scores."
        ),
        "control": "One fixed-seed output-row permutation of the same null-space map, matched to actual BF16 squared dose within 0.5%.",
        "independent_priority": (
            "Give the first untouched prospectively frozen new panel to the original whole method if it "
            "qualifies. Only if that author arm fails and this arm independently meets the unchanged "
            "author gate may this candidate use that still unopened new panel, never any previous independent data."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def ridge_for_cap(eig, energy, cap2):
    minimum = float(eig[-1]) * 1e-7

    def mass(amount):
        return float((eig * energy / (eig + amount).square()).sum())

    if mass(minimum) <= cap2:
        return minimum, mass(minimum)
    lo, hi = minimum, max(minimum, float(eig[-1]))
    while mass(hi) > cap2:
        hi *= 2
    for _ in range(45):
        middle = (lo + hi) * 0.5
        if mass(middle) > cap2:
            lo = middle
        else:
            hi = middle
    return hi, mass(hi)


@torch.no_grad()
def geometry(w, donors, guards, states):
    q, _ = torch.linalg.qr(guards.T.contiguous(), mode="reduced")
    # Compile a common fit matrix. The teacher kernels are full existing matrices, not fitted token heads.
    xs, ys, record = [], [], {}
    for domain, rows in states.items():
        source = (donors[domain].float() - w.float()).T
        record[domain] = []
        for row in rows:
            raw = row["matrix"]
            protected = raw - (raw @ q) @ q.T
            output = raw @ source
            author_factor = 1 / (float(output.norm()) * len(rows)**0.5)
            xs.append(protected * author_factor)
            ys.append(output * author_factor)
            record[domain].append({
                "id": row["id"], "states": row["n"], "forward_positions": row["forward_positions"],
                "whole_teacher_response_l2": float(output.norm()),
                "projected_receiver_l2_fraction": float(protected.norm() / raw.norm()),
            })
    x, y = torch.cat(xs), torch.cat(ys)
    gram = (x.double() @ x.double().T)
    eig, v = torch.linalg.eigh(gram)
    eig = eig.clamp_min(0.0)
    target = v.T @ y.double()
    cap = whole.LIMIT * float(w.float().norm())
    ridge, norm_sq = ridge_for_cap(eig, target.square().sum(dim=-1), cap**2)
    coeff = v @ (target / (eig + ridge)[:, None])
    delta = coeff.T.float() @ x
    rel = float(delta.norm()) / float(w.float().norm())
    if rel > whole.LIMIT:
        delta *= whole.LIMIT / rel
    changed = (w.float() + delta).bfloat16()
    e = float((changed.float() - w.float()).square().sum(dtype=torch.float64))
    if not e:
        raise ValueError("Broad response fit vanished in actual BF16")
    generator = torch.Generator(device=w.device).manual_seed(SEED)
    permuted = delta[torch.randperm(w.shape[0], generator=generator, device=w.device)]
    control_energy, control, nonce = trial.long.selection.matched(
        w, permuted * (e**0.5 / float(permuted.norm())), e
    )
    if abs(e / control_energy - 1) > 0.005:
        raise ValueError("Broad response same-dose nullspace control is outside tolerance")
    stats = {
        "states": len(x), "continuous_fit_rank_upper_bound": len(x), "ridge": ridge,
        "projected_gram_max_eigenvalue": float(eig[-1]), "continuous_predicted_squared_dose": norm_sq,
        "continuous_relative_motion": float(delta.norm() / w.float().norm()),
        "continuous_original_guard_response_rms": float((guards @ delta.T).square().mean().sqrt()),
        "dose": {"candidate": e, "shuffled": control_energy, "match": nonce}, "whole_teacher_author_responses": record,
    }
    for role, weighed in (("candidate", changed), ("shuffled", control)):
        change = weighed.float() - w.float()
        rms = (guards @ change.T).square().mean(dim=-1).sqrt()
        stats[role] = {
            "guard_bf16_response_rms_median": float(rms.median()),
            "guard_bf16_response_rms_p95": float(torch.quantile(rms, .95)), "task_response": {},
        }
        for domain, rows in states.items():
            relative, cosine = [], []
            base = (donors[domain].float() - w.float()).T
            for row in rows:
                actual = row["matrix"] @ change.T
                teacher = row["matrix"] @ base
                relative.append(float((actual - teacher).norm() / teacher.norm()))
                cosine.append(float((actual * teacher).sum() / (actual.norm() * teacher.norm())))
            stats[role]["task_response"][domain] = {
                "relative_response_error_mean": sum(relative) / len(relative),
                "direction_cosine_mean": sum(cosine) / len(cosine),
            }
    return {"candidate": changed.cpu(), "shuffled": control.cpu()}, stats


def run(plan, device):
    with patch.multiple(whole, REPORT=REPORT, WORK=WORK, LOCK=LOCK, geometry=geometry):
        whole.run(plan, device)


def independent(plan, roles, device, summarize=False):
    primary = trial.read(whole.REPORT / "candidate_author.json")
    if primary["qualified"] or list(whole.WORK.glob("independent_*.json")):
        raise ValueError("The fresh panel belongs to the admitted primary arm or has already been opened")
    ours = trial.read(REPORT / "candidate_author.json")
    control = trial.read(REPORT / "shuffled_author.json")
    if not ours["qualified"] or control["original_guard_losses"]:
        raise ValueError("Precommitted author gate prohibits using the fresh holdout")
    panel = fresh.freeze(whole.freeze())
    with patch.multiple(whole.reach, REPORT=REPORT, WORK=WORK, LOCK=LOCK), patch.object(evaluator, "LOCK", fresh.LOCK), patch.object(evaluator, "SEED", fresh.SEED):
        if summarize:
            evaluator.summarize(panel)
        else:
            evaluator.run(plan, panel, roles, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "blind", "summarize"))
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--roles", nargs="+", default=evaluator.ROLES, choices=evaluator.ROLES)
    args = parser.parse_args()
    protocol = freeze()
    print("frozen broad response null map", io.sha(LOCK), flush=True)
    if args.action == "run":
        run(protocol, args.device)
    elif args.action in ("blind", "summarize"):
        independent(protocol, args.roles, args.device, args.action == "summarize")
