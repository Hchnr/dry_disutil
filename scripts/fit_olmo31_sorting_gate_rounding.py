"""Repair BF16 roundoff after a gate-only input-nullspace solve."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import fit_olmo31_sorting_gate_nullspace as null
from scripts.ifeval_run import sha, write_json

gate, study, old, onset = null.gate, null.study, null.old, null.onset
REPORT, WORK = null.REPORT, null.WORK
LOCK, OUT = REPORT / "rounding_protocol.json", REPORT / "rounding_candidate.json"
ROLE = "ffn_gate_rounding_transport"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    refs = (Path(__file__), null.LOCK, null.OUT, gate.LOCK)
    plan = {"pins": {str(p): sha(p) for p in refs}, "iterations": 8, "correction_frob_budget": .35,
            "guard_target": .015625, "doses": [1.0, .5, 2.0, .25, 4.0],
            "scope": "Separate bounded repair for BF16 guard misses after the continuous input-nullspace solve. "
                     "Only optimize errors measured in the same locked source archive. Project the incremental "
                     "gate correction off actual source inputs. Keep only monotone improvements in full-vocab "
                     "guard screening without losing source actions."}
    write_json(LOCK, plan)
    return plan


def protected_score(screen, source):
    lost = screen[:, 3] == 0
    return int((lost & source).sum()), int((lost & ~source).sum()), -float(screen[lost & ~source, 1].sum())


def repair(cache, theta, plan):
    source = cache.source.cpu().numpy()
    device = cache.device
    baseline = theta
    screen = gate.down.screen(cache, theta)
    constraints = torch.empty((0, cache.z.shape[1]), dtype=torch.float64, device=device)
    axes = null.append_independent_rows(constraints, cache.z[cache.source].double())
    guard = old.protocol.freeze()["protection"]
    strength = study.leases.pinned(old.OUT)["selected_strength"]
    metric = null.InputNullReadout(cache, cache.anchors, strength, guard["score_temperature"], axes)
    current = protected_score(screen, source)
    output = [{"iteration": 0, "source_misses": current[0], "guard_misses": current[1]}]
    for iteration in range(plan["iterations"]):
        if current[:2] == (0, 0):
            break
        wrong = np.flatnonzero((screen[:, 3] == 0) & ~source)
        if not len(wrong):
            break
        i = torch.tensor(wrong, device=device)
        rivals = torch.tensor(screen[wrong, 0], dtype=torch.long, device=device)
        rhs = torch.tensor(plan["guard_target"] - screen[wrong, 1], dtype=torch.float64, device=device)
        step, optimization = metric.solve(cache.pair_beta(i, rivals).double(), cache.z[i].double(), rhs)
        tests = []
        best = (current, theta, screen)
        for dose in plan["doses"]:
            candidate = theta + dose * step
            distance = float((candidate - baseline).norm())
            if distance > plan["correction_frob_budget"]:
                continue
            observation = gate.down.screen(cache, candidate)
            score = protected_score(observation, source)
            tests.append({"dose": dose, "source_misses": score[0], "guard_misses": score[1],
                          "total_negative_guard_margin": score[2], "frob_from_input_null": distance})
            if score < best[0] and score[0] == 0:
                best = score, candidate, observation
            if best[0][:2] == (0, 0):
                break
        print("BF16 gate repair", iteration + 1, tests, flush=True)
        output.append({"iteration": iteration + 1, "tests": tests, "source_misses": best[0][0],
                       "guard_misses": best[0][1], "optimizer_status": optimization})
        if best[0] == current:
            break
        current, theta, screen = best
    return theta, output


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    protocol, fit = freeze(), gate.freeze()
    previous = study.leases.pinned(null.OUT)
    orig, early = study.leases.pinned(old.source.OUT), study.leases.pinned(onset.capture.OUT)
    with np.load(orig["archive"], allow_pickle=False) as a, np.load(early["archive"], allow_pickle=False) as b:
        archive = {k: np.concatenate((a[k], b[k])) for k in a.files}
    base = study.freeze()["models"]["fixed_masked"]
    refs = [LOCK, null.OUT]
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        cache = gate.GateGeometry(archive, base, fit, device, {"tracks": orig["tracks"] + early["tracks"]})
        baseline, trace, guarded = null.solve(cache, null.freeze())
        if trace[-1]["guard_misses"] != previous["trace"][-1]["guard_misses"] or (
            sorted(guarded) != previous["guard_positions_in_nullspace"]
        ):
            raise ValueError("Cannot repair a non-reproduced input-nullspace result")
        theta, repair_trace = repair(cache, baseline, protocol)
        cut = cache.planned_changes(theta)
        delta = cut.double() - cache.gate_cut.double()
        result = {"role": ROLE, "gpu": gpu, "trace": repair_trace,
                  "gate_values_changed": int(delta.ne(0).sum()), "gate_rows_changed": int(delta.ne(0).any(1).sum()),
                  "relative_gate_F": float(delta.norm() / cache.gate_weight.double().norm()),
                  "eligible_for_cold": repair_trace[-1]["source_misses"] == repair_trace[-1]["guard_misses"] == 0}
        if result["eligible_for_cold"]:
            weight = cache.gate_weight.clone()
            weight[cache.channels] = cut
            result["model"] = gate.prior.export(base, cache.gate_key, weight.cpu(), (WORK / ROLE).resolve())
            coefficients = WORK / "rounding_repair_coefficients.npz"
            np.savez(coefficients, channels=cache.channels.cpu().numpy(), basis=cache.basis.cpu().numpy(),
                     theta=theta.cpu().numpy())
            refs.append(coefficients)
    result["pins"] = {str(p): sha(p) for p in refs}
    write_json(OUT, result)
    print(ROLE, result["eligible_for_cold"], result["relative_gate_F"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args().gpu)
