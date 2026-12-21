"""Protect frozen native FFN inputs against conditional SwiGLU gate writes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import fit_olmo31_sorting_gate_transport as gate
from scripts.ifeval_run import sha, write_json

old, study, onset = gate.old, gate.study, gate.onset
REPORT, WORK = gate.REPORT, gate.WORK
LOCK, OUT = REPORT / "input_null_protocol.json", REPORT / "input_null_candidate.json"
ROLE = "ffn_gate_input_null"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    ref = (Path(__file__), gate.LOCK, gate.OUT)
    protocol = {"pins": {str(p): sha(p) for p in ref}, "iterations": 18,
                "guards_added_per_round": 24, "guard_span_limit": 192, "source_margin": .125,
                "scope": "Second, separately registered solver following greedy gate fit divergence. Keep the same "
                         "256 channels, rank, prompts and readout loss. Add only cached guard inputs that changed "
                         "their winning token to the exact continuous input nullspace, then recheck physical BF16."}
    write_json(LOCK, protocol)
    return protocol


class InputNullReadout(old.ReadoutMetric):
    def __init__(self, cache, records, strength, temperature, axes):
        self.device = cache.device
        self.axes = axes
        index = torch.tensor([i for i, _, _ in records], device=self.device)
        rivals = torch.tensor([t for _, t, _ in records], device=self.device)
        gaps = torch.tensor([g for _, _, g in records], device=self.device, dtype=torch.float64)
        native = cache.z[index].double()
        self.z = self.project(native)
        c = cache.pair_beta(index, rivals).double()
        p = torch.sigmoid(-gaps / temperature)
        c *= (.05 + .95 * 4 * p * (1 - p)).sqrt()[:, None]
        leverage = c.square().sum(1) * native.square().sum(1)
        self.c = c * (strength / leverage.mean()).sqrt()
        core = self.gram(self.c, self.z, self.c, self.z)
        self.cholesky = torch.linalg.cholesky(core + torch.eye(len(c), device=self.device, dtype=core.dtype))
        self.strength = strength

    def project(self, x):
        return x - (x @ self.axes.T) @ self.axes

    def solve(self, c, z, rhs):
        result, status = super().solve(c, self.project(z), rhs)
        return self.project(result.double()).float(), status


def append_independent_rows(axes, rows):
    for row in rows:
        norm = row.norm()
        residual = row - (row @ axes.T) @ axes
        residual -= (residual @ axes.T) @ axes
        length = residual.norm()
        if length > 1.e-8 * norm:
            axes = torch.cat((axes, residual[None] / length), dim=0)
    return axes


def solve(cache, plan):
    device = cache.device
    source = cache.source.cpu().numpy()
    expected, original_top, scores = cache.win.cpu().numpy(), cache.top.cpu().numpy(), cache.top_score.cpu().numpy()
    desired_base = cache.want_score.cpu().numpy()
    margin = plan["source_margin"]
    active = {(i, int(rival)): float(logit - desired_base[i] + margin)
              for i in np.flatnonzero(source)
              for rival, logit in zip(original_top[i], scores[i], strict=True) if rival != expected[i]}
    axes = torch.empty((0, cache.z.shape[1]), device=device, dtype=torch.float64)
    theta = torch.zeros((cache.basis.shape[1], cache.z.shape[1]), device=device)
    selected, log = set(), []
    guard = old.protocol.freeze()["protection"]
    strength = study.leases.pinned(old.OUT)["selected_strength"]
    for step in range(plan["iterations"] + 1):
        screen = gate.down.screen(cache, theta)
        needs = screen[:, 3] == 0
        stats = {"iteration": step, "source_misses": int((needs & source).sum()),
                 "guard_misses": int((needs & ~source).sum()), "rank_nullspace": len(axes),
                 "weakest_source": float(screen[source, 1].min()), "continuous_F": float(theta.norm())}
        log.append(stats)
        print("gate input nullspace", stats, flush=True)
        if step == plan["iterations"] or not needs.any():
            return theta, log, selected
        candidates = sorted(np.flatnonzero(needs & ~source), key=lambda i: screen[i, 1])
        quota = min(plan["guards_added_per_round"], plan["guard_span_limit"] - len(selected))
        new = [int(i) for i in candidates if i not in selected][:quota]
        if new:
            selected.update(new)
            axes = append_independent_rows(axes, cache.z[new].double())
        for i in np.flatnonzero(source & (screen[:, 1] < margin)):
            rival = int(screen[i, 0])
            I = torch.tensor([i], device=device)
            R = torch.tensor([rival], device=device)
            estimate = float((cache.pair_beta(I, R) * (cache.z[I].float() @ theta.T)).sum())
            target = margin - float(screen[i, 1])
            baseline = margin - float(screen[i, 2])
            updated = max(baseline, estimate + target + .015625)
            active[(int(i), rival)] = max(active.get((int(i), rival), baseline), updated)
        if not new and not np.any(needs & source):
            return theta, log, selected
        pairs = sorted(active)
        i = torch.tensor([a for a, _ in pairs], device=device)
        t = torch.tensor([b for _, b in pairs], device=device)
        rhs = torch.tensor([active[p] for p in pairs], device=device, dtype=torch.float64)
        metric = InputNullReadout(cache, cache.anchors, strength, guard["score_temperature"], axes)
        theta, reason = metric.solve(cache.pair_beta(i, t).double(), cache.z[i].double(), rhs)
        stats["solver"] = reason
    raise AssertionError("The finite input-null iteration did not terminate")


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    plan = freeze()
    previous = study.leases.pinned(gate.OUT)
    fit = gate.freeze()
    orig, early = study.leases.pinned(old.source.OUT), study.leases.pinned(onset.capture.OUT)
    with np.load(orig["archive"], allow_pickle=False) as a, np.load(early["archive"], allow_pickle=False) as b:
        archive = {k: np.concatenate((a[k], b[k])) for k in a.files}
    base = study.freeze()["models"]["fixed_masked"]
    refs = [LOCK, gate.OUT]
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        tracks = {"tracks": orig["tracks"] + early["tracks"]}
        cache = gate.GateGeometry(archive, base, fit, device, tracks)
        if cache.channels.tolist() != previous["support_channels"]:
            raise ValueError("The new solve must keep the first gate solver's support")
        theta, steps, selected = solve(cache, plan)
        cut = cache.planned_changes(theta)
        delta = cut.double() - cache.gate_cut.double()
        result = {"role": ROLE, "gpu": gpu, "trace": steps, "guard_positions_in_nullspace": sorted(selected),
                  "edited_gate_values": int(delta.ne(0).sum()), "edited_gate_rows": int(delta.ne(0).any(1).sum()),
                  "relative_gate_F": float(delta.norm() / cache.gate_weight.double().norm()),
                  "eligible_for_cold": steps[-1]["guard_misses"] == steps[-1]["source_misses"] == 0}
        if result["eligible_for_cold"]:
            changed = cache.gate_weight.clone()
            changed[cache.channels] = cut
            result["model"] = gate.prior.export(base, cache.gate_key, changed.cpu(), (WORK / ROLE).resolve())
            coefficients = WORK / "input_null_coefficients.npz"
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
