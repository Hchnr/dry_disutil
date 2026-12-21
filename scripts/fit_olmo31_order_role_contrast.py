"""Write a static rank-one order decision using paired source representations."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.optimize import minimize
from torch.nn.functional import linear

from scripts import audit_olmo31_order_role_source as probe
from scripts import fit_olmo31_sorting_gate_transport as gate
from scripts.ifeval_run import sha, verify, write_json

design, study, REPORT, WORK = probe.design, probe.study, probe.REPORT, probe.WORK
LOCK = REPORT / "map_protocol.json"
ARMS = ("shared_teacher_role", "student_role")
MATRICES = ("inner", "skip", "down", "head")


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    paths = [REPORT / f"{role}_source.json" for role in design.MODELS]
    refs = (Path(__file__), Path(gate.prior.__file__), design.LOCK, study.LOCK, gate.old.source.OUT, *paths)
    plan = {"pins": {str(p): sha(p) for p in refs}, "guard_samples": 192, "ridge_fraction": .02,
            "target_margin": .25, "relative_F_cap": .025, "doses": [.5, 1., 1.5, 2.],
            "scope": "Labeled role calibration. Every native source model prefers traversal order, including "
                     "for original-order instructions. Teacher role differences (or student differences) "
                     "provide an input subspace outside the scan, paraphrase, and archived neutral spans."}
    write_json(LOCK, plan)
    return plan


def contrast_axis(index, comparisons, nuisance, fraction):
    """Fit a scalar index activity in a contrast span and protected nullspace."""
    _, sigma, right = torch.linalg.svd(nuisance, full_matrices=False)
    protect = right[sigma > sigma[0] * 1e-9]
    directions = comparisons - (comparisons @ protect.T) @ protect
    _, spectrum, right = torch.linalg.svd(directions, full_matrices=False)
    active = right[spectrum > spectrum[0] * 1e-8]
    z = index @ active.T
    gram = z @ z.T
    ridge = fraction * gram.diag().mean()
    eye = torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
    ones = torch.ones(len(gram), device=gram.device, dtype=gram.dtype)
    coeff = torch.linalg.solve(gram + ridge * eye, ones)
    axis = (z.T @ coeff) @ active
    return axis, len(protect), len(active), float(directions.square().sum() / comparisons.square().sum())


def positive_min_norm(gradient, rhs):
    length = gradient.norm(dim=1)
    if torch.any(length < 1e-10):
        raise ValueError("Registered source constraint has no usable first-order sensitivity")
    unorm = gradient / length[:, None]
    gram, target = (unorm @ unorm.T).cpu().numpy(), (rhs / length).cpu().numpy()

    def objective(alpha):
        result = gram @ alpha
        return float(alpha @ (.5 * result - target)), result - target

    sol = minimize(objective, np.zeros(len(target)), jac=True, method="L-BFGS-B",
                   bounds=[(0., None)] * len(target), options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 700})
    weights = torch.as_tensor(np.maximum(sol.x, 0), device=gradient.device)
    return weights @ unorm, str(sol.message)


def open_arrays(receipt, device):
    with np.load(receipt["states"], allow_pickle=False) as data:
        return {k: torch.from_numpy(data[k]).to(device).view(torch.bfloat16) for k in MATRICES}


def guard_bank(plan, device):
    archive = study.leases.pinned(gate.old.source.OUT)
    with np.load(archive["archive"], allow_pickle=False) as data:
        pool = np.flatnonzero(~data["source_change"])
        every = pool[np.linspace(0, len(pool) - 1, plan["guard_samples"], dtype=np.int64)]
        fields = {"inner": "swiglu", "skip": "skip", "down": "down", "head": "head"}
        guard = {k: torch.from_numpy(data[v][every]).to(device).view(torch.bfloat16) for k, v in fields.items()}
        greedy = torch.from_numpy(data["native"][every]).to(device)
    return guard, greedy


def source_groups(rows):
    key = {(q["family"], q["style"], q["mode"]): i for i, q in enumerate(rows)}
    names = sorted({q["family"] for q in rows})
    return tuple([key[(name, style, mode)] for name in names for style in (0, 1)] for mode in ("index", "scan"))


class Geometry:
    def __init__(self, spec, device):
        path = Path(spec["path"]) / "model.safetensors"
        verify(path, spec["weights_sha256"])
        settings = study.READ(Path(spec["path"]) / "config.json")
        layer = settings["num_hidden_layers"] - 1
        self.name = f"model.layers.{layer}.mlp.down_proj.weight"
        self.eps = settings["rms_norm_eps"]
        with safe_open(path, framework="pt", device="cpu") as data:
            self.weight = data.get_tensor(self.name).to(device)
            self.readout = data.get_tensor("lm_head.weight").to(device)
            self.gain1 = data.get_tensor(f"model.layers.{layer}.post_feedforward_layernorm.weight").to(device).float()
            self.gain2 = data.get_tensor("model.norm.weight").to(device).float()

    def norm(self, states, pre):
        x = states["skip"] + gate.down.bf16_rms(pre, self.gain1, self.eps)
        return gate.down.bf16_rms(x, self.gain2, self.eps)

    def gradients(self, states, i, want, rivals):
        down = states["down"][i]
        tail = (states["skip"][i] + gate.down.bf16_rms(down, self.gain1, self.eps)).float()
        direction = self.readout[want].float() - self.readout[rivals].float()
        pre_tail = gate.down.pullback(tail, direction, self.gain2, self.eps)
        return gate.down.pullback(down.float(), pre_tail, self.gain1, self.eps).double()

    def infer(self, states, weight):
        reference = linear(states["inner"], self.weight).float()
        local = linear(states["inner"], weight).float() - reference
        edited = (states["down"].float() + local).to(torch.bfloat16)
        delta = self.norm(states, edited).float() - self.norm(states, states["down"]).float()
        rebased = (states["head"].float() + delta).to(torch.bfloat16)
        return linear(rebased, self.readout).float()


def quantized_trials(geometry, source, guard, old_greedy, captured, index, scan, axis, plan):
    base = geometry.infer(captured, geometry.weight)
    expected = torch.tensor([q["native"] for q in source], device=base.device)
    neutral = geometry.infer(guard, geometry.weight).argmax(1)
    if not torch.equal(base.argmax(1), expected) or not torch.equal(neutral, old_greedy):
        raise ValueError("The reconstructed zero edit does not reproduce native source and guard winners")
    requests = [(i, source[i]["choice_ids"][0], token) for i in index
                for token in source[i]["top_ids"][:4] if token != source[i]["choice_ids"][0]]
    i, want, alt = [torch.tensor(part, device=base.device) for part in zip(*requests, strict=True)]
    strength = captured["inner"].double() @ axis
    grad = geometry.gradients(captured, i, want, alt) * strength[i, None]
    rhs = (plan["target_margin"] + base[i, alt] - base[i, want]).double()
    output, status = positive_min_norm(grad, rhs)
    correction = (output[:, None] * axis[None]).float()
    norm = geometry.weight.float().norm()
    labels = torch.tensor([q["choice_ids"][int(q["mode"] == "scan")] for q in source], device=base.device)
    winner, observations = None, []
    for dose in plan["doses"]:
        candidate = (geometry.weight.float() + dose * correction).to(torch.bfloat16)
        share = float((candidate.float() - geometry.weight.float()).norm() / norm)
        if share > plan["relative_F_cap"]:
            observations.append({"dose": dose, "relative_F": share, "within_budget": False})
            continue
        logits = geometry.infer(captured, candidate)
        guesses = logits.argmax(1)
        guard_result = geometry.infer(guard, candidate).argmax(1)
        stats = {"dose": dose, "relative_F": share, "within_budget": True,
                 "new_index_winners": int((guesses[index] == labels[index]).sum()),
                 "scan_winners_preserved": int((guesses[scan] == labels[scan]).sum()),
                 "neutral_winners_preserved": int((guard_result == neutral).sum()),
                 "min_index_top4_margin": float((logits[i, want] - logits[i, alt]).min())}
        observations.append(stats)
        if stats["new_index_winners"] and stats["scan_winners_preserved"] == len(scan) and (
            stats["neutral_winners_preserved"] == len(guard["inner"])
        ):
            score = (stats["new_index_winners"], -share)
            if winner is None or score > winner[0]:
                winner = score, candidate.cpu(), stats
    return observations, winner, status, output


@torch.inference_mode()
def run(arm, gpu):
    plan = freeze()
    target = REPORT / f"{arm}_candidate.json"
    if target.exists():
        return study.leases.pinned(target)
    source = {r: study.leases.pinned(REPORT / f"{r}_source.json") for r in design.MODELS}
    base = source["fixed_masked"]
    if any([q["id"] for q in x["rows"]] != [q["id"] for q in base["rows"]] for x in source.values()):
        raise ValueError("The source context differs across teacher captures")
    spec = study.freeze()["models"]["fixed_masked"]
    refs = [LOCK]
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        captured = open_arrays(base, device)
        guards, old_greedy = guard_bank(plan, device)
        index, scan = source_groups(base["rows"])
        z = captured["inner"].double()
        if arm == "shared_teacher_role":
            teachers = [open_arrays(source[r], device)["inner"].double() for r in design.MODELS[1:]]
            contrasts = sum(t[index] - t[scan] for t in teachers) * .5
        else:
            contrasts = z[index] - z[scan]
        nuisance = torch.cat((z[scan], z[index[::2]] - z[index[1::2]], guards["inner"].double()))
        axis, null_rank, donor_rank, retained = contrast_axis(z[index], contrasts, nuisance, plan["ridge_fraction"])
        strengths = z @ axis
        result = {"role": arm, "gpu": gpu, "physical_arms": [], "null_rank": null_rank, "contrast_rank": donor_rank,
                  "contrast_energy_after_projection": retained, "index_axis_min": float(strengths[index].min()),
                  "index_axis_mean": float(strengths[index].mean()), "axis_l2": float(axis.norm()),
                  "scan_axis_abs_max": float(strengths[scan].abs().max()),
                  "guard_axis_abs_max": float((guards["inner"].double() @ axis).abs().max())}
        if strengths[index].min() > .10:
            geometry = Geometry(spec, device)
            trials, winner, status, output = quantized_trials(
                geometry, base["rows"], guards, old_greedy, captured, index, scan, axis, plan
            )
            result |= {"physical_arms": trials, "solver_status": status}
            if winner is not None:
                result["selected"] = winner[2]
                result["model"] = gate.prior.export(spec, geometry.name, winner[1], (WORK / arm).resolve())
                axisfile = WORK / f"{arm}_axes.npz"
                np.savez(axisfile, read_axis=axis.cpu().numpy(), output_axis=output.cpu().numpy())
                refs.append(axisfile)
    result["cold_eligible"] = "model" in result
    result["pins"] = {str(p): sha(p) for p in refs}
    write_json(target, result)
    print({k: v for k, v in result.items() if k not in ("pins", "model")}, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("freeze", *ARMS))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.arm == "freeze":
        freeze()
    else:
        run(args.arm, args.gpu)
