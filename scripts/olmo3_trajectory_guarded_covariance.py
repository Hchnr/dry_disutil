"""Closed-form late down-map with hard vulnerable states and soft full-oracle guards."""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import olmo3_trajectory_nullspace_capture as oracle
from scripts import olmo3_trajectory_nullspace_fit as hard
from scripts.ifeval_run import sha, verify, write_json

old, probe = oracle.previous, oracle.probe
REPORT = probe.BASE.REPORT / "trajectory_guarded_covariance"
WORK = probe.BASE.WORK / "trajectory_guarded_covariance"
LOCK = REPORT / "protocol.json"
STRENGTH = .2
HARD_MARGIN = .125
SCALES = (.65, 1., 1.5, 2.)


def freeze():
    if LOCK.exists():
        record = probe.fit_read(LOCK)
        for f, digest in record["pins"].items():
            verify(f, digest)
        return record
    failure = oracle.REPORT / "construction.json"
    q = probe.fit_read(failure)
    if q["artifact_ready"] or not q.get("decision"):
        raise ValueError("The full-hard dev trial has to conclude before the relaxed objective is frozen")
    paths = (Path(__file__), oracle.LOCK, hard.LOCK, Path(hard.__file__), failure)
    record = {"pins": {str(f): sha(f) for f in paths}, "scales": SCALES, "soft_covariance_ridge": STRENGTH,
              "hard_native_margin": HARD_MARGIN, "relative_dose_cap": hard.RELATIVE_CAP,
              "maximum_dose_match_error": .005, "minimum_exact_witnesses": 2, "minimum_old_guards": 22,
              "objective": "After the old dev-only full activation span consumed most fork directions, preserve "
                           "all baseline top-two gaps <=0.125, every actual EOS state, and all 24 old guards "
                           "as exact input nullspace constraints. Penalize edits in the full remaining oracle's "
                           "unit-row activation span with ridge 0.2, then fit the five fork margins in this metric.",
              "admission": "First frozen scale with at least two complete exact B1 teacher-action oracle paths, "
                           "22 old guard survivors, and a within-dose reverse with fewer surviving paths. The "
                           "0.20 percent cap and replay gate are identical to the preceding exact-nullspace trial. "
                           "No holdout generation before two complete cold, native free exact replays."}
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    write_json(LOCK, record)
    return record


def solve(net, paths, guards):
    device = net.lm_head.weight.device
    hard_rows, soft_rows, h, g, demands, labels = [guards["feature"]], [], [], [], [], []
    native = []
    for row in paths:
        data = row["data"]
        fork, n = row["fork"], row["actions"]
        wanted = torch.zeros(row["positions"], dtype=torch.bool)
        wanted[fork:fork + n] = True
        gap = data["values"][:, 0].float() - data["values"][:, 1].float()
        fragile = gap <= HARD_MARGIN
        fragile[-1] = True
        hard_rows.append(data["activation"][fragile & ~wanted])
        soft_rows.append(data["activation"][~fragile & ~wanted])
        for t in range(fork, fork + n):
            positive = int(data["target"][t])
            logits = data["fork_logits"][t - fork].float()
            rivals = [int(i) for i in data["leaders"][t] if int(i) != positive][:3]
            for rival in rivals:
                margin = float(logits[positive] - logits[rival])
                if margin >= hard.FORK_MARGIN:
                    continue
                state = {k: data[k][t] for k in ("down", "residual")}
                h.append(data["activation"][t])
                g.append(old.contrast(net, state, positive, rival))
                demands.append(hard.FORK_MARGIN - margin)
                native.append(margin)
                labels.append((row["id"], t, positive, rival))
    frozen = torch.cat(hard_rows).to(device=device, dtype=torch.float64)
    approx = torch.cat(soft_rows).to(device=device, dtype=torch.float64)
    H = torch.stack(h).to(device=device, dtype=torch.float64)
    G = torch.stack(g).to(device=device, dtype=torch.float64)
    Q = torch.linalg.qr(frozen.T, mode="reduced").Q.contiguous()
    H0 = H - (H @ Q) @ Q.T
    X = approx - (approx @ Q) @ Q.T
    X /= approx.norm(dim=1, keepdim=True)
    # Woodbury form of the inverse activation metric on the hard complement.
    gram = X @ X.T
    gram.diagonal().add_(STRENGTH)
    Y = H0 - torch.cholesky_solve(X @ H0.T, torch.linalg.cholesky(gram)).T @ X
    input_kernel = H0 @ Y.T
    input_kernel = (input_kernel + input_kernel.T) / 2
    kernel = (G @ G.T) * input_kernel
    scale = kernel.diag().sqrt()
    normalized = kernel / scale[:, None] / scale[None, :]
    normalized.diagonal().add_(hard.RIDGE)
    desired = torch.tensor(demands, device=device, dtype=torch.float64)
    alpha = torch.linalg.solve(normalized, desired / scale) / scale
    edit = G.T @ (alpha[:, None] * Y)
    leak = float((edit @ Q).norm() / edit.norm())
    if leak > 1e-10:
        raise ValueError("The fitted continuous matrix spills through its hard output constraints")
    geometry = {"hard_input_rows": len(frozen), "soft_input_rows": len(approx), "hard_basis_leakage": leak,
                "fork_margins_before": native, "fork_sites": labels,
                "fork_linear_margins": (torch.tensor(native, device=device) + kernel @ alpha).tolist(),
                "retained_metric_fork_fraction": (input_kernel.diag().sqrt() / H.norm(dim=1)).tolist()}
    return edit.float(), geometry


def export(role, weight, parent):
    source = Path(parent["path"])
    dest = WORK / role
    dest.mkdir(exist_ok=True)
    index = probe.fit_read(source / "model.safetensors.index.json")["weight_map"]
    changed = index[old.TARGET]
    for file in source.iterdir():
        if file.is_file() and file.name != changed:
            shutil.copy2(file, dest / file.name)
    with safe_open(source / changed, framework="pt", device="cpu") as shard:
        tensors = {k: (weight.cpu() if k == old.TARGET else shard.get_tensor(k)) for k in shard.keys()}
        pending = dest / (changed + ".pending")
        save_file(tensors, str(pending), metadata={"format": "pt"})
        with safe_open(pending, framework="pt", device="cpu") as result:
            if any(not torch.equal(result.get_tensor(k).view(torch.int16), w.view(torch.int16))
                   for k, w in tensors.items()):
                raise ValueError("The persisted late-down model has different weights")
        pending.replace(dest / changed)
    shards = {file: sha(dest / file) for file in parent["shards"]}
    if any(value != parent["shards"][file] for file, value in shards.items() if file != changed):
        raise ValueError("An unrelated shard changed")
    return {"path": str(dest), "shards": shards}


@torch.inference_mode()
def run(device):
    p = freeze()
    parent = oracle.freeze()["parent"]
    tapes = hard.read_tapes()
    paths, guards = hard.load_data(tapes)
    net = old.load(parent, device)
    edit, geometry = solve(net, paths, guards)
    print("closed-form", geometry, flush=True)
    engine = hard.Tail(net, paths, guards)
    base = engine.weight.clone()
    baseline = engine.run(base, check_baseline=True)
    norm = float(base.float().norm())
    max_scale = .99 * p["relative_dose_cap"] * norm / float(edit.norm())
    info = {"protocol_sha256": sha(LOCK), "tapes": tapes, "geometry": geometry,
            "baseline": baseline, "trials": [], "artifact_ready": False}
    proof = REPORT / "construction.json"
    write_json(proof, info)
    for scale in sorted({min(s, max_scale) for s in p["scales"]}):
        target = (base.float() + scale * edit).bfloat16()
        energy = hard.dose(target, base)
        relative = energy ** .5 / norm
        scores = engine.run(target)
        trial = {"scale": scale, "relative_dose": relative, "fitted_squared_dose": energy, "fitted": scores}
        print("candidate", scale, relative, [q["errors"] for q in scores["cases"]],
              [q["fork_margins"] for q in scores["cases"]], flush=True)
        info["trials"].append(trial)
        if (relative <= p["relative_dose_cap"] and scores["complete"] >= p["minimum_exact_witnesses"]
                and scores["old_guards"] >= p["minimum_old_guards"]):
            reverse, energy_reverse = old.opposite(base.cpu(), edit.cpu(), scale, energy)
            matched = engine.run(reverse.to(device))
            trial.update(reverse=matched, reverse_squared_dose=energy_reverse)
            if matched["complete"] < scores["complete"] and abs(energy_reverse - energy) <= energy * p["maximum_dose_match_error"]:
                info["models"] = {role: export(role, weight, parent)
                                  for role, weight in (("fitted", target), ("reverse", reverse))}
                info["artifact_ready"] = True
                write_json(proof, info)
                return
        write_json(proof, info)
    write_json(proof, info | {"decision": "No within-dose candidate preserved two complete B1 oracle paths."})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "construct"))
    cli.add_argument("--device", default="cuda:0")
    opts = cli.parse_args()
    if opts.action == "freeze":
        freeze()
        print(sha(LOCK))
    else:
        run(opts.device)
