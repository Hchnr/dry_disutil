"""Fit native code decisions in an empirical protected-readout metric."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import minimize
import torch
from torch.nn.functional import linear

from scripts import olmo31_sorting_readout_metric_protocol as protocol
from scripts.ifeval_run import sha, verify, write_json


previous, source, study = protocol.previous, protocol.source, protocol.study
REPORT, WORK = protocol.REPORT, protocol.WORK
OUT = REPORT / "candidate.json"
ROLE = "ffn_protected_readout"


def anchors(cache, receipt, rules):
    desired, tops = cache.win.cpu().numpy(), cache.top.cpu().numpy()
    gap = (cache.want_score[:, None] - cache.top_score).cpu().numpy()
    records, offset = [], 0
    for track in receipt["tracks"]:
        n = track["positions"]
        if track["label"] == "mbpp":
            for j in np.unique(np.linspace(offset, offset + n - 1, min(n, rules["positions_per_program"]),
                                           dtype=np.int64)):
                components = [(int(k), float(s)) for k, s in zip(tops[j], gap[j], strict=True) if k != desired[j]]
                records.extend((int(j), k, g) for k, g in components[:rules["alternatives"]])
        offset += n
    if offset != len(cache.z) or not records:
        raise ValueError("Protected author-train track offsets are inconsistent")
    return records


class ReadoutMetric:
    """Apply the inverse of I + UᵀU through the small protected Gram matrix."""

    def __init__(self, cache, records, strength, temperature):
        self.device = cache.device
        index = torch.tensor([i for i, _, _ in records], device=self.device)
        rivals = torch.tensor([t for _, t, _ in records], device=self.device)
        gaps = torch.tensor([g for _, _, g in records], device=self.device, dtype=torch.float64)
        self.z = cache.z[index].double()
        c = cache.pair_beta(index, rivals).double()
        p = torch.sigmoid(-gaps / temperature)
        w = (.05 + .95 * 4 * p * (1 - p)).sqrt()
        c *= w[:, None]
        leverage = c.square().sum(1) * self.z.square().sum(1)
        scale = (strength / leverage.mean()).sqrt()
        self.c = c * scale
        core = self.gram(self.c, self.z, self.c, self.z)
        identity = torch.eye(len(records), device=self.device, dtype=core.dtype)
        self.cholesky = torch.linalg.cholesky(core + identity)
        self.strength = strength
        self.mean_leverage = float(leverage.mean())
        self.points = index.cpu().numpy()

    @staticmethod
    def gram(left_out, left_in, right_out, right_in):
        return (left_out @ right_out.T) * (left_in @ right_in.T)

    def solve(self, c, z, rhs):
        cross = self.gram(c, z, self.c, self.z)
        inverse_cross = torch.cholesky_solve(cross.T.contiguous(), self.cholesky)
        normal = self.gram(c, z, c, z) - cross @ inverse_cross
        normal = .5 * (normal + normal.T)
        scale = normal.diag().clamp_min(1.e-12).sqrt()
        q = (rhs / scale).cpu().numpy()
        gram = (normal / scale[:, None] / scale).cpu().numpy()
        result = minimize(lambda a: (float(.5 * a @ gram @ a - q @ a), gram @ a - q),
                          np.zeros(len(q)), jac=True, method="L-BFGS-B",
                          bounds=[(0, None)] * len(q), options={"gtol": 3e-9, "ftol": 1e-12, "maxiter": 1200})
        alpha = torch.from_numpy(np.maximum(result.x, 0)).to(self.device) / scale
        coeff = (c * alpha[:, None]).T @ z
        correction = inverse_cross @ alpha
        coeff -= (self.c * correction[:, None]).T @ self.z
        return coeff.float(), str(result.message)

    def protected_rms(self, theta):
        delta = (self.z @ theta.double().T * self.c).sum(1)
        return float(delta.square().mean().sqrt())


def solve(cache, fit, metric):
    source_change = cache.source.cpu().numpy()
    desired = cache.win.cpu().numpy()
    base = cache.want_score.cpu().numpy()
    required = fit["source_margin"]
    top, scores = cache.top.cpu().numpy(), cache.top_score.cpu().numpy()
    active = {(i, rival): float(other - base[i] + required)
              for i in np.flatnonzero(source_change)
              for rival, other in zip(top[i], scores[i], strict=True) if rival != desired[i]}
    theta = torch.zeros((cache.basis.shape[1], cache.z.shape[1]), device=cache.device)
    trace = []
    for step in range(fit["updates"] + 1):
        observed = previous.screen(cache, theta)
        margin = np.where(source_change, required, np.clip(.5 * observed[:, 2], 0, fit["guard_margin"]))
        gap = margin - observed[:, 1]
        wrong = observed[:, 3] == 0
        result = {"iteration": step, "active": len(active),
                  "source_misses": int((wrong & source_change).sum()),
                  "guard_misses": int((wrong & ~source_change).sum()),
                  "weakest_source_margin": float(observed[source_change, 1].min()),
                  "continuous_delta_F": float(theta.norm()), "weighted_protected_margin_rms": metric.protected_rms(theta)}
        trace.append(result)
        print("readout guard", metric.strength, result, flush=True)
        if step == fit["updates"] or not np.any(wrong):
            return theta, trace
        bad = sorted(np.flatnonzero(wrong | (source_change & (gap > 0))),
                     key=lambda i: (not source_change[i], -gap[i]))[:fit["add_per_round"]]
        pairs = [(i, int(observed[i, 0])) for i in bad]
        dev = cache.device
        idx = torch.tensor([i for i, _ in pairs], device=dev)
        rival = torch.tensor([k for _, k in pairs], device=dev)
        predicted = (cache.pair_beta(idx, rival) * (cache.z[idx].float() @ theta.T)).sum(1).cpu().numpy()
        for j, key in enumerate(pairs):
            i, _ = key
            analytical = float(margin[i] - observed[i, 2])
            corrected = float(predicted[j] + max(gap[i], .018) + .015625)
            active[key] = max(active.get(key, analytical), analytical, corrected)
        pairs = sorted(active)
        idx = torch.tensor([i for i, _ in pairs], device=dev)
        rival = torch.tensor([k for _, k in pairs], device=dev)
        rhs = torch.tensor([active[key] for key in pairs], device=dev, dtype=torch.float64)
        theta, reason = metric.solve(cache.pair_beta(idx, rival).double(), cache.z[idx].double(), rhs)
        trace[-1]["dual"] = reason
    raise AssertionError("The finite correction loop did not terminate")


def diagnostic(cache, weight, rows):
    drift = []
    for idx in torch.tensor(rows, device=cache.device).split(cache.chunk):
        expected = linear(cache.normed[idx], cache.head).float()
        changed = linear(cache.model_h(idx, weight), cache.head).float()
        p = expected.softmax(1)
        movement = changed - expected
        mean = (p * movement).sum(1)
        # The shifted form removes the common logit component and avoids cancellation.
        centered = (movement - mean[:, None]).double()
        kl = torch.log1p((p.double() * torch.expm1(centered)).sum(1))
        drift.append(kl.cpu().numpy())
    values = np.maximum(np.concatenate(drift), 0)
    return {"positions": len(values), "mean_kl": float(values.mean()), "p95_kl": float(np.quantile(values, .95)),
            "max_kl": float(values.max())}


def export(base, tensor, matrix):
    parent = Path(base["path"])
    weight_file = parent / "model.safetensors"
    destination = WORK / ROLE
    if not destination.exists():
        with TemporaryDirectory(dir=WORK, prefix="readout-") as tmp:
            stage = Path(tmp) / "model"
            stage.mkdir()
            with safe_open(weight_file, framework="pt", device="cpu") as old:
                tensors = {k: old.get_tensor(k) for k in old.keys()}
                tensors[tensor] = matrix
                save_file(tensors, stage / weight_file.name, metadata=old.metadata())
            del tensors
            for file in parent.iterdir():
                if file.is_file() and file.suffix not in (".safetensors", ".bin"):
                    shutil.copy2(file, stage / file.name)
            stage.rename(destination)
    output = destination / weight_file.name
    count = 0
    with safe_open(weight_file, framework="pt", device="cpu") as old, safe_open(output, framework="pt", device="cpu") as new:
        if old.keys() != new.keys():
            raise ValueError("Model tensor inventory changed")
        for key in old.keys():
            expected = matrix if key == tensor else old.get_tensor(key)
            actual = new.get_tensor(key)
            if actual.dtype != expected.dtype or not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                raise ValueError(f"Unexpected physical bits in {key}")
            count += actual.numel()
    if count != study.PARAMS:
        raise ValueError("Parameter count changed during native export")
    return {"path": str(destination), "weights_sha256": sha(output), "parameters": count,
            "tokenizer_sha256": sha(destination / "tokenizer.json"), "config_sha256": sha(destination / "config.json"),
            "altered_tensors": [tensor]}


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    plan, locked, fit = study.freeze(), protocol.freeze(), previous.freeze()
    receipt = study.leases.pinned(source.OUT)
    standard = study.leases.pinned(previous.PROOF)
    base = plan["models"]["fixed_masked"]
    refs = [Path(__file__), protocol.LOCK, previous.LOCK, previous.PROOF, source.OUT]
    with np.load(receipt["archive"], allow_pickle=False) as archive, study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        cache = previous.CacheGeometry(archive, base, fit, device)
        records = anchors(cache, receipt, locked["protection"])
        trials = []
        for strength in locked["protection"]["strengths"]:
            metric = ReadoutMetric(cache, records, strength, locked["protection"]["score_temperature"])
            theta, trace = solve(cache, fit, metric)
            trials.append((theta, {"strength": strength, "mean_raw_leverage": metric.mean_leverage,
                                   "fit": trace}))
            if trace[-1]["source_misses"] == trace[-1]["guard_misses"] == 0:
                break
        theta, trial = min(trials, key=lambda item: (item[1]["fit"][-1]["source_misses"],
                                                   item[1]["fit"][-1]["guard_misses"],
                                                   -item[1]["strength"]))
        candidate = cache.planned_changes(theta)
        old_path = Path(standard["model"]["path"]) / "model.safetensors"
        verify(old_path, standard["model"]["weights_sha256"])
        with safe_open(old_path, framework="pt", device="cpu") as model:
            ordinary = model.get_tensor(cache.ffn).to(device)
        protected = np.asarray(sorted({i for i, _, _ in records}))
        other = np.setdiff1d(np.arange(sum(x["positions"] for x in receipt["tracks"] if x["label"] == "mbpp")), protected)
        diagnostic_rows = {"metric": protected, "other_training": other[::3]}
        stats = {label: {"ordinary": diagnostic(cache, ordinary, idx),
                         "protected": diagnostic(cache, candidate, idx)} for label, idx in diagnostic_rows.items()}
        delta = candidate.float() - cache.native_weight
        ratio = delta.double().norm() / cache.native_weight.double().norm()
        record = {"gpu": gpu, "trials": [details for _, details in trials], "selected_strength": trial["strength"],
                  "protected_positions": len(protected), "protected_pairs": len(records), "metric_diagnostic": stats,
                  "matrix": cache.ffn, "bf16_changed": int((candidate != cache.weight).sum()),
                  "physical_relative_frobenius": float(ratio), "eligible_for_cold": trial["fit"][-1]["source_misses"] == 0}
        if record["eligible_for_cold"]:
            record["model"] = export(base, cache.ffn, candidate.cpu())
            trace_path = WORK / "matrix_coefficients.npz"
            np.savez(trace_path, basis=cache.basis.cpu().numpy(), coefficients=theta.cpu().numpy(), pairs=np.asarray(records))
            refs.append(trace_path)
    record["pins"] = {str(p): sha(p) for p in refs}
    write_json(OUT, record)
    print("protected fit", record["selected_strength"], record["physical_relative_frobenius"],
          record["eligible_for_cold"], record["metric_diagnostic"], flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args().gpu)
