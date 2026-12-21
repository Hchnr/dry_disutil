"""Fit native sorting margins with protection in the FFN activation metric."""

import argparse
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import fit_olmo31_sorting_onset_guard as onset
from scripts.ifeval_run import sha, verify, write_json

old, study = onset.old, onset.study
REPORT, WORK = onset.REPORT / "activation_metric", onset.WORK / "activation_metric"
LOCK = REPORT / "fit_protocol.json"
ARMS = ("margin_weighted", "uniform")


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    refs = (Path(__file__), onset.LOCK, onset.capture.OUT, old.source.OUT, old.OUT, onset.OUT)
    plan = {"pins": {str(p): sha(p) for p in refs}, "arms": ARMS, "covariance_trace": 8.0,
            "margin_floor": .25, "partition": "48 prior author-train program onsets",
            "solver": onset.freeze()["settings"],
            "scope": "No new model forward for construction. Add an uncentered down-input covariance penalty "
                     "to the previous protected readout metric. Compare uniform and inverse-squared native "
                     "first-to-second margin weights at the same covariance trace. The prior 28 source "
                     "decisions, hard guards, and rank-18 output span are unchanged."}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


class ActivationWhitener:
    """Apply the inverse square root of I plus an empirical input covariance."""

    def __init__(self, activations, priorities, trace):
        weights = torch.sqrt(priorities.double())
        design = activations.double() * weights[:, None]
        design *= trace**.5 / design.norm()
        eigenvalues, vectors = torch.linalg.eigh(design @ design.T)
        keep = eigenvalues > eigenvalues[-1] * 1e-12
        values = eigenvalues[keep]
        self.axes = (vectors[:, keep].T @ design) / values.sqrt()[:, None]
        self.shrinkage = torch.rsqrt(1 + values) - 1
        self.spectrum = values

    def transform(self, features):
        return features + ((features @ self.axes.T) * self.shrinkage) @ self.axes


class ActivationReadoutMetric(old.ReadoutMetric):
    def __init__(self, cache, records, strength, temperature, whiten):
        self.device = cache.device
        self.whiten = whiten
        index = torch.tensor([i for i, _, _ in records], device=self.device)
        rivals = torch.tensor([t for _, t, _ in records], device=self.device)
        gaps = torch.tensor([g for _, _, g in records], device=self.device, dtype=torch.float64)
        self.native_z = cache.z[index].double()
        self.z = whiten.transform(self.native_z)
        gradient = cache.pair_beta(index, rivals).double()
        p = torch.sigmoid(-gaps / temperature)
        gradient *= (.05 + .95 * 4 * p * (1 - p)).sqrt()[:, None]
        leverage = gradient.square().sum(1) * self.native_z.square().sum(1)
        self.c = gradient * (strength / leverage.mean()).sqrt()
        gram = self.gram(self.c, self.z, self.c, self.z)
        self.cholesky = torch.linalg.cholesky(gram + torch.eye(len(records), device=self.device, dtype=gram.dtype))
        self.strength = strength

    def solve(self, c, z, rhs):
        solved, status = super().solve(c, self.whiten.transform(z), rhs)
        return self.whiten.transform(solved.double()).float(), status

    def protected_rms(self, theta):
        delta = (self.native_z @ theta.double().T * self.c).sum(1)
        return float(delta.square().mean().sqrt())


def export(base, key, matrix, arm):
    original = Path(base["path"]) / "model.safetensors"
    verify(original, base["weights_sha256"])
    output = WORK / arm
    if not output.exists():
        with TemporaryDirectory(dir=WORK) as staging:
            temp = Path(staging) / "model"
            temp.mkdir()
            with safe_open(original, framework="pt", device="cpu") as src:
                weights = {k: src.get_tensor(k) for k in src.keys()}
                weights[key] = matrix
                save_file(weights, temp / original.name, metadata=src.metadata())
            del weights
            for path in original.parent.iterdir():
                if path.is_file() and path.suffix not in (".safetensors", ".bin"):
                    copy2(path, temp / path.name)
            temp.rename(output)
    saved = output / original.name
    with safe_open(original, framework="pt", device="cpu") as src, safe_open(saved, framework="pt", device="cpu") as dst:
        if src.keys() != dst.keys() or src.metadata() != dst.metadata():
            raise ValueError("Physical tensor keys or safetensors metadata changed")
        count = 0
        for name in src.keys():
            actual = dst.get_tensor(name)
            expected = matrix if name == key else src.get_tensor(name)
            if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                raise ValueError(f"Unexpected changes in {name}")
            count += actual.numel()
        if count != study.PARAMS:
            raise ValueError("Activation metric altered the parameter budget")
    return {"path": str(output), "parameters": count, "weights_sha256": sha(saved),
            "tokenizer_sha256": sha(output / "tokenizer.json"), "config_sha256": sha(output / "config.json"),
            "altered_tensors": [key]}


@torch.inference_mode()
def run(arm, gpu):
    result_file = REPORT / f"{arm}.json"
    if result_file.exists():
        return study.leases.pinned(result_file)
    plan = freeze()
    base = study.freeze()["models"]["fixed_masked"]
    early = study.leases.pinned(onset.capture.OUT)
    original = study.leases.pinned(old.source.OUT)
    with np.load(original["archive"], allow_pickle=False) as a, np.load(early["archive"], allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError("Protection caches have incompatible fields")
        combined = {key: np.concatenate((a[key], b[key])) for key in a.files}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        cache = old.previous.CacheGeometry(combined, base, plan["solver"], device)
        start = original["positions"]
        training_onset = cache.z[start:].double()
        gaps = (cache.top_score[start:, 0] - cache.top_score[start:, 1]).double()
        if len(gaps) != early["positions"] or torch.any(gaps < 0):
            raise ValueError("Expected the recorded, ordered native competition at each onset")
        priorities = gaps.clamp_min(plan["margin_floor"]).pow(-2) if arm == "margin_weighted" else gaps.new_ones(gaps.shape)
        whiten = ActivationWhitener(training_onset, priorities, plan["covariance_trace"])
        rules = old.protocol.freeze()["protection"]
        records = old.anchors(cache, {"tracks": original["tracks"] + early["tracks"]}, rules)
        strength = study.leases.pinned(old.OUT)["selected_strength"]
        metric = ActivationReadoutMetric(cache, records, strength, rules["score_temperature"], whiten)
        theta, trace = old.solve(cache, plan["solver"], metric)
        changed = cache.planned_changes(theta)
        native = old.previous.screen(cache, theta)
        delta = changed.double() - cache.weight.double()
        priority = priorities / priorities.sum()
        values = {"gpu": gpu, "arm": arm, "trace": trace, "rank": int(cache.basis.shape[1]),
                  "activation_rank": len(whiten.spectrum), "covariance_trace": float(whiten.spectrum.sum()),
                  "top8_covariance_share": float(whiten.spectrum[-8:].sum() / whiten.spectrum.sum()),
                  "margin_le_025_weight_share": float(priority[gaps <= .25].sum()),
                  "effective_onset_samples": float(priority.square().sum().reciprocal()),
                  "physical_relative_frobenius": float(delta.norm() / cache.weight.double().norm()),
                  "onset_winner_preserved": int(native[start:, 3].sum()), "onset_positions": len(gaps),
                  "admitted": not trace[-1]["source_misses"] and not trace[-1]["guard_misses"]}
        refs = [LOCK]
        if values["admitted"]:
            values["model"] = export(base, cache.ffn, changed.cpu(), arm)
            coeff = WORK / f"{arm}_coefficient.npz"
            np.savez(coeff, basis=cache.basis.cpu().numpy(), theta=theta.cpu().numpy(), native=native)
            refs.append(coeff)
        values["pins"] = {str(p): sha(p) for p in refs}
    write_json(result_file, values)
    print(arm, {key: value for key, value in values.items() if key not in ("trace", "pins")}, flush=True)
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("freeze", *ARMS))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.arm == "freeze":
        freeze()
    else:
        run(args.arm, args.gpu)
