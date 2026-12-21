"""Evaluate both immutable lexical arms on the same original row-family masks."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from scripts import eval_qwen05_lexical_residual_partition as experiment
from scripts.ifeval_run import sha, verify


@torch.inference_mode()
def diagnose(gpu):
    p = experiment.base.read(experiment.LOCK)
    saved = experiment.base.read(experiment.ROOT / "construction.json")
    verify(experiment.LOCK, saved["protocol_sha256"])
    before = Path(p["models"]["incumbent_static"]["path"])
    exact, parents, _ = experiment.parent.demux(before)
    original_codes = experiment.rate.code_bins(before)
    ids = np.flatnonzero(~exact)
    truth, _, _ = experiment.labels(original_codes, ids)
    original_teacher = p["models"]["teacher"]
    teacher = Path(original_teacher["path"]) / "model.safetensors"
    verify(teacher, original_teacher["model_sha256"])
    actual_rows = load_file(teacher)[experiment.base.EMBED][~exact]
    frozen = experiment.base.read(Path(p["metric_receipt"]))
    verify(Path(frozen["stats_path"]), frozen["stats_sha256"])
    device = f"cuda:{gpu}"
    result = {}
    with experiment.parent.lease(gpu):
        C = load_file(frozen["stats_path"])["second_moment"].to(device)
        L = torch.linalg.cholesky(.5 * torch.eye(experiment.D, device=device, dtype=torch.float64) + .5 * experiment.D * C / C.trace())
        for role in ("incumbent_static", experiment.CONTROL, experiment.CANDIDATE):
            receipt = p["models"][role] if role == "incumbent_static" else saved["models"][role]
            location = Path(receipt["path"])
            verify(location / "vocabulary.safetensors", receipt["files"]["vocabulary.safetensors"])
            verify(location / "rate_codes.bin", receipt["files"]["rate_codes.bin"])
            physical_codes = experiment.rate.code_bins(location) if role == "incumbent_static" else experiment.decode(location)
            limit = 5 if role == "incumbent_static" else 10
            order = np.concatenate([np.flatnonzero(physical_codes == k) for k in np.unique(physical_codes)])
            inverse = np.argsort(order)
            w = load_file(location / "vocabulary.safetensors")
            E = w["weight"].to(device)
            accum = np.zeros((2, 5), dtype=np.float64)
            for k in range(limit):
                ids_of_group = np.flatnonzero(physical_codes == k)
                width = w[f"coeff{k}"].size(1)
                current_basis = w[f"basis{k // 5}"][:width].to(device)
                for offset in range(0, len(ids_of_group), 4096):
                    ids = ids_of_group[offset:offset+4096]
                    local = torch.from_numpy(truth[ids]).to(device)
                    real = actual_rows[ids].to(device).double()
                    parent = E[torch.from_numpy(parents[ids]).to(device)]
                    scale = w["scales"][inverse[ids]].to(device)
                    coefficients = w[f"coeff{k}"][offset:offset+len(ids)].to(device)
                    reconstructed = torch.addcmul(F.linear(coefficients, current_basis.T), parent, scale[:, None]).double()
                    residual = real - reconstructed
                    for i, mask in enumerate((local, ~local)):
                        accum[i] += [int(mask.sum()), float(real[mask].square().sum()), float(residual[mask].square().sum()),
                                     float((real[mask] @ L).square().sum()), float((residual[mask] @ L).square().sum())]
            result[role] = {name: {"rows": int(x[0]), "teacher_euclidean_energy": x[1], "euclidean_error": x[2],
                                   "teacher_metric_energy": x[3], "metric_error": x[4],
                                   "euclidean_error_fraction": x[2] / x[1], "metric_error_fraction": x[4] / x[3]}
                            for name, x in zip(("lexical_word_start", "remaining_other"), accum, strict=True)}
    out = experiment.ROOT / "static_true_family.json"
    experiment.base.seal(out, {"source_sha256": sha(Path(__file__)), "protocol_sha256": sha(experiment.LOCK),
                               "construction_sha256": sha(experiment.ROOT / "construction.json"), "families": result})
    print("Static lexical matching on identical true word-start rows", sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(6)
    diagnose(args.gpu)
