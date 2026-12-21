"""Add exact hard constraints at independent train-source program onsets."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from scripts import capture_olmo31_sorting_onset_guard as capture
from scripts.ifeval_run import sha, verify, write_json


old, study = capture.earlier, capture.study
REPORT, WORK = capture.REPORT, capture.WORK
LOCK = REPORT / "fit_protocol.json"
OUT = REPORT / "candidate.json"
ROLE = "ffn_explicit_onset_guard"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    previous = old.previous.freeze()
    paths = (Path(__file__), capture.LOCK, capture.OUT, old.OUT, old.source.OUT, old.previous.LOCK)
    plan = {"pins": {str(p): sha(p) for p in paths}, "settings": previous | {"updates": 25, "add_per_round": 48},
            "scope": "The same analytic margin constraints, 18 directions and protected empirical penalty. "
                     "Add hard argmax constraints for recorded ordinary author-train program onsets. "
                     "Resume no data fitting on any test or previously evaluated code trace."}
    write_json(LOCK, plan)
    return plan


def export(base, tensor, retained):
    original = Path(base["path"]) / "model.safetensors"
    verify(original, base["weights_sha256"])
    dest = WORK / ROLE
    if not dest.exists():
        with TemporaryDirectory(dir=WORK, prefix="onset-") as staging:
            temp = Path(staging) / "model"
            temp.mkdir()
            with safe_open(original, framework="pt", device="cpu") as src:
                weights = {k: src.get_tensor(k) for k in src.keys()}
                weights[tensor] = retained
                save_file(weights, temp / original.name, metadata=src.metadata())
            del weights
            for file in original.parent.iterdir():
                if file.is_file() and file.suffix not in (".safetensors", ".bin"):
                    shutil.copy2(file, temp / file.name)
            temp.rename(dest)
    output = dest / original.name
    count = 0
    with safe_open(original, framework="pt", device="cpu") as src, safe_open(output, framework="pt", device="cpu") as dst:
        if src.keys() != dst.keys() or src.metadata() != dst.metadata():
            raise ValueError("The physical tensor inventory changed")
        for k in src.keys():
            expect = retained if k == tensor else src.get_tensor(k)
            v = dst.get_tensor(k)
            if v.dtype != expect.dtype or not torch.equal(v.view(torch.uint8), expect.view(torch.uint8)):
                raise ValueError(f"Committed tensor differs: {k}")
            count += v.numel()
    if count != study.PARAMS:
        raise ValueError("Physical parameter total changed")
    return {"path": str(dest), "parameters": count, "weights_sha256": sha(output),
            "tokenizer_sha256": sha(dest / "tokenizer.json"), "config_sha256": sha(dest / "config.json"),
            "altered_tensors": [tensor]}


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    plan = freeze()
    old_fit = study.leases.pinned(old.OUT)
    base = study.freeze()["models"]["fixed_masked"]
    original = study.leases.pinned(old.source.OUT)
    new = study.leases.pinned(capture.OUT)
    refs = [LOCK, capture.OUT, old.OUT, old.source.OUT]
    with np.load(original["archive"], allow_pickle=False) as a, np.load(new["archive"], allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError("Onset capture fields differ from the original physical representations")
        combined = {key: np.concatenate((a[key], b[key])) for key in a.files}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        cache = old.previous.CacheGeometry(combined, base, plan["settings"], device)
        receipt = {"tracks": original["tracks"] + new["tracks"]}
        guard = old.protocol.freeze()["protection"]
        records = old.anchors(cache, receipt, guard)
        metric = old.ReadoutMetric(cache, records, old_fit["selected_strength"], guard["score_temperature"])
        theta, trace = old.solve(cache, plan["settings"], metric)
        changed = cache.planned_changes(theta)
        native = old.previous.screen(cache, theta)
        extra = native[original["positions"]:]
        delta = changed.double() - cache.weight.double()
        proof = {"gpu": gpu, "trace": trace, "source_constraints": int(cache.source.sum()),
                 "old_positions": original["positions"], "new_onset_positions": new["positions"],
                 "new_onset_exact_best": int(extra[:,3].sum()), "restricted_output_rank": int(cache.basis.shape[1]),
                 "matrix": cache.ffn, "actual_relative_delta": float(delta.norm() / cache.weight.double().norm()),
                 "changed_coordinates": int((changed != cache.weight).sum()),
                 "eligible_for_cold": trace[-1]["source_misses"] == 0}
        if proof["eligible_for_cold"]:
            proof["model"] = export(base, cache.ffn, changed.cpu())
            private = WORK / "coefficients.npz"
            np.savez(private, basis=cache.basis.cpu().numpy(), coefficient=theta.cpu().numpy(), observed=native)
            refs.append(private)
    proof["pins"] = {str(p): sha(p) for p in refs}
    write_json(OUT, proof)
    print("hard onset write", proof["eligible_for_cold"], proof["new_onset_exact_best"], "/", proof["new_onset_positions"],
          proof["actual_relative_delta"], flush=True)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args().gpu)
