"""Measure aligned numeric and terminal output rows independent of model outcomes."""

from hashlib import sha256
from pathlib import Path
import re

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from scripts import olmo3_short_math_action_transfer as trial
from scripts.ifeval_run import sha, verify, write_json

OUTPUT = trial.REPORT / "readout_geometry.json"
DIGITS = re.compile(r"^[0-9]+$")
ORDINARY = re.compile(r"^(?:Ġ)?[A-Za-z]{2,12}$")


def weight_file(spec):
    root = Path(spec["path"])
    index = root / "model.safetensors.index.json"
    if index.exists():
        leaf = trial.bench.read(index)["weight_map"][trial.HEAD]
        path, digest = root / leaf, spec["shards"][leaf]
    else:
        leaf = "model.safetensors"
        path, digest = root / leaf, spec["files"][leaf]
    verify(path,digest)
    return path,digest


def quantiles(data):
    return torch.quantile(data.float().flatten(),torch.tensor([0.05,0.5,0.95])).tolist()


def coordinate_statistics(values):
    rms = values.square().mean().sqrt()
    energy = values.square().flatten()
    n = len(energy)
    return {"mean": float(values.mean()), "rms": float(rms), "absolute_q50_q95": quantiles(values.abs())[1:],
            "row_norm_q05_q50_q95": quantiles(values.norm(dim=1)),
            "absolute_max_over_rms": float(values.abs().max()/rms),
            "top_1pct_energy_share": float(energy.topk(max(1,n//100)).values.sum()/energy.sum())}


def compare(a,b):
    delta = b-a
    rms = a.norm(dim=1).clamp_min(1e-12)
    angles = torch.nn.functional.cosine_similarity(a,b)
    shape = {"cosine_q05_q50_q95": quantiles(angles),
             "relative_delta_norm_q05_q50_q95": quantiles(delta.norm(dim=1)/rms),
             "delta": coordinate_statistics(delta)}
    if len(delta) >= 8:
        energies = torch.linalg.svdvals(delta).square()
        shape["delta_first_eight_singular_energy_share"] = float(energies[:8].sum()/energies.sum())
        shape["delta_participation_rank"] = float(energies.sum().square()/energies.square().sum())
    return shape


def main():
    torch.set_num_threads(4)
    plan = trial.freeze()
    paths = {role: weight_file(spec) for role,spec in plan["models"].items()}
    tokenizers = {role: Tokenizer.from_file(str(Path(spec["path"])/"tokenizer.json"))
                  for role,spec in plan["models"].items()}
    common = []
    for token,index in tokenizers["student"].get_vocab().items():
        if all(tok.id_to_token(index) == token for tok in tokenizers.values()):
            common.append((index,token))
    ordinary = sorted((i for i,t in common if ORDINARY.fullmatch(t)),
                      key=lambda i:sha256(f"short-math/readout-v1/{i}".encode()).digest())[:256]
    by_group = {"ordinary_reference": sorted(ordinary),"digits": sorted(i for i,t in common if DIGITS.fullmatch(t)),
                "number_punctuation": sorted(i for i,t in common if t in ("Ġ=","=","+","-","/",".",",","Ġ$","*","Ġ+")),
                **{f"native_stop_{i}":[i] for i in plan["stops"]}}
    matrices = {}
    for role,(path,_) in paths.items():
        with safe_open(path,framework="pt",device="cpu") as model:
            rows = model.get_slice(trial.HEAD)
            matrices[role] = {group:torch.cat([rows[i:i+1,:] for i in ids]).float() for group,ids in by_group.items()}
    result = {"protocol_sha256": sha(trial.LOCK), "implementation_sha256": sha(Path(__file__)),
              "checkpoint_files": {role:{"path":str(p),"sha256":d} for role,(p,d) in paths.items()},
              "groups": {}}
    for group,ids in by_group.items():
        result["groups"][group] = {"rows": ids,
            "raw": {role:coordinate_statistics(rows[group]) for role,rows in matrices.items()},
            "think_to_math31": compare(matrices["think"][group],matrices["math31"][group]),
            "student_to_math31": compare(matrices["student"][group],matrices["math31"][group])}
        print(group,len(ids),result["groups"][group]["think_to_math31"]["relative_delta_norm_q05_q50_q95"],flush=True)
    for group in by_group:
        teacher_delta = matrices["math31"][group]-matrices["think"][group]
        student_delta = matrices["student"][group]-matrices["think"][group]
        delta_norm_sq = teacher_delta.square().sum(dim=1).clamp_min(1e-12)
        coefficient = (student_delta*teacher_delta).sum(dim=1)/delta_norm_sq
        residual = student_delta-coefficient[:,None]*teacher_delta
        result["groups"][group]["student_on_official_teacher_delta"] = {
            "coefficient_q05_q50_q95": quantiles(coefficient),
            "off_axis_q05_q50_q95_relative_to_teacher_delta": quantiles(residual.norm(dim=1)/delta_norm_sq.sqrt())}
    shape = {}
    for group in ("ordinary_reference", "digits"):
        delta = matrices["math31"][group]-matrices["think"][group]
        samples = []
        for seed in range(10):
            generator = torch.Generator().manual_seed(6170+seed)
            ids = torch.randperm(len(delta),generator=generator)[:256]
            energy = torch.linalg.svdvals(delta[ids]).square()
            samples.append(float(energy[:8].sum()/energy.sum()))
        shape[group] = samples
    result["equal_size_256_delta_top8_energy"] = shape
    for role in ("student", "math31", "think"):
        native = trial.path_for("support",role,0)
        rows = trial.bench.read(native)["rows"]
        result.setdefault("native_support_observation",{})[role] = {
            "score_file_sha256": sha(native), "n": len(rows), "strict": sum(row["strict"] for row in rows),
            "numeric_correct": sum(row["correct"] for row in rows), "terminal_count": sum(
                row["terminal"] is not None for row in rows), "continuation_q05_q50_q95": quantiles(torch.tensor([
                len(row["tokens"])+(row["terminal"] is not None) for row in rows])),
            "mean_continuation_tokens": sum(len(row["tokens"])+(row["terminal"] is not None) for row in rows)/len(rows)}
    write_json(OUTPUT,result)


if __name__ == "__main__":
    main()
