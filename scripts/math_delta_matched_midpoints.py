"""Equalize squared movement using only exact BF16 ties of the uniform midpoint."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation_report import bootstrap
from scripts import math_delta_path_fold as fold
from scripts import math_delta_path_protocol as experiment
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

NAME = "matched-half-ties"
WORK = experiment.WORK / NAME
TARGET = experiment.ARTIFACTS / NAME
LOCK = REPORTS / "math_delta_matched_midpoints_lock.json"
SCORES = REPORTS / "math_delta_matched_midpoints_scores.json"
SEED = 2026121905


def freeze():
    baseline = experiment.receipt("directional")
    verify(baseline, experiment.checked_run("holdout", "directional")["checkpoint_sha256"])
    result = {"construction_lock_sha256": sha(experiment.LOCK), "directional_sha256": sha(baseline),
              "squared_movement": sum(read_json(baseline)["actual_squared_displacement"]), "tolerance": 0.005,
              "continuous_alpha": 0.5, "seed": SEED,
              "teachers": {r: sha(experiment.receipt(r)) for r in ("code", "math31")},
              "choice": "Use one global fixed-seed probability on exact equal-error midpoint ties.",
              "assessment": "Previously fixed 64 arithmetic and 24 MBPP cases run only after export.",
              "source_sha256": sha(Path(__file__))}
    if LOCK.exists() and read_json(LOCK) != result:
        raise ValueError("the midpoint control changed after registration")
    if not LOCK.exists():
        write_json(LOCK, result)
    return result


def tie_bounds(original, teacher):
    point = original.float()
    target = torch.lerp(point, teacher.float(), 0.5)
    even = target.bfloat16()
    diff = target - even.float()
    adjacent = torch.nextafter(even, torch.where(diff > 0, float("inf"), -float("inf")).bfloat16())
    tie = (diff != 0) & (diff == adjacent.float() - target)
    nearer = (even.float() - point).abs() <= (adjacent.float() - point).abs()
    low = torch.where(tie & ~nearer, adjacent, even)
    high = torch.where(tie & nearer, adjacent, even)
    return point, target, even, low, high, tie


def movement(weight, point):
    return (weight.float() - point).square().sum(dtype=torch.float64)


@torch.inference_mode()
def export(frozen, device):
    sources = []
    for role in ("code", "math31"):
        receipt = experiment.receipt(role)
        verify(receipt, frozen["teachers"][role])
        model = Weights(receipt.parent)
        for name, digest in model.source["weights"].items():
            verify(model.path / name, digest)
        sources.append(model)
    anchor, math = sources
    groups = fold.task_groups()
    bounds = torch.zeros(4, dtype=torch.float64, device=device)
    actual = torch.zeros(8, dtype=torch.float64, device=device)
    flipped = torch.zeros((), dtype=torch.int64, device=device)
    WORK.mkdir(parents=True, exist_ok=True)
    TARGET.mkdir(parents=True, exist_ok=True)
    if (TARGET / "fusion.json").exists():
        raise FileExistsError(TARGET / "fusion.json")
    rng = torch.Generator(device=device).manual_seed(SEED)
    record = {"method": NAME, "lock_sha256": sha(experiment.LOCK), "midpoint_lock_sha256": sha(LOCK),
              "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    with ExitStack() as files:
        handles = [{s: files.enter_context(safe_open(w.path / s, framework="pt", device="cpu"))
                    for s in sorted(set(w.mapping.values()))} for w in sources]
        for key in groups:
            a, b = [h[w.mapping[key]].get_tensor(key).to(device) for h, w in zip(handles, sources, strict=True)]
            point, _, even, low, high, tie = tie_bounds(a, b)
            bounds += torch.stack((movement(low, point), movement(high, point), movement(even, point), tie.sum()))
        lower, upper, even_energy, ties = bounds.tolist()
        probability = (frozen["squared_movement"] - lower) / (upper - lower)
        if not 0 <= probability <= 1:
            raise ValueError(f"target movement outside exact midpoint range [{lower}, {upper}]")
        print("tie bounds", lower, upper, even_energy, probability, flush=True)
        for filename, stored in handles[0].items():
            weights = {}
            keys = stored.keys()
            for key in keys:
                original = stored.get_tensor(key)
                if key not in groups:
                    weights[key] = original
                    continue
                donor = handles[1][math.mapping[key]].get_tensor(key).to(device)
                point, target, even, low, high, tie = tie_bounds(original.to(device), donor)
                choose_high = torch.rand(even.shape, device=device, generator=rng) < probability
                new = torch.where(choose_high, high, low)
                if not torch.equal((new.float() - target).abs(), (even.float() - target).abs()):
                    raise ValueError(f"rounding error changed at {key}")
                flipped += (tie & (new != even)).sum()
                actual[groups[key]] += movement(new, point)
                weights[key] = new.cpu()
            path, _ = _serialize(TARGET, filename, weights, record)
            with safe_open(path, framework="pt", device="cpu") as check:
                if any(not torch.equal(w, check.get_tensor(k)) for k, w in weights.items()):
                    raise ValueError(f"physical export differs from the midpoint solve in {filename}")
            print("wrote", path, flush=True)
    energy = actual.tolist()
    relative = sum(energy) / frozen["squared_movement"] - 1
    if abs(relative) > frozen["tolerance"] or record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError(f"dose or parameter gate failed, relative energy difference {relative}")
    record.update(matched_actual_relative_difference=relative, actual_squared_displacement=energy,
                  minimum=lower, maximum=upper, nearest_even=even_energy, exact_ties=int(ties),
                  changed_from_nearest_even_ties=int(flipped), probability_toward_math=probability)
    finalize(NAME, anchor, TARGET, {"results": str(WORK)}, record)


@torch.inference_mode()
def run(device):
    manifest = TARGET / "fusion.json"
    m = read_json(manifest)
    verify(LOCK, m["midpoint_lock_sha256"])
    for file, digest in (m["shards"] | m["extra_files"]).items():
        verify(TARGET / file, digest)
    torch.cuda.set_device(device)
    model = load_model(TARGET, device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("student parameter count changed after reloading")
    plan, settings, tokenizer = experiment.plan()
    rows, preflight = experiment.counter.generate(model, plan["cohort"]["holdout"], tokenizer, settings)
    write_json(WORK / "holdout.json", {"lock_sha256": sha(LOCK), "checkpoint_sha256": sha(manifest),
                                       "rows": rows, "preflight": preflight, "device": device})


def report():
    new = read_json(WORK / "holdout.json")
    verify(LOCK, new["lock_sha256"])
    verify(TARGET / "fusion.json", new["checkpoint_sha256"])
    names = ("code", "math31", "directional", "uniform", NAME)
    runs = [{r["id"]: r for r in experiment.checked_run("holdout", name)["rows"]} for name in names[:-1]]
    runs.append({r["id"]: r for r in new["rows"]})
    if len(new["rows"]) != 88 or any(set(r) != set(runs[0]) for r in runs):
        raise ValueError("held-out runs differ in item inventory")
    math = sorted(i for i, r in runs[0].items() if r["task"] == "gsm_diag")
    mbpp = sorted(set(runs[0]) - set(math))
    numeric = np.asarray([[r[i]["correct"] for i in math] for r in runs], dtype=float)
    complete = np.asarray([[r[i]["correct"] and r[i]["finish"] != "length" for i in math] for r in runs], dtype=float)
    code = np.asarray([[r[i]["correct"] for i in mbpp] for r in runs], dtype=float)
    result = {"lock_sha256": sha(LOCK), "checkpoint_sha256": new["checkpoint_sha256"], "contrasts": {},
              "counts": {m: dict(zip(names, map(int, val.sum(axis=1)), strict=True))
                         for m, val in (("math_raw", numeric), ("math_completed", complete), ("mbpp_execution", code))}}
    for metric, values in (("math_raw", numeric), ("math_completed", complete)):
        point, draws = bootstrap({metric: values, "mbpp_execution": code}, 10_000, SEED)
        result["contrasts"][metric] = {
            control: {k: paired(v[-1] - v[i], draws[k][-1] - draws[k][i]) for k, v in point.items()}
            for i, control in enumerate(names[:-1])}
    write_json(SCORES, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    torch.set_num_threads(4)
    locked = freeze()
    if args.stage == "export":
        export(locked, args.device)
    elif args.stage == "run":
        run(args.device)
    else:
        report()
