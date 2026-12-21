"""Test a task-arithmetic coefficient fixed by the two update energies."""

import argparse
import json
import math
import subprocess
import sys
import time
from contextlib import chdir
from pathlib import Path

import numpy as np

from drydistill.generation_report import read_scores
from scripts.ifeval_compare import read as read_instructions
from scripts.ifeval_fusion_scores import CODING_ROOT, item_report
from scripts.ifeval_run import (
    DIRECT_CONFIG,
    REPORTS,
    dataset_split,
    report,
    run,
    sha,
    verify,
    write_table,
)

RULE = Path("configs/ifeval_scalar_diag.json")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_scalar_diag")
GENERATION = Path("results/ifeval_fusion/scalar_diag")


def read_json(path):
    return json.loads(path.read_text())


def export(rule, device):
    import torch

    from drydistill.fusion_export import (
        Weights,
        _serialize,
        _weight_delta_norms,
        check_sources,
        finalize,
        groups,
    )

    torch.set_num_threads(4)
    started = time.perf_counter()
    a, b, base = (Weights(Path("data/models") / name) for name in (*rule["donors"], rule["base"]))
    check_sources(a, b, base)
    with torch.inference_mode():
        stats = list(_weight_delta_norms(base, a, b, device).values())
        a2 = math.fsum(x["math_norm"] ** 2 for x in stats)
        b2 = math.fsum(x["code_norm"] ** 2 for x in stats)
        dot = math.fsum(x["math_norm"] * x["code_norm"] * x["cosine"] for x in stats)
        sum2 = a2 + b2 + 2 * dot
        if min(a2, b2, sum2) <= 0:
            raise ValueError("RMS scaling needs two nonzero updates with a nonzero sum")
        scale = math.sqrt((a2 + b2) / (2 * sum2))
        geometry = {
            "code_squared_norm": a2,
            "if_squared_norm": b2,
            "delta_cosine": dot / math.sqrt(a2 * b2),
            "delta_sum_squared_norm": sum2,
            "target_rms_squared_norm": (a2 + b2) / 2,
            "rms_task_arithmetic_scale": scale,
        }
        print("teacher geometry", geometry, flush=True)
        records, directories, energy = {}, {}, {}
        coeff = dict(zip(rule["models"], (scale, 1.0), strict=True))
        for name in rule["models"]:
            folder = ARTIFACTS / name
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "fusion.json").exists():
                raise FileExistsError(folder)
            directories[name] = folder
            energy[name] = torch.zeros((), device=device, dtype=torch.float64)
            records[name] = {
                "method": name,
                "sources": {
                    k: m.provenance() for k, m in zip(("code", "if", "base"), (a, b, base), strict=True)
                },
                "selection_rule_sha256": sha(RULE),
                "settings": {"coefficient": coeff[name], **geometry},
                "sample_tokens": 0,
                "sample_forward_passes": 0,
                "gradient_steps": 0,
                "torch_version": str(torch.__version__),
                "device": str(device),
                "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
                "shards": {},
                "layers": [],
            }
        grouping = list(groups(a))
        for index, (layer, is_ffn, keys) in enumerate(grouping, start=1):
            blocks = {name: {} for name in records}
            for key in keys:
                x, y, ref = [m.tensor(key, device) for m in (a, b, base)]
                w = ref.float()
                delta = (x.float() - w) + (y.float() - w)
                for name in records:
                    merged = (w + coeff[name] * delta).to(ref.dtype)
                    blocks[name][key] = merged
                    energy[name] += (merged.float() - w).square().sum(dtype=torch.float64)
            shard = f"model-{index:05d}-of-{len(grouping):05d}.safetensors"
            for name, record in records.items():
                _serialize(directories[name], shard, blocks[name], record)
            if is_ffn:
                print("completed layer", layer + 1, flush=True)
        for name, record in records.items():
            record["realized_bf16_update_squared_norm"] = float(energy[name])
            record["batch_seconds"] = time.perf_counter() - started
            finalize(name, a, directories[name], {"results": str(REPORTS)}, record)


def radius_curve(rule, device):
    import torch

    from drydistill.fusion_baselines import CHUNK
    from drydistill.fusion_export import Weights, check_sources

    torch.set_num_threads(4)
    code, instruction, base = (
        Weights(Path("data/models") / name) for name in (*rule["donors"], rule["base"])
    )
    check_sources(code, instruction, base)
    rms = read_json(REPORTS / "code-if-rms.json")["settings"]
    scale = rms["coefficient"]
    coefficients = [0.4999, 0.5, 0.5001, 0.55, 0.6, 0.625, 0.65, 2 / 3, scale, 1.0]
    energy = [torch.zeros((), device=device, dtype=torch.float64) for _ in coefficients]
    with torch.inference_mode():
        for key in base.keys:
            first, second, w0 = (m.tensor(key, device).flatten() for m in (code, instruction, base))
            for start in range(0, w0.numel(), CHUNK):
                sl = slice(start, start + CHUNK)
                weight = w0[sl].float()
                delta = (first[sl].float() - weight) + (second[sl].float() - weight)
                for value, accumulator in zip(coefficients, energy, strict=True):
                    updated = (weight + value * delta).to(w0.dtype).float()
                    accumulator += (updated - weight).square().sum(dtype=torch.float64)
    rows = []
    for value, accumulator in zip(coefficients, energy, strict=True):
        theoretical = value**2 * rms["delta_sum_squared_norm"]
        actual = float(accumulator)
        rows.append(
            {
                "coefficient": value,
                "fp32_squared_displacement": theoretical,
                "bf16_squared_displacement": actual,
                "bf16_minus_theoretical_pct": 100 * (actual / theoretical - 1),
                "bf16_minus_target_pct": 100 * (actual / rms["target_rms_squared_norm"] - 1),
            }
        )
    write_table(REPORTS / "ifeval_scalar_bf16_curve.csv", rows)


def generate(rule, device, model, *, rule_path=RULE, artifacts=ARTIFACTS, workspace=GENERATION):
    generation = workspace.resolve()
    (generation / "artifacts/f").mkdir(parents=True, exist_ok=True)
    for name in ("configs", "data"):
        link = generation / name
        if not link.exists():
            link.symlink_to(Path(name).resolve(), target_is_directory=True)
    artifact = artifacts / model
    link = generation / "artifacts/f" / model
    if not link.exists():
        link.symlink_to(artifact, target_is_directory=True)
    if read_json(artifact / "fusion.json")["selection_rule_sha256"] != sha(rule_path):
        raise ValueError(f"unexpected configuration for {model}")
    subprocess.run(
        [sys.executable, "-u", "-m", "drydistill.generation", model, "--mode", "diag", "--device", device],
        check=True,
        cwd=generation,
    )
    cfg = read_json(DIRECT_CONFIG)
    prompts, split = dataset_split(cfg["dataset"])
    run(
        model,
        device,
        prompts,
        split,
        cfg,
        DIRECT_CONFIG,
        workspace / "ifeval",
        artifact=artifact,
    )


def summarize(rule, *, workspace=GENERATION, stem="ifeval_scalar"):
    models = rule["models"]
    mean = rule["baseline"]
    cfg = read_json(DIRECT_CONFIG)
    _, split = dataset_split(cfg["dataset"])
    keys = split["diagnostic"]
    report(split, models, DIRECT_CONFIG, workspace / "ifeval", stem + "_diag")
    new_if = read_instructions(REPORTS / (stem + "_diag_per_item.csv"), keys)
    baseline_if = read_instructions(REPORTS / "ifeval_direct_diag_per_item.csv", keys)[mean]
    with chdir(workspace):
        new, _ = read_scores(Path("results/generation"), models, "diag")
    with chdir(CODING_ROOT):
        old, _ = read_scores(Path("results/generation"), [mean], "diag")
    scores = {key: np.concatenate((old[key], new[key]), axis=0) for key in new}
    scores["ifeval_direct"] = np.array(
        [[x[k]["strict"] for k in keys] for x in [baseline_if, *(new_if[m] for m in models)]],
        dtype=np.float64,
    )
    rng = np.random.default_rng(rule["bootstrap_seed"])
    draws, points, detail = [], [], []
    for task, items in scores.items():
        count = rule["diagnostics"][task]
        if items.shape != (len(models) + 1, count):
            raise ValueError(f"wrong diagnostic scores for {task}")
        ids = rng.integers(count, size=(rule["bootstrap_reps"], count))
        draws.append(100 * items[:, ids].mean(axis=2))
        points.append(100 * items.mean(axis=1))
        for name, score in zip([mean, *models], items, strict=True):
            detail.append({"model": name, "task": task, "correct": int(score.sum()), "items": count})
    points = np.mean(points, axis=0)
    draws = np.mean(draws, axis=0)
    summary = []
    for i, model in enumerate([mean, *models]):
        low, high = np.percentile(draws[i] - draws[0], (2.5, 97.5))
        last_low, last_high = np.percentile(draws[i] - draws[-1], (2.5, 97.5))
        summary.append(
            {
                "model": model,
                "equal_weight": points[i],
                "vs_mean_pp": points[i] - points[0],
                "paired_95_low_pp": low,
                "paired_95_high_pp": high,
                "secondary_control": models[-1],
                "vs_secondary_control_pp": points[i] - points[-1],
                "vs_secondary_95_low_pp": last_low,
                "vs_secondary_95_high_pp": last_high,
            }
        )
    write_table(REPORTS / (stem + "_tasks.csv"), detail)
    write_table(REPORTS / (stem + "_macro.csv"), summary)
    write_table(REPORTS / (stem + "_coding_per_item.csv"), item_report([mean]) + item_report(models, workspace))
    print(summary, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "curve", "run", "report"))
    p.add_argument("model", nargs="?")
    p.add_argument("--device", default="cuda:6")
    args = p.parse_args()
    cfg = read_json(RULE)
    verify("configs/generation.json", cfg["generation_sha256"])
    verify(DIRECT_CONFIG, cfg["ifeval_direct_sha256"])
    if args.action == "export":
        export(cfg, args.device)
    elif args.action == "curve":
        radius_curve(cfg, args.device)
    elif args.action == "report":
        summarize(cfg)
    elif args.model in cfg["models"]:
        generate(cfg, args.device, args.model)
    else:
        p.error("run requires one diagnostic model")


if __name__ == "__main__":
    main()
