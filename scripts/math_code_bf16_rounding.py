"""Test whether exact BF16 tie choices transfer Math without changing the half-step target."""

import argparse
import json
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.bf16_merge_rounding import resolve_half_ties
from drydistill.fusion_export import Weights, _serialize, check_sources, finalize
from drydistill.generation import run as generate
from drydistill.olmo_decode import decoder_layer_rope
from scripts import math_code_axis_merge as parent
from scripts import math_code_revision as pilot
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_code_bf16_rounding.json")
IMPLEMENTATION = Path("src/drydistill/bf16_merge_rounding.py")
LOCK = REPORTS / "math_code_bf16_rounding_lock.json"
AUDIT = REPORTS / "math_code_bf16_rounding_weights.json"
SCORES = REPORTS / "math_code_bf16_rounding_scores.json"
SOURCE_AUDIT = REPORTS / "olmo_math_code_deltas/geometry.json"
BASELINE = parent.ARTIFACTS / "math31-code-task-half"
WORKSPACE = Path("results/ifeval_fusion/math_code_bf16_rounding")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_code_bf16_rounding")
SUMS = ("planned_energy", "move_energy", "rounding_error_energy", "anchor_parallel_energy", "changed_coordinates")
METHODS = ("nearest_even_half", "directional_midpoint", "matched_random_midpoint", "nearest_even_unit_dose")
CHECKS = (
    "tie_coordinates", "directional_flips", "sham_flips", "shared_flips", "baseline_mismatches",
    "axes_with_increased_parallel_magnitude", "coordinate_error_squared_violations",
    "axis_move_energy_violations", "axis_flip_count_violations",
)


def freeze(cfg):
    verify(parent.LOCK, cfg["parent_lock_sha256"])
    verify(parent.SCORES, cfg["parent_scores_sha256"])
    verify(SOURCE_AUDIT, cfg["source_weight_audit_sha256"])
    verify(BASELINE / "fusion.json", cfg["nearest_half_manifest_sha256"])
    parent.freeze(read_json(parent.PLAN))
    frozen = {
        "plan": cfg,
        "plan_sha256": sha(PLAN),
        "script_sha256": sha(Path(__file__)),
        "rounding_source_sha256": sha(IMPLEMENTATION),
        "input_calibration_tokens": 0,
    }
    if LOCK.exists() and read_json(LOCK) != frozen:
        raise ValueError("BF16 rounding experiment changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, frozen)


def measure(anchor_bf16, donor_bf16, base_bf16, reference_bf16, axis, cfg, parent_cfg, generator):
    tensors = (anchor_bf16, donor_bf16, base_bf16, reference_bf16)
    anchor, donor, base, reference = (x if axis == 1 else x.T for x in tensors)
    results = [torch.empty_like(anchor) for _ in range(3)]
    sums = torch.zeros((len(METHODS), len(SUMS)), dtype=torch.float64, device=anchor.device)
    checks = torch.zeros(len(CHECKS), device=anchor.device, dtype=torch.int64)
    for start in range(0, anchor.shape[0], cfg["layout_rows_per_chunk"]):
        rows = slice(start, start + cfg["layout_rows_per_chunk"])
        point, math, zero = (x[rows].float() for x in (anchor, donor, base))
        direction = point - zero
        donor_update = math - zero
        direction_energy = direction.square().sum(dim=1, keepdim=True)
        minimum_energy = zero.square().sum(dim=1, keepdim=True) * (
            parent_cfg["min_anchor_norm_relative_to_base_norm"] ** 2
        )
        reliable = (direction_energy > minimum_energy) & (
            direction.count_nonzero(dim=1)[:, None] >= parent_cfg["min_changed_anchor_coordinates_per_axis"]
        )
        planned = 0.5 * donor_update
        target = point + planned
        even, balanced, sham, ties, chosen, matched = resolve_half_ties(
            point, target, direction, reliable, generator
        )
        full = (point + donor_update).to(torch.bfloat16)
        for storage, value in zip(results, (balanced, sham, full), strict=True):
            storage[rows] = value

        saved_weights = torch.stack([x.float() for x in (even, balanced, sham, full)])
        movement = saved_weights - point
        ideal = torch.stack((planned, planned, planned, donor_update))
        error = (saved_weights - (point + ideal)).square()
        dots = (movement * direction).sum(dim=2, dtype=torch.float64)
        parallel = torch.where(
            reliable.T, dots.square() / direction_energy.double().T.clamp_min(torch.finfo(torch.float64).tiny), 0
        )
        energy_by_axis = movement.square().sum(dim=2, dtype=torch.float64)
        sums += torch.stack((
            ideal.square().sum(dim=(1, 2), dtype=torch.float64),
            energy_by_axis.sum(dim=1),
            error.sum(dim=(1, 2), dtype=torch.float64),
            parallel.sum(dim=1),
            movement.count_nonzero(dim=(1, 2)),
        ), dim=1)
        gate = cfg["geometry_gate"]
        checks += torch.stack((
            ties.sum(),
            chosen.sum(),
            matched.sum(),
            (chosen & matched).sum(),
            (even != reference[rows]).sum(),
            ((dots[1].abs() - dots[0].abs()) > 1e-20).sum(),
            ((error[1:3] - error[0]).abs() > gate["maximum_coordinate_error_squared_difference"]).sum(),
            (
                (energy_by_axis[1] - energy_by_axis[2]).abs() > gate["maximum_per_axis_move_energy_difference_vs_sham"]
            ).sum(),
            (chosen.sum(dim=1) != matched.sum(dim=1)).sum(),
        ))
    results = [x if axis == 1 else x.T for x in results]
    return results, {
        "measurements": {
            method: dict(zip(SUMS, values, strict=True))
            for method, values in zip(METHODS, sums.cpu().tolist(), strict=True)
        },
        "invariants": dict(zip(CHECKS, checks.cpu().tolist(), strict=True)),
    }


def export(cfg, device):
    freeze(cfg)
    parent_cfg = read_json(parent.PLAN)
    sources = {
        role: Weights(pilot.MODELS / value[0]) for role, value in parent_cfg["sources"].items()
    }
    anchor, donor, base = (sources[role] for role in ("anchor", "donor", "base"))
    audit_sources = read_json(SOURCE_AUDIT)["sources"]
    for role, audit_role in (("base", "base"), ("anchor", "code"), ("donor", "math31")):
        for name, digest in audit_sources[audit_role]["verified_weights_sha256"].items():
            verify(sources[role].path / name, digest)
    print("9 source weight shards verified", flush=True)
    for source in (anchor, donor):
        check_sources(source, source, base)
    nearest = Weights(BASELINE)
    for name, digest in read_json(BASELINE / "fusion.json")["shards"].items():
        verify(BASELINE / name, digest)
    print("Nearest-even half-step checkpoint verified", flush=True)

    generator = torch.Generator(device=device).manual_seed(cfg["sham_random_seed"])
    folders = {name: ARTIFACTS / name for name in cfg["arms"]}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    if any((folder / "fusion.json").exists() for folder in folders.values()):
        raise FileExistsError("Existing BF16 experimental checkpoint")
    records = {
        name: {
            "method": method, "lock_sha256": sha(LOCK), "input_calibration_tokens": 0, "shards": {},
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        }
        for name, method in cfg["arms"].items()
    }
    measurements = {}
    fixed_tensors = 0
    with torch.inference_mode():
        for shard in sorted(set(anchor.mapping.values())):
            weights = {name: {} for name in cfg["arms"]}
            fixed = {}
            with safe_open(anchor.path / shard, framework="pt", device="cpu") as store:
                shard_keys = store.keys()
                for key in shard_keys:
                    value = store.get_tensor(key)
                    axis = parent_cfg["projections"].get(key.split(".")[-2])
                    if not key.startswith("model.layers.") or axis is None or not key.endswith(".weight"):
                        fixed[key] = value
                        for arm in weights.values():
                            arm[key] = value
                        continue
                    result, measurements[key] = measure(
                        value.to(device), donor.tensor(key, device), base.tensor(key, device),
                        nearest.tensor(key, device), axis, cfg, parent_cfg, generator,
                    )
                    for name, output in zip(cfg["arms"], result, strict=True):
                        weights[name][key] = output.cpu()
                    if len(measurements) % 28 == 0:
                        print("Weight projections processed", len(measurements), flush=True)
                for name, folder in folders.items():
                    _serialize(folder, shard, weights[name], records[name])
                    with safe_open(folder / shard, framework="pt", device="cpu") as written:
                        for key, tensor in fixed.items():
                            if not torch.equal(written.get_tensor(key), tensor):
                                raise ValueError(f"Fixed Code weight changed in {name}: {key}")
            fixed_tensors += len(fixed)
            print("Shards sealed", shard, len(measurements), flush=True)

    if (len(measurements), fixed_tensors) != (224, 131):
        raise ValueError("unexpected source tensor inventory")
    stats = {
        method: {term: sum(r["measurements"][method][term] for r in measurements.values()) for term in SUMS}
        for method in METHODS
    }
    checks = {check: sum(r["invariants"][check] for r in measurements.values()) for check in CHECKS}
    ratio = stats["directional_midpoint"]["anchor_parallel_energy"] / stats["nearest_even_half"]["anchor_parallel_energy"]
    write_json(AUDIT, {
        "lock_sha256": sha(LOCK), "fixed_tensors_per_arm": fixed_tensors, "statistics": stats,
        "checks": checks, "per_tensor": measurements, "parallel_energy_ratio": ratio,
        "passes_geometry_gate": ratio <= cfg["geometry_gate"]["maximum_parallel_energy_ratio_vs_nearest_even_half"],
    })
    for check in CHECKS[4:]:
        if checks[check]:
            raise ValueError(f"Exact control failed: {check} = {checks[check]}")
    manifest = WORKSPACE / "manifests"
    manifest.mkdir(parents=True, exist_ok=True)
    for name, record in records.items():
        if record["index"]["metadata"]["total_parameters"] != parent_cfg["parameter_count"]:
            raise ValueError(f"Parameter budget changed in {name}")
        finalize(name, anchor, folders[name], {"results": str(manifest)}, record)
    print("Geometry audit", stats, checks, ratio, flush=True)


def run(cfg, name, device):
    freeze(cfg)
    folder = ARTIFACTS / name
    manifest = read_json(folder / "fusion.json")
    verify(LOCK, manifest["lock_sha256"])
    for shard, digest in manifest["shards"].items():
        verify(folder / shard, digest)
    for link, target in (
        (WORKSPACE / "data", Path("data")),
        (WORKSPACE / "configs", Path("configs")),
        (WORKSPACE / "artifacts/f" / name, folder),
    ):
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(target.resolve(), target_is_directory=True)
        except FileExistsError:
            if link.resolve() != target.resolve():
                raise
    path = WORKSPACE / "results/generation" / name
    if (path / "diag.jsonl").exists() and not (path / "diag.done.json").exists():
        raise ValueError("Archive any incomplete generation before a clean run")
    batch = read_json(diagnostic.LOCK)["archived_code_settings"]["batch"]
    with decoder_layer_rope(), chdir(WORKSPACE):
        return generate(name, "diag", device, batch)


def report(cfg):
    freeze(cfg)
    audit = read_json(AUDIT)
    verify(LOCK, audit["lock_sha256"])
    earlier = read_json(parent.SCORES)
    diagnostic_lock = read_json(diagnostic.LOCK)
    protocol = read_json(diagnostic.PLAN)
    models, files = {}, {}
    expected = {(task, row) for task, ids in diagnostic_lock["diagnostic_ids"].items() for row in ids}
    for name in cfg["arms"]:
        artifact = ARTIFACTS / name / "fusion.json"
        verify(LOCK, read_json(artifact)["lock_sha256"])
        folder = WORKSPACE / "results/generation" / name
        settings = read_json(folder / "diag.config.json")
        if settings != dict(diagnostic_lock["archived_code_settings"], name=name, model_hash=sha(artifact)):
            raise ValueError(f"Generation settings changed: {name}")
        done = read_json(folder / "diag.done.json")
        verify(folder / "diag.jsonl", done["sha256"])
        rows = [json.loads(line) for line in (folder / "diag.jsonl").read_text().splitlines()]
        if (
            (done["resumed"], done["count"], done["parameters"]) != (0, 64, 7_298_011_136)
            or len(rows) != len(expected)
            or {(r["task"], r["id"]) for r in rows} != expected
        ):
            raise ValueError(f"Incomplete diagnostic samples: {name}")
        models[name] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in rows}
        files[name] = {"checkpoint_sha256": sha(artifact), "outputs_sha256": done["sha256"]}

    tasks = {}
    comparisons = [
        (name, control) for name in cfg["arms"]
        for control in ("olmo-code", "olmo-math31", "math31-code-task-half")
    ]
    comparisons.append(("math31-code-balanced-bf16-half", "math31-code-sham-bf16-half"))
    for task, ids in diagnostic_lock["diagnostic_ids"].items():
        original = {r["olmo-code"]["id"]: r for r in earlier["tasks"][task]["rows"]}
        rows = {i: original[i] | {name: table[i] for name, table in models.items()} for i in ids}
        rng = np.random.default_rng(protocol["bootstrap_seed"])
        indexes = rng.integers(0, len(ids), size=(protocol["bootstrap_reps"], len(ids)))
        metrics = {}
        for metric in protocol["math_metrics"] if task == "gsm_diag" else ("executed",):
            outcomes = {name: [pilot.passed(rows[i][name], metric) for i in ids] for name in rows[ids[0]]}
            pairs = []
            for candidate, reference in comparisons:
                pair = diagnostic.paired(outcomes[candidate], outcomes[reference], indexes)
                pairs.append({
                    "candidate": candidate, "reference": reference, "delta_pp": pair["delta_pp"],
                    "paired_percentile_95_pp": pair["paired_percentile_95_pp"],
                    "wins": sum(a and not b for a, b in zip(outcomes[candidate], outcomes[reference], strict=True)),
                    "losses": sum(b and not a for a, b in zip(outcomes[candidate], outcomes[reference], strict=True)),
                })
            metrics[metric] = {"totals": {name: sum(results) for name, results in outcomes.items()}, "pairs": pairs}
        tasks[task] = {"metrics": metrics, "rows": rows}
    gate = {
        name: all(tasks[task]["metrics"][metric]["totals"][name] >= cfg["diagnostic_gate"][task]
                  for task, metric in (("gsm_diag", "numeric_fallback"), ("mbpp_diag", "executed")))
        for name in cfg["arms"]
    }
    write_json(SCORES, {"lock_sha256": sha(LOCK), "weight_audit_sha256": sha(AUDIT),
                        "models": files, "tasks": tasks, "gate": gate})
    print({task: {metric: r["totals"] for metric, r in item["metrics"].items()}
           for task, item in tasks.items()}, gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "run", "report"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "run":
        if args.name not in cfg["arms"]:
            parser.error("run requires a registered arm")
        run(cfg, args.name, args.device)
    elif args.action == "export":
        export(cfg, args.device)
    elif args.action == "report":
        report(cfg)
    else:
        freeze(cfg)


if __name__ == "__main__":
    main()
