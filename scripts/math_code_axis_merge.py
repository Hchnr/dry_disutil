"""Build and score two fixed, zero-data Code/Math 3.1 projection merges."""

import argparse
import json
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, check_sources, finalize
from drydistill.generation import run as generate
from drydistill.olmo_decode import decoder_layer_rope
from scripts import math_code_revision as pilot
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_code_axis_merge.json")
SCRIPT = Path("scripts/math_code_axis_merge.py")
LOCK = REPORTS / "math_code_axis_merge_lock.json"
SCORES = REPORTS / "math_code_axis_merge_scores.json"
WORKSPACE = Path("results/ifeval_fusion/math_code_axis_merge")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_code_axis_merge")


def freeze(cfg):
    verify(diagnostic.LOCK, cfg["diagnostic_lock_sha256"])
    verify(diagnostic.SCORES, cfg["diagnostic_scores_sha256"])
    diagnostic.freeze(read_json(diagnostic.PLAN))
    manifests = {}
    for role, (name, checksum) in cfg["sources"].items():
        expect = pilot.MODELS / name / "source.json"
        verify(expect, checksum)
        manifests[role] = checksum
    expected = {
        "plan_sha256": sha(PLAN),
        "script_sha256": sha(SCRIPT),
        "teacher_diagnostic_lock_sha256": cfg["diagnostic_lock_sha256"],
        "teacher_diagnostic_scores_sha256": cfg["diagnostic_scores_sha256"],
        "source_manifest_sha256": manifests,
        "arms": cfg["arms"],
        "input_calibration_tokens": 0,
    }
    if LOCK.exists() and read_json(LOCK) != expected:
        raise ValueError("The zero-data comparison changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, expected)
    return expected


def projection(anchor, donor, base, axis, cfg, orthogonal):
    code = anchor.float() - base.float()
    math = donor.float() - base.float()
    anchor_sq = code.square().sum(dim=axis, keepdim=True)
    minimum_sq = (
        base.float().square().sum(dim=axis, keepdim=True) * cfg["min_anchor_norm_relative_to_base_norm"] ** 2
    )
    reliable = (anchor_sq > minimum_sq) & (
        code.count_nonzero(dim=axis).unsqueeze(axis) >= cfg["min_changed_anchor_coordinates_per_axis"]
    )
    before = (math * code).sum(dim=axis, keepdim=True)
    if orthogonal:
        removed = torch.where(reliable, before / anchor_sq.clamp_min(torch.finfo(torch.float32).tiny), 0)
        direction = math - removed * code
    else:
        direction = math
    output = (anchor.float() + cfg["dose"] * direction).to(anchor.dtype)
    actual = output.float() - anchor.float()
    planned = cfg["dose"] * direction
    stats = {
        "axes": reliable.numel(),
        "reliable_anchor_axes": int(reliable.sum()),
        "changed_bf16_coordinates": int(actual.count_nonzero()),
        "raw_donor_energy": float(math.square().sum()),
        "fp32_update_energy": float(planned.square().sum()),
        "bf16_update_energy": float(actual.square().sum()),
        "bf16_rounding_error_energy": float((actual - planned).square().sum()),
    }
    for name, delta in (("raw_donor", cfg["dose"] * math), ("fp32_update", planned), ("bf16_update", actual)):
        dots = (delta * code).sum(dim=axis, keepdim=True)
        parallel = torch.where(
            reliable, dots.square() / anchor_sq.clamp_min(torch.finfo(torch.float32).tiny), 0
        )
        stats[f"{name}_parallel_energy"] = float(parallel.sum())
    return output, stats


def export(cfg, name, device):
    lock = freeze(cfg)
    anchor, donor, base = (
        Weights(pilot.MODELS / cfg["sources"][role][0]) for role in ("anchor", "donor", "base")
    )
    # The source audit pins the vocabulary IDs; embedding and head weights use Code's tokenizer.
    check_sources(anchor, anchor, base)
    check_sources(donor, donor, base)
    folder = ARTIFACTS / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "fusion.json").exists():
        verify(LOCK, read_json(folder / "fusion.json")["lock_sha256"])
        return
    record = {
        "method": cfg["arms"][name],
        "lock_sha256": sha(LOCK),
        "source_manifest_sha256": lock["source_manifest_sha256"],
        "input_calibration_tokens": 0,
        "dose": cfg["dose"],
        "shards": {},
        "per_tensor": {},
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    with torch.inference_mode():
        for shard in sorted(set(anchor.mapping.values())):
            weights = {}
            with safe_open(anchor.path / shard, framework="pt", device="cpu") as store:
                keys = store.keys()
                for key in keys:
                    tensor = store.get_tensor(key)
                    leaf = key.split(".")[-2]
                    axis = cfg["projections"].get(leaf)
                    if not key.startswith("model.layers.") or axis is None or not key.endswith(".weight"):
                        weights[key] = tensor
                        continue
                    changed, stats = projection(
                        tensor.to(device),
                        donor.tensor(key, device),
                        base.tensor(key, device),
                        axis,
                        cfg,
                        cfg["arms"][name] == "orthogonal_axis",
                    )
                    weights[key] = changed.cpu()
                    record["per_tensor"][key] = stats
                _serialize(folder, shard, weights, record)
                with safe_open(folder / shard, framework="pt", device="cpu") as saved:
                    for key in keys:
                        if key not in record["per_tensor"] and not torch.equal(
                            saved.get_tensor(key), weights[key]
                        ):
                            raise ValueError(f"The fixed Code tensor changed on disk: {key}")
            print(name, shard, "verified write", len(record["per_tensor"]), flush=True)
    if len(record["per_tensor"]) != 32 * len(cfg["projections"]):
        raise ValueError("unexpected projection inventory")
    if record["index"]["metadata"]["total_parameters"] != cfg["parameter_count"]:
        raise ValueError("changed parameter inventory")
    manifest_dir = WORKSPACE / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    finalize(name, anchor, folder, {"results": str(manifest_dir)}, record)
    print(name, "sealed", record["total_parameters"], sha(folder / "fusion.json"), flush=True)


def run(cfg, name, device):
    freeze(cfg)
    folder = ARTIFACTS / name
    verify(LOCK, read_json(folder / "fusion.json")["lock_sha256"])
    for label, digest in read_json(folder / "fusion.json")["shards"].items():
        verify(folder / label, digest)
    for link, target in (
        (WORKSPACE / "data", Path("data")),
        (WORKSPACE / "configs", Path("configs")),
        (WORKSPACE / "artifacts/f" / name, folder),
    ):
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(target.resolve(), target_is_directory=True)
        except FileExistsError:
            pass
        if link.resolve() != target.resolve():
            raise ValueError(f"unexpected workspace link {link}")
    path = WORKSPACE / "results/generation" / name
    if (path / "diag.jsonl").exists() and not (path / "diag.done.json").exists():
        raise ValueError("Preserve the incomplete output before a clean run")
    batch = read_json(diagnostic.LOCK)["archived_code_settings"]["batch"]
    with decoder_layer_rope(), chdir(WORKSPACE):
        return generate(name, "diag", device, batch)


def report(cfg):
    freeze(cfg)
    prior = read_json(diagnostic.SCORES)
    manifest_hashes, outputs, stats, candidates = {}, {}, {}, {}
    for name in cfg["arms"]:
        manifest = ARTIFACTS / name / "fusion.json"
        verify(LOCK, read_json(manifest)["lock_sha256"])
        manifest_hashes[name] = sha(manifest)
        record = read_json(manifest)["per_tensor"]
        stats[name] = {k: sum(t[k] for t in record.values()) for k in next(iter(record.values()))}
        folder = WORKSPACE / "results/generation" / name
        done = read_json(folder / "diag.done.json")
        if (done["resumed"], done["count"], done["parameters"]) != (0, 64, cfg["parameter_count"]):
            raise ValueError(f"incomplete or mismatched evaluation for {name}")
        settings = read_json(folder / "diag.config.json")
        expected = dict(
            read_json(diagnostic.LOCK)["archived_code_settings"], name=name, model_hash=sha(manifest)
        )
        if settings != expected:
            raise ValueError(f"evaluation settings changed for {name}")
        verify(folder / "diag.jsonl", done["sha256"])
        outputs[name] = done["sha256"]
        raw = [json.loads(line) for line in (folder / "diag.jsonl").read_text().splitlines()]
        candidates[name] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in raw}

    report = {}
    protocol = read_json(diagnostic.PLAN)
    for task, old in prior["tasks"].items():
        refs = {name: {r[name]["id"]: r[name] for r in old["rows"]} for name in ("olmo-code", "olmo-math31")}
        ids = list(refs["olmo-code"])
        if any(
            sum(key in table and table[key]["task"] == task for key in ids) != len(ids)
            for table in candidates.values()
        ):
            raise ValueError(f"pairing changed for {task}")
        tables = {**refs, **candidates}
        rng = np.random.default_rng(protocol["bootstrap_seed"])
        indexes = rng.integers(0, len(ids), size=(protocol["bootstrap_reps"], len(ids)))
        metrics = {}
        for metric in protocol["math_metrics"] if task == "gsm_diag" else ("executed",):
            values = {
                name: [pilot.passed(table[key], metric) for key in ids] for name, table in tables.items()
            }
            control, orthogonal = [values[name] for name in cfg["arms"]]
            metrics[metric] = {
                "totals": {name: sum(scores) for name, scores in values.items()},
                "orthogonal_vs_task": diagnostic.paired(orthogonal, control, indexes),
                "vs_code": {
                    name: diagnostic.paired(values[name], values["olmo-code"], indexes)
                    for name in cfg["arms"]
                },
            }
        report[task] = {
            "metrics": metrics,
            "length_limited": {
                name: sum(table[key]["finish"] == "length" for key in ids) for name, table in tables.items()
            },
            "rows": [{name: table[key] for name, table in tables.items()} for key in ids],
        }
    result = {
        "lock_sha256": sha(LOCK),
        "candidate_manifests": manifest_hashes,
        "raw_output_sha256": outputs,
        "weight_update": stats,
        "tasks": report,
    }
    write_json(SCORES, result)
    print({task: value["metrics"] for task, value in report.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "run", "report"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        freeze(cfg)
    elif args.action == "report":
        report(cfg)
    elif args.name not in cfg["arms"]:
        parser.error("export/run require a registered arm")
    elif args.action == "export":
        export(cfg, args.name, args.device)
    else:
        run(cfg, args.name, args.device)


if __name__ == "__main__":
    main()
