"""Test small instruction updates around the frozen Code checkpoint."""

import argparse
import importlib.util
import time
from contextlib import chdir
from pathlib import Path

from drydistill.generation import run as generate_code
from drydistill.olmo_decode import decoder_layer_rope
from scripts.ifeval_layer_rope import LOCK as ROPE_LOCK
from scripts.ifeval_layer_rope import ROPE_SOURCES, read_json
from scripts.ifeval_layer_rope import WORKSPACE as FORMAL_REFERENCES
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json
from scripts.selective_column_merge import PROJECTION

PLAN = Path("configs/ifeval_anchor_layer_rope.json")
LOCK = REPORTS / "ifeval_anchor_layer_rope_lock.json"
DECISION = REPORTS / "ifeval_anchor_layer_rope_decision.json"
ROOT = Path("results/ifeval_fusion/anchor_layer_rope")
PREFLIGHT = ROOT / "pinned_ifeval_run.py"
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_anchor_layer_rope")


def aliases(plan):
    return [plan[k] for k in ("anchor", "donor", "reference_mean")]


def ref_model(name):
    if name.startswith("olmo-"):
        return Path("data/models") / name
    return FORMAL_REFERENCES / "artifacts/f" / name


def model_manifest(name, home):
    return home / ("source.json" if name.startswith("olmo-") else "fusion.json")


def check_protocol(plan):
    verify("configs/generation.json", plan["generation_config_sha256"])
    verify("src/drydistill/generation.py", plan["generation_source_sha256"])
    verify(DIRECT_CONFIG, plan["ifeval_direct_sha256"])
    verify(REPORTS / "ifeval_diag_split.json", plan["ifeval_split_sha256"])


def pin_models(plan):
    ropelock = read_json(ROPE_LOCK)
    for path in ROPE_SOURCES:
        verify(path, ropelock["position_source_sha256"][str(path)])
    sources = {}
    for name in (*aliases(plan), plan["base"]):
        folder = ref_model(name)
        manifest = model_manifest(name, folder)
        expected = ropelock["model_sources"][name]
        verify(manifest, expected["manifest"])
        verify(folder / "config.json", expected["checkpoint_config"])
        sources[name] = {"manifest_sha256": sha(manifest), "config_sha256": sha(folder / "config.json")}
    return sources


def prepare_workspace(plan):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts/f").mkdir(parents=True, exist_ok=True)
    symlinks = {
        ROOT / "configs": Path("configs"),
        ROOT / "data": Path("data"),
        ROOT / "artifacts/f" / plan["reference_mean"]: ref_model(plan["reference_mean"]),
    }
    for link, target in symlinks.items():
        if not link.exists():
            link.symlink_to(target.resolve(), target_is_directory=True)
        if link.resolve() != target.resolve():
            raise ValueError(f"unexpected experimental path: {link}")


def freeze(plan):
    if LOCK.exists():
        raise FileExistsError(LOCK)
    check_protocol(plan)
    sources = pin_models(plan)
    prepare_workspace(plan)
    source = Path("scripts/ifeval_run.py")
    verify(source, plan["ifeval_runner_sha256"])
    PREFLIGHT.write_bytes(source.read_bytes())
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "layer_rope_lock_sha256": sha(ROPE_LOCK),
            "diagnostic_manifest_sha256": sha("data/diagnostics/manifest.json"),
            "sources": sources,
        },
    )


def verify_lock(plan):
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(ROPE_LOCK, lock["layer_rope_lock_sha256"])
    verify(PREFLIGHT, plan["ifeval_runner_sha256"])
    check_protocol(plan)
    if pin_models(plan) != lock["sources"]:
        raise ValueError("reference weights differ from the frozen manifests")
    return lock


def pinned_runner():
    spec = importlib.util.spec_from_file_location("drydistill_pinned_anchor_ifeval", PREFLIGHT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def use_checkpoint(plan, name):
    if name not in plan["candidates"]:
        return None if name.startswith("olmo-") else ref_model(name)
    folder = ARTIFACTS / name
    manifest = read_json(folder / "fusion.json")
    if manifest["selection_rule_sha256"] != sha(PLAN):
        raise ValueError(f"unexpected fusion artifact for {name}")
    link = ROOT / "artifacts/f" / name
    if not link.exists():
        link.symlink_to(folder, target_is_directory=True)
    if link.resolve() != folder.resolve():
        raise ValueError(f"unexpected experimental artifact: {link}")
    return folder


def run_diagnostic(plan, name, device):
    verify_lock(plan)
    if name not in (*aliases(plan), *plan["candidates"]):
        raise ValueError(f"unexpected diagnostic alias: {name}")
    folder = use_checkpoint(plan, name)
    cfg = read_json(DIRECT_CONFIG)
    runner = pinned_runner()
    rows, split = runner.dataset_split(cfg["dataset"])
    with decoder_layer_rope():
        with chdir(ROOT):
            generate_code(name, "diag", device, 24)
        runner.run(name, device, rows, split, cfg, DIRECT_CONFIG, ROOT / "ifeval", artifact=folder)


def protected_step(code_delta, if_delta, rank, oversample, power):
    """Keep the IF update on the complement of the Code input basis."""
    import torch

    if not code_delta.any() or not if_delta.any():
        return if_delta, None, 1.0
    size = min(*code_delta.shape, rank + oversample)
    basis = torch.svd_lowrank(code_delta, q=size, niter=power)[2][:, :rank].contiguous()
    residual = if_delta - (if_delta @ basis) @ basis.T
    if residual.norm() == 0:
        return residual, basis, 0.0
    norm_scale = if_delta.norm() / residual.norm()
    return norm_scale * residual, basis, float(norm_scale)


def export(plan, device):
    import torch

    from drydistill.fusion_export import Weights, _serialize, check_sources, finalize, groups
    from scripts.ifeval_run import write_table

    verify_lock(plan)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(plan["bootstrap_seed"])
    device = torch.device(device)
    code, instruction, shared = (Weights(ref_model(plan[k])) for k in ("anchor", "donor", "base"))
    check_sources(code, instruction, shared)
    mixture, addition, projection = plan["candidates"]
    formula = {
        mixture: "code + alpha * (IF - code)",
        addition: "code + alpha * (IF - base)",
        projection: "code + alpha * norm_match((IF - base) @ (I - V_code @ V_code.T))",
    }
    alpha = plan["coefficient"]
    ranks = [
        plan[k]
        for k in ("protected_right_rank", "randomized_svd_oversample", "randomized_svd_power_iterations")
    ]
    records, folders = {}, {}
    started = time.perf_counter()
    distances = {name: torch.zeros(2, dtype=torch.float64, device=device) for name in formula}
    sources = {k: model.provenance() for k, model in (("code", code), ("if", instruction), ("base", shared))}
    for name, operation in formula.items():
        folder = ARTIFACTS / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "fusion.json").exists():
            raise FileExistsError(folder)
        folders[name] = folder
        records[name] = {
            "method": name,
            "sources": sources,
            "selection_rule_sha256": sha(PLAN),
            "exporter_sha256": sha(__file__),
            "settings": {
                "alpha": alpha,
                "operation": operation,
                "protected_right_rank": ranks[0],
                "norm_matching": "each projected IF update matches the unprojected IF update in FP32",
            },
            "sample_tokens": 0,
            "sample_forward_passes": 0,
            "gradient_steps": 0,
            "torch_version": str(torch.__version__),
            "device": str(device),
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
            "shards": {},
        }
    grouping = list(groups(code))
    audit = []
    with torch.inference_mode():
        for index, (layer, is_ffn, keys) in enumerate(grouping, start=1):
            blocks = {name: {} for name in formula}
            for key in keys:
                original, donor, base = [m.tensor(key, device) for m in (code, instruction, shared)]
                anchor = original.float()
                if_delta = donor.float() - base.float()
                if PROJECTION.match(key):
                    residual, basis, match_scale = protected_step(anchor - base.float(), if_delta, *ranks)
                else:
                    residual, basis, match_scale = if_delta, None, 1.0
                steps = {mixture: donor.float() - anchor, addition: if_delta, projection: residual}
                for name, step in steps.items():
                    update = alpha * step
                    merged = (anchor + update).to(original.dtype)
                    blocks[name][key] = merged
                    actual = merged.float() - anchor
                    ideal_energy = update.square().sum(dtype=torch.float64)
                    actual_energy = actual.square().sum(dtype=torch.float64)
                    distances[name] += torch.stack((ideal_energy, actual_energy))
                    if basis is not None:
                        audit.append(
                            {
                                "name": name,
                                "weight": key,
                                "rank": basis.shape[1],
                                "projection_scale": match_scale if name == projection else 1.0,
                                "fp32_step_squared_norm": float(ideal_energy),
                                "bf16_step_squared_norm": float(actual_energy),
                                "fp32_protected_squared_norm": float((update @ basis).square().sum()),
                                "bf16_protected_squared_norm": float((actual @ basis).square().sum()),
                            }
                        )
            shard = f"model-{index:05d}-of-{len(grouping):05d}.safetensors"
            for name, record in records.items():
                _serialize(folders[name], shard, blocks[name], record)
            if is_ffn:
                print("finished layer", layer + 1, flush=True)
    write_table(REPORTS / "ifeval_anchor_layer_rope_geometry.csv", audit)
    for name, record in records.items():
        record["fp32_step_squared_norm"], record["bf16_step_squared_norm"] = distances[name].tolist()
        record["batch_seconds"] = time.perf_counter() - started
        finalize(name, code, folders[name], {"results": str(REPORTS)}, record)
        print(name, distances[name].tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "run"))
    parser.add_argument("model", nargs="?")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    plan = read_json(PLAN)
    if args.action == "freeze":
        freeze(plan)
    elif args.action == "export":
        export(plan, args.device)
    else:
        run_diagnostic(plan, args.model, args.device)


if __name__ == "__main__":
    main()
