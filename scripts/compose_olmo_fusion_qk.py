"""Export the frozen Math/Code fusion and Q/K mask in one shard-wise mapping."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights
from scripts.math_delta_path_fold import rounded_source
from scripts.math_delta_path_protocol import ARTIFACTS
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.transfer_qk_plane_mask import STRUCTURE

REPORT = Path("reports/query_compact/olmo3_fusion_compose_qk")
LOCK = REPORT / "protocol.json"
MASK = Path("artifacts/query_compact_frontier/plane_moment_qk_only_5_r9")
MASK_LOCK = REPORT.parent / "frontier_confirmation_freeze.json"
BASE = Path("data/models/olmo-code")
DONOR = Path("data/models/olmo-math31")
REFERENCE = ARTIFACTS / "directional"
OUT = ARTIFACTS / "directional-direct-qk"


def seal(device):
    source_files = (
        Path(__file__), MASK_LOCK, MASK / "config.json", MASK / "mapping.json",
        BASE / "source.json", DONOR / "source.json", REFERENCE / "fusion.json",
        Path("scripts/math_delta_path_fold.py"), Path("src/drydistill/query_compact.py"),
    )
    fixed = {"sources": {str(p): sha(p) for p in source_files}, "device": device, "torch": torch.__version__,
             "comparison": "direct streaming versus frozen dense fusion followed by the same physical Q/K operator",
             "new_calibration_tokens": 0, "new_forward_calls": 0, "new_backward_calls": 0}
    freeze = read_json(MASK_LOCK)
    verify(MASK / "config.json", freeze["config_sha256"])
    verify(MASK / "mapping.json", freeze["mapping_sha256"])
    if LOCK.exists() and fixed != read_json(LOCK):
        raise ValueError("Composition protocol changed")
    REPORT.mkdir(parents=True, exist_ok=True)
    if not LOCK.exists():
        write_json(LOCK, fixed)
    return freeze


def projections(config):
    by_name = {}
    for prefix, setting in PROJECTION_CONFIGS.items():
        for layer, plan in enumerate(config[setting]):
            stem = f"model.layers.{layer}.self_attn.{prefix}"
            by_name[f"{stem}_proj.weight"] = (layer, plan, f"{stem}_norm.weight")
    return by_name


def compare(name, actual, expected):
    if not torch.equal(actual, expected):
        raise ValueError(f"Direct and two-step tensors differ at {name}")


@torch.inference_mode()
def run(device):
    mask_lock = seal(device)
    anchor, donor, native = [Weights(path) for path in (BASE, DONOR, REFERENCE)]
    reference = read_json(REFERENCE / "fusion.json")
    mask = read_json(MASK / "config.json")
    if any(any(w.cfg.get(k) != anchor.cfg.get(k) for k in STRUCTURE) for w in (donor, native)):
        raise ValueError("Fusion parents and dense reference must agree in native structure")
    if any(anchor.cfg.get(k) != mask.get(k) for k in STRUCTURE):
        raise ValueError("The shared physical mask is incompatible")
    if not (anchor.keys == donor.keys == native.keys):
        raise ValueError("The parent and reference tensors do not align")
    for weights, hashes in ((anchor, anchor.source["weights"]), (donor, donor.source["weights"]),
                            (native, reference["shards"])):
        for shard, checksum in hashes.items():
            verify(weights.path / shard, checksum)
    specs = projections(mask)
    norms = {item[2]: item[1] for item in specs.values()}
    mixed = set(reference["changed_tensors"])
    seed = read_json(MASK / "mapping.json")["seed"]
    records = {"method": "direct_qk", "lock_sha256": sha(LOCK), "diagnostics": [],
               "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    if (OUT / "fusion.json").exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    for shard in sorted(set(anchor.mapping.values())):
        with ExitStack() as stack:
            handles = {}

            def weight(source, key):
                path = source.path / source.mapping[key]
                if path not in handles:
                    handles[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                return handles[path].get_tensor(key)

            output = {}
            keys = [key for key in anchor.keys if anchor.mapping[key] == shard]
            for key in keys:
                original = weight(anchor, key)
                fused = rounded_source(original, weight(donor, key)) if key in mixed else original
                baseline = weight(native, key)
                if key in specs:
                    layer, plan, norm = specs[key]
                    gain = weight(anchor, norm).to(device)
                    remove = torch.ones(fused.shape[0], device=device, dtype=torch.bool)
                    remove[plan["keep"]] = False
                    settings = gain, remove, plan["rank"], seed + layer, plan["diagonal"]
                    result, _, keep = query_weights(fused.to(device), *settings)
                    expected, _, _ = query_weights(baseline.to(device), *settings)
                    compare(key, result, expected)
                    records["diagnostics"].append({
                        "key": key, "merged": key in mixed, "preserved_rows": len(keep),
                        "removed_rows": int(remove.sum()), "rms_rows": plan["rank"],
                        "dropped_dense_frobenius_fraction": float(
                            fused.to(device)[remove].float().square().sum() / fused.float().square().sum().to(device)),
                    })
                    output[key] = result.cpu()
                elif key in norms:
                    keep = norms[key]["keep"]
                    result = torch.zeros_like(fused)
                    result[keep] = fused[keep]
                    expected = torch.zeros_like(baseline)
                    expected[keep] = baseline[keep]
                    compare(key, result, expected)
                    output[key] = result
                else:
                    compare(key, fused, baseline)
                    output[key] = fused
            _serialize(OUT, shard, output, records)
            with safe_open(OUT / shard, framework="pt", device="cpu") as check:
                for key, values in output.items():
                    compare(key, check.get_tensor(key), values)
            print(shard, len(output), flush=True)
    if records["index"]["metadata"]["total_parameters"] != mask_lock["parameters"]:
        raise ValueError("Output failed the frozen physical compression budget")
    records["verified_equal_tensors"] = len(anchor.keys)
    records["verified_mixed_tensors"] = len(mixed)
    for setting in PROJECTION_CONFIGS.values():
        anchor.cfg[setting] = mask[setting]
    finalize("direct_qk", anchor, OUT, {"results": str(REPORT)}, records)
    print(sha(OUT / "fusion.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.device)
