"""Restore previous Code checkpoint values only on untouched new-Code coordinates."""

import argparse
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from scripts.audit_olmo_code_revision_complementarity import REPORT
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


PATHS = {role: Path("data/models") / alias for role, alias in
         (("anchor", "olmo-code31"), ("donor", "olmo-code"), ("base", "olmo-base"))}
REVISIONS = {"anchor": "1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90",
             "donor": "a961af69d75f9c52b3ae4db7b1664d890229b7ca",
             "base": "a81bae42db3975be1671e27b9c9a56da1a9f980f"}
PLAN = REPORT / "export_plan.json"
TARGET = Path("/tmp/dry_disutil_20261218/code_revision_disjoint")
KEY = re.compile(r"^model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$")
TOTAL = 7_298_011_136
ROWS = 512


def freeze(models):
    anchor, donor, base = models.values()
    if any(model.keys != anchor.keys for model in (donor, base)) or sum(bool(KEY.match(k)) for k in anchor.keys) != 224:
        raise ValueError("Code checkpoints cannot be mapped into the same projection inventory")
    if anchor.source["tokenizer_sha256"] != donor.source["tokenizer_sha256"]:
        raise ValueError("Code revisions must use the same tokenizer")
    for role, model in models.items():
        if model.source["revision"] != REVISIONS[role] or set(model.source["weights"]) != set(model.mapping.values()):
            raise ValueError(f"Unexpected source or shard inventory at {role}")
    plan = {"rule": "In the 224 OLMo attention/MLP projection tensors copy old Code only where current Code31 equals the base in stored BF16 and old Code differs from base. Preserve anchor elsewhere, including all non-projection tensors. No interpolation, calibration or rerounding.",
            "source_models": {k: v.source for k, v in models.items()}, "exporter_sha256": sha(__file__),
            "expected_parameters": TOTAL, "calibration_tokens": 0, "output": str(TARGET)}
    REPORT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        if read_json(PLAN) != plan:
            raise ValueError("The export has a different preregistered support rule")
    else:
        write_json(PLAN, plan)
    return plan


def restore(anchor, donor, base):
    if anchor.shape != donor.shape or anchor.shape != base.shape or anchor.dtype != donor.dtype or anchor.dtype != base.dtype:
        raise ValueError("Projection shapes or stored dtypes differ")
    if anchor.dtype != torch.bfloat16:
        raise ValueError("The three-way coordinate test is defined on official BF16 weights")
    output = torch.empty_like(anchor)
    copied = common = anchor_count = donor_count = 0
    copied_energy = anchor_energy = donor_energy = 0.0
    for offset in range(0, len(anchor), ROWS):
        window = slice(offset, offset + ROWS)
        a, d, b = anchor[window], donor[window], base[window]
        anchor_changed, donor_changed = a != b, d != b
        mask = ~anchor_changed & donor_changed
        output[window] = torch.where(mask, d, a)
        copied += int(mask.sum())
        common += int((anchor_changed & donor_changed).sum())
        anchor_count += int(anchor_changed.sum())
        donor_count += int(donor_changed.sum())
        anchor_sq = (a.float() - b.float()).square()
        donor_sq = (d.float() - b.float()).square()
        copied_energy += float(donor_sq.masked_fill(~mask, 0).sum(dtype=torch.float64))
        anchor_energy += float(anchor_sq.sum(dtype=torch.float64))
        donor_energy += float(donor_sq.sum(dtype=torch.float64))
        if not torch.equal(output[window][anchor_changed], a[anchor_changed]) or not torch.equal(output[window][mask], d[mask]):
            raise ValueError("A retained anchor or donor coordinate changed during export")
    return output, {"parameters": anchor.numel(), "copied": copied, "both_changed": common,
                    "anchor_changed": anchor_count, "donor_changed": donor_count,
                    "copied_squared_delta": copied_energy, "anchor_squared_delta": anchor_energy,
                    "donor_squared_delta": donor_energy}


@torch.inference_mode()
def export(models, plan):
    torch.set_num_threads(6)
    start = time.perf_counter()
    TARGET.mkdir(parents=True, exist_ok=True)
    if (TARGET / "fusion.json").exists():
        raise FileExistsError(TARGET / "fusion.json")
    for model in models.values():
        for name, digest in model.source["weights"].items():
            verify(model.path / name, digest)
    anchor, donor, base = models.values()
    result = {"method": "restore old Code only on anchor coordinates unchanged from the base",
              "sources": plan["source_models"], "plan_sha256": sha(PLAN), "shards": {},
              "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
              "calibration_tokens": 0, "iterations": 0}
    stats = {}
    for shard in sorted(set(anchor.mapping.values())):
        with safe_open(anchor.path / shard, framework="pt", device="cpu") as original:
            saved = {}
            for key in original.keys():
                a = original.get_tensor(key)
                if KEY.match(key):
                    saved[key], stats[key] = restore(a, donor.tensor(key, "cpu"), base.tensor(key, "cpu"))
                else:
                    saved[key] = a
            path, digest = _serialize(TARGET, shard, saved, result)
            with safe_open(path, framework="pt", device="cpu") as check:
                if any(not torch.equal(tensor.view(torch.int16), check.get_tensor(k).view(torch.int16)) for k, tensor in saved.items()):
                    raise ValueError("Saved raw BF16 coordinates do not agree with the computed support union")
        print(shard, digest, flush=True)
    if result["index"]["metadata"]["total_parameters"] != TOTAL or len(stats) != 224:
        raise ValueError("Physical parameter count or projection coverage changed")
    result["geometry"] = {k: sum(t[k] for t in stats.values()) for k in next(iter(stats.values()))}
    result["wall_seconds"] = time.perf_counter() - start
    result["by_projection"] = {part: {k: sum(t[k] for n, t in stats.items() if n.split(".")[-2] == part)
                      for k in result["geometry"]} for part in sorted({n.split(".")[-2] for n in stats})}
    result["per_matrix"] = stats
    finalize("disjoint_revision", anchor, TARGET, {"results": REPORT}, result)
    print(TARGET, sha(TARGET / "fusion.json"), result["geometry"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "export"))
    args = parser.parse_args()
    models = {k: Weights(v) for k, v in PATHS.items()}
    sealed = freeze(models)
    if args.stage == "export":
        export(models, sealed)
    else:
        print(sha(PLAN), flush=True)
