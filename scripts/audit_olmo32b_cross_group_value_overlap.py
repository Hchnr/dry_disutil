"""Audit recoverable cross-group V directions directly in the frozen 32B weights."""

import argparse
import fcntl
from pathlib import Path

import olmo32b_group_value_rank_budget as ranks
import torch
from safetensors import safe_open
from score_sharded_olmo_qk import TensorShards, source_index

base, release = ranks.base, ranks.release
REPORT = base.REPORT / "cross_group_weight_overlap_120"


def audit_group(value, metric, local_basis, layer_basis):
    """Output-weighted isotropic residual after projection onto nested row spaces."""
    local = value - (value @ local_basis) @ local_basis.mT
    joint = value - (value @ layer_basis) @ layer_basis.mT

    def energy(rows):
        return float(((rows @ rows.mT).double() * metric).sum())

    original, missing, remaining = (energy(rows) for rows in (value, local, joint))
    if min(original, missing, remaining) <= 0 or remaining > missing * 1.00001:
        raise ValueError("Cumulative nested row-space error must be finite and nonincreasing")
    hidden = value.shape[-1]
    own, total = local_basis.shape[-1], layer_basis.shape[-1]
    return {"output_weighted_original": original, "own_missing": missing, "all_missing": remaining,
            "cross_group_share": 1 - remaining / missing, "isotropic_rotation_reference": (total - own) / (hidden - own)}


def freeze(device):
    previous = ranks.report_path(120) / "construction.json"
    receipt = release.read(previous)["roles"]["postnorm_allocated"]
    package = release.DEFAULT_PACKAGE
    paths = (Path(__file__), previous, package / "standalone.json", package / "model.safetensors.index.json")
    plan = {"sources_sha256": {str(p): base.sha256(p) for p in paths}, "device": str(device), "overlay": receipt,
            "method": "Use only frozen BF16 tensors, no model forward or calibration data. Project each original "
                      "compressed group's V rows onto its own retained V row space and the union of all retained "
                      "V rows at that layer. Use original O^T O summed over its five queries to weight omitted "
                      "output energy for an isotropic input, then compare the fractional recovery to the dimension "
                      "ratio for a uniformly random subspace in the own-basis complement. This assumes the same "
                      "input reached both groups, as for single-key attention. It does not estimate real sequence "
                      "output error when different queries attend to different contexts."}
    REPORT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("Weight-space comparison has already been frozen")
    if not lock.exists():
        base.save(lock, plan)
    return plan


def verified_basis(rows):
    q, r = torch.linalg.qr(rows.mT.contiguous())
    diag = r.diagonal().abs()
    if float(diag.min()) < float(diag.max()) * 1e-7:
        raise ValueError("The archived retained rows are not numerically independent")
    return q


@torch.inference_mode()
def run(device):
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(device)
    overlays = plan["overlay"]
    disk = Path(overlays["path"])
    if base.sha256(disk) != overlays["sha256"]:
        raise ValueError("Changed frozen value factors")
    original, results = release.DEFAULT_PACKAGE, []
    with TensorShards(original, source_index(original)) as parent, safe_open(disk, framework="pt") as narrow:
        for layer, widths in overlays["widths"].items():
            if min(widths) == base.HEAD_DIM:
                continue
            prefix = f"model.layers.{layer}.self_attn."
            key = prefix + "v_proj.weight"
            full = parent.weight(key).to(device, torch.float32).view(base.VALUE_HEADS, base.HEAD_DIM, -1)
            output = parent.weight(prefix + "o_proj.weight").to(device, torch.float32)
            output = output.view(-1, base.VALUE_HEADS, base.QUERIES_PER_VALUE, base.HEAD_DIM).permute(1, 2, 0, 3)
            metric = (output.mT @ output).sum(1).double()
            stored = narrow.get_tensor(key).to(device, torch.float32)
            if stored.shape != (sum(widths), full.shape[-1]):
                raise ValueError("Unexpected archived V shape")
            common = verified_basis(stored)
            for g, (width, rows) in enumerate(zip(widths, stored.split(widths, dim=0), strict=True)):
                if width == base.HEAD_DIM:
                    continue
                evidence = audit_group(full[g], metric[g], verified_basis(rows), common)
                results.append({"layer": int(layer), "group": g, "retained_width": width, **evidence})
            print("Audited weight-only group overlap", layer, flush=True)
    import statistics

    share = [r["cross_group_share"] for r in results]
    rotation = [r["isotropic_rotation_reference"] for r in results]
    missing = sum(r["own_missing"] for r in results)
    base.save(REPORT / "result.json", {"protocol_sha256": base.sha256(REPORT / "protocol.json"),
        "groups": results, "summary": {"groups_audited": len(results),
            "median_measured_share": statistics.median(share), "median_dimensional_reference": statistics.median(rotation),
            "cross_group_share_weighted_by_missing_energy": 1 - sum(r["all_missing"] for r in results) / missing,
            "reference_weighted_by_missing_energy": sum(r["own_missing"] * r["isotropic_rotation_reference"]
                                                       for r in results) / missing,
            "groups_above_dimensional_reference": sum(a > b for a, b in zip(share, rotation, strict=True)),
            "median_relative_to_dimensional_reference": statistics.median(a / b for a, b in zip(share, rotation, strict=True))}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with (release.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"))
