"""Measure which original BF16 output coordinates changed in three local repairs."""

from pathlib import Path

import torch
from safetensors import safe_open

from scripts import olmo3_compile_paired_loop_merge as merge
from scripts.ifeval_run import sha, write_json


REPORT = merge.REPORT / "row_geometry.json"
ARCHIVE = merge.MODEL.parent
SPECS = {
    "full_comparison": ("causal_graft_centered_native_grid", "local_comparison", 366),
    "refitted_comparison": ("causal_graft_centered_native_grid", "refitted_comparison_support", 366),
    "paired_loop": ("refitted_comparison_support", "paired_loop_merge", 1471),
}


def row(spec, index):
    path = Path(merge.prior.READ(spec)["path"]) / "model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as weights:
        values = weights.get_slice("lm_head.weight")[index:index + 1].flatten()
    if values.dtype != torch.bfloat16 or not values.isfinite().all():
        raise ValueError("Expected a physical finite BF16 vocabulary row")
    return values


def describe(before, after):
    x, y = before.double(), after.double()
    delta = y - x
    energy = delta.square()
    changed = before.view(torch.int16) != after.view(torch.int16)
    count = int(changed.sum())
    support_energy = float(energy.sum())
    if not count or not support_energy:
        raise ValueError("The archived update did not change the selected row")
    magnitude_order = x.abs().argsort(stable=True)
    groups = torch.tensor_split(magnitude_order, 10)
    delta_order = delta.abs().argsort(stable=True)
    return {"width": before.numel(), "changed": count, "relative_l2": float(delta.norm() / x.norm()),
            "row_weight_abs_by_quantile": x.abs().quantile(torch.tensor([.1, .5, .9, .99], dtype=x.dtype)).tolist(),
            "update_abs_nonzero_by_quantile": delta[changed].abs().quantile(
                torch.tensor([.1, .5, .9, .99], dtype=x.dtype)).tolist(),
            "original_weight_deciles": [{"coordinates": g.numel(), "modified": int(changed[g].sum()),
                                         "update_energy_share": float(energy[g].sum()) / support_energy}
                                        for g in groups],
            "top_update_decile_energy": float(energy[delta_order[-groups[-1].numel():]].sum()) / support_energy,
            "signed_weight_update_correlation": float(torch.corrcoef(torch.stack((x, delta)))[0, 1])}


def main():
    files = {name: ARCHIVE / f"joint_b1_b4_{name}.json" for spec in SPECS.values() for name in spec[:2]}
    results = {label: {"token_id": index, "from": start, "to": end,
                       **describe(row(files[start], index), row(files[end], index))}
               for label, (start, end, index) in SPECS.items()}
    if tuple(v["changed"] for v in results.values()) != (2634, 16, 3851):
        raise ValueError("Physical coordinate counts differ from the independently registered audits")
    write_json(REPORT, {"pins": {str(path): sha(path) for path in (*files.values(), Path(__file__))},
                        "scope": "Stored row values. Deciles use ascending original absolute weight and physical "
                                 "coordinate order for ties. These are magnitude measurements, without activation weighting.",
                        "results": results})


if __name__ == "__main__":
    main()
