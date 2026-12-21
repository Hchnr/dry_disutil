"""Read-only dense Q/K row-energy accounting in physical RoPE masks."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from drydistill.query_compact import read_weights
from scripts import export_olmo31_math31_tail5098 as source
from scripts.ifeval_run import sha, verify, write_json

HOME = source.REPORT
LOW = HOME.parent / "checkpoints.json"
HIGH = HOME / "plane_exchange/checkpoints.json"
ROLES = {
    "margin_1612": (LOW, "program_math_margin_transport_larger_compact"),
    "action_5098": (HIGH, "tail_qk_action_exchange"),
}
REPORT = HIGH.parent / "rope_quartile_static"
RECEIPT = REPORT / "comparison.json"
KEYS = {"q": "compact_query", "k": "compact_key"}
READ = source.READ


def empty():
    return {
        "q_rows": 0,
        "k_rows": 0,
        "q_energy": 0.0,
        "k_energy": 0.0,
        "q_rows_omitted": 0,
        "k_rows_omitted": 0,
        "q_energy_omitted": 0.0,
        "k_energy_omitted": 0.0,
        "planes": 0,
        "all_four_retained": 0,
        "all_four_retained_nonzero_gain": 0,
        "coordinates_where_both_sides_retained": 0,
    }


def audit():
    build = READ(source.RECEIPT)
    verify(source.LOCK, build["protocol_sha256"])
    reference = READ(source.LOCK)
    dense_model = reference["dense_math_parent"]
    root = Path(dense_model["path"])
    for name, digest in dense_model["metadata"].items():
        verify(root / name, digest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(verify, root / n, h) for n, h in dense_model["shards"].items()]
        for job in jobs:
            job.result()
    parent = READ(root / "config.json")
    sides = {}
    pins = {
        str(p): sha(p)
        for p in (Path(__file__), source.LOCK, source.RECEIPT, LOW, HIGH, Path("src/drydistill/olmo_rope.py"))
    }
    for role, (f, key) in ROLES.items():
        receipt = READ(f)
        contract = f.with_name(
            "method.json" if f == LOW and f.parent.name != "larger_transfer" else "protocol.json"
        )
        if f == HIGH:
            verify(contract, receipt["protocol_sha256"])
        model = receipt["models"][key]
        cfg = Path(model["path"]) / "config.json"
        config_sha = model.get("metadata", {}).get("config.json")
        if config_sha is None:
            audit_path = f.with_name("physical_audit.json")
            verify(audit_path, receipt["physical_audit_sha256"])
            config_sha = READ(audit_path)["model_and_tokenizer_files"]["config.json"]["sha256"]
            pins[str(audit_path)] = sha(audit_path)
        verify(cfg, config_sha)
        pins[str(cfg)] = config_sha
        c = READ(cfg)
        axes = (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "layer_types",
            "rope_theta",
            "rope_scaling",
        )
        if any(c.get(k) != parent.get(k) for k in axes):
            raise ValueError("Physical roles use different dense rotary axes")
        sides[role] = (c, model)
    heads, width = parent["num_attention_heads"], parent["hidden_size"]
    if width // heads != 128 or parent["num_key_value_heads"] != heads:
        raise ValueError("Expected a 128-D RoPE head and matching Q/K heads")
    dense = read_weights(root)
    groups = ("all_layers", "sliding_attention", "full_attention")
    results = {role: {group: [empty() for _ in range(4)] for group in groups} for role in ROLES}
    per_type = {t: parent["layer_types"].count(t) for t in groups[1:]}
    for i, kind in enumerate(parent["layer_types"]):
        energy, gains = {}, {}
        for side in KEYS:
            n = f"model.layers.{i}.self_attn.{side}"
            w, g = dense[n + "_proj.weight"], dense[n + "_norm.weight"].float()
            energy[side] = (w.float().square().sum(-1) * g.square()).double().reshape(heads, 2, 64)
            gains[side] = g.reshape(heads, 2, 64) != 0
        for role, (cfg, _) in sides.items():
            keep = {}
            for side, key in KEYS.items():
                row = cfg[key][i]
                mask = (
                    torch.ones(width, dtype=torch.bool)
                    if row is None
                    else torch.zeros(width, dtype=torch.bool)
                )
                if row is not None:
                    mask[row["keep"]] = True
                keep[side] = mask.reshape(heads, 2, 64)
            for q in range(4):
                window = slice(16 * q, 16 * (q + 1))
                u, v = (keep[k][..., window] for k in KEYS)
                both = u & v
                effective = both & gains["q"][..., window] & gains["k"][..., window]
                stats = {
                    "planes": heads * 16,
                    "all_four_retained": int(both.all(1).sum()),
                    "all_four_retained_nonzero_gain": int(effective.all(1).sum()),
                    "coordinates_where_both_sides_retained": int(both.sum()),
                }
                for side, present in (("q", u), ("k", v)):
                    original = energy[side][..., window]
                    stats.update(
                        {
                            f"{side}_rows": present.numel(),
                            f"{side}_energy": float(original.sum()),
                            f"{side}_rows_omitted": int((~present).sum()),
                            f"{side}_energy_omitted": float(original[~present].sum()),
                        }
                    )
                for group in ("all_layers", kind):
                    for key, value in stats.items():
                        results[role][group][q][key] += value
    for groupset in results.values():
        for entries in groupset.values():
            for i, row in enumerate(entries):
                row["pair_index_closed_interval"] = [16 * i, 16 * i + 15]
                for side in KEYS:
                    row[f"{side}_omitted_row_fraction"] = row[f"{side}_rows_omitted"] / row[f"{side}_rows"]
                    row[f"{side}_omitted_energy_fraction"] = (
                        row[f"{side}_energy_omitted"] / row[f"{side}_energy"]
                    )
                row["qk_omitted_energy_fraction"] = (row["q_energy_omitted"] + row["k_energy_omitted"]) / (
                    row["q_energy"] + row["k_energy"]
                )
                row["fully_retained_plane_fraction"] = row["all_four_retained"] / row["planes"]
                row["fully_retained_nonzero_gain_fraction"] = (
                    row["all_four_retained_nonzero_gain"] / row["planes"]
                )
                row["joint_coordinate_retained_fraction"] = row["coordinates_where_both_sides_retained"] / (
                    2 * row["planes"]
                )
    REPORT.mkdir(parents=True, exist_ok=True)
    out = {
        "pins": pins,
        "dense": dense_model,
        "masks": {r: s[1] for r, s in sides.items()},
        "rope": {
            "theta": parent["rope_theta"],
            "scaling": parent["rope_scaling"],
            "layer_counts": per_type,
            "local_policy": "default",
            "global_policy": "yarn",
            "quartile_order": "highest to lowest within each layer",
        },
        "formula": "sum of dense row index gain^2 times squared L2 weight norm for omitted rows divided by "
        "the sum over all original dense rows in the same domain and quartile. Count checks use "
        "all 32 layers including every full-width layer. Paired axes are (d,d+64).",
        "scope": "Static weight-only proxy. No nonlinear attention, relative-position occupancy, "
        "context activations, RMS reconstruction or generation outcomes are included.",
        "results": results,
    }
    if RECEIPT.exists() and READ(RECEIPT) != out:
        raise ValueError("The frozen read-only diagnostic changed")
    if not RECEIPT.exists():
        write_json(RECEIPT, out)
    print(RECEIPT, sha(RECEIPT), flush=True)
    for role, groupset in results.items():
        for group, entries in groupset.items():
            print(
                role,
                group,
                [
                    (
                        v["q_rows_omitted"],
                        v["k_rows_omitted"],
                        round(v["qk_omitted_energy_fraction"] * 100, 5),
                        round(v["fully_retained_plane_fraction"] * 100, 2),
                    )
                    for v in entries
                ],
                flush=True,
            )


if __name__ == "__main__":
    audit()
