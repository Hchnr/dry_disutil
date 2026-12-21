"""Compare pinned OLMo 3 Q/K weight tails using the shared CPU statistical routine."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from safetensors import safe_open
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recompute import within_row_tails

CHECKPOINTS = {
    "olmo3-7b": Path("data/models/olmo-base"),
    "olmo3-32b": Path("/tmp/dry_disutil_20261218/olmo32b/source"),
}
SAMPLE = (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64)
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj")


def read(path):
    return json.loads(path.read_text())


def tensor(root, index, key):
    with safe_open(root / index[key], framework="pt", device="cpu") as file:
        return file.get_tensor(key)


def tensor_sha256(data):
    return sha256(data.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gain_stats(name, root, cfg, index):
    qheads, kheads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    groups = qheads // kheads
    records, first = [], {}
    for i in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{i}.self_attn."
        q, k = [tensor(root, index, f"{prefix}{role}_norm.weight").float().abs().reshape(heads, -1)
                for role, heads in (("q", qheads), ("k", kheads))]
        width = q.shape[-1]
        if width != k.shape[-1] or width != 128 or qheads % kheads:
            raise ValueError("The RoPE pairing requires the pinned head geometry")
        qp, kp = [part.reshape(-1, 2, width // 2).amax(dim=1) for part in (q, k)]
        rec = {"checkpoint": name, "layer": i+1, "type": cfg["layer_types"][i],
               "query_planes": qp.numel(), "key_group_planes": kp.numel()}
        for exponent in (6, 8):
            threshold = 10 ** -exponent
            q_low, k_low = qp < threshold, kp < threshold
            q_grid = q_low.reshape(kheads, groups, width // 2)
            rec.update({
                f"q_gain_low_1e{exponent}": int(q_low.sum()),
                f"k_gain_low_1e{exponent}": int(k_low.sum()),
                f"paired_expanded_1e{exponent}": int((q_grid & k_low[:, None]).sum()),
                f"paired_complete_gqa_1e{exponent}": int((q_grid.all(dim=1) & k_low).sum()),
            })
        if i in (0, 1):
            first[i+1] = {}
            for key, gain, head_ct in (("q", q, qheads), ("k", k, kheads)):
                weight = tensor(root, index, f"{prefix}{key}_proj.weight")
                if weight.dtype != torch.bfloat16:
                    raise ValueError("Expected direct BF16 weight tensors")
                norm = weight.float().norm(dim=1)
                low = norm < .01
                aligned = low & (gain.flatten() < 1e-6)
                ener = norm.square()
                proj_ener = ener * gain.flatten().square()
                first[i+1][key] = {
                    "rows": len(norm), "norm_row_p50": float(torch.quantile(norm,.5)),
                    "norm_row_p99": float(torch.quantile(norm,.99)), "row_norm_lt_0_01": int(low.sum()),
                    "fraction_raw_square_for_low_rows": float(ener[low].sum() / ener.sum()),
                    "fraction_gain_scaled_square_for_low_rows": float(proj_ener[low].sum() / proj_ener.sum()),
                    "heads_with_median_row_norm_lt_0_01": int((norm.reshape(head_ct,-1).median(1).values<.01).sum()),
                    "low_norm_and_gain_abs_lt_1e_6": int(aligned.sum()),
                    "bf16_weight_sha256": tensor_sha256(weight),
                }
        records.append(rec)
    return records, first


def run():
    matrix_rows, all_gains, summary = [], [], {}
    for name, path in CHECKPOINTS.items():
        root = path.resolve()
        cfg = read(root/"config.json")
        index = read(root/"model.safetensors.index.json")["weight_map"]
        sample = tuple(i for i in SAMPLE if i <= cfg["num_hidden_layers"])
        source = read(root/"source.json")
        losses = []
        for j in sample:
            current = within_row_tails([(str(root), (j,))], PROJECTIONS)
            for row in current:
                row["checkpoint"] = name
                row["row_std_p99_over_p50"] = row["row_std_p99"]/row["row_std_p50"]
            losses.extend(current)
            if j in (1, 2):
                print(name, j, [(x["projection"], x["row_std_p99_over_p50"], x["matrix_energy_gt_3std"],
                                 x["row_scaled_energy_gt_3std"]) for x in current], flush=True)
        g, rows = gain_stats(name, root, cfg, index)
        matrix_rows.extend(losses)
        all_gains.extend(g)
        summary[name] = {
            "model_id": source["repo"], "revision": source["revision"], "source": str(root),
            "source_manifest_sha256": sha256((root/"source.json").read_bytes()).hexdigest(),
            "stat_sampled_layers": sample, "head_count": cfg["num_attention_heads"],
            "key_head_count": cfg["num_key_value_heads"], "layer_count": cfg["num_hidden_layers"],
            "first_two_layer_row_norms": rows, "first_layer_gain_plane_counts": g[0],
            "total_gain_plane_counts": {k: sum(row[k] for row in g) for k in g[0]
                                        if k not in {"checkpoint", "layer", "type"}},
            "tail": {p: {"first": next(x for x in losses if x["layer"]==1 and x["projection"]==p),
                         "later_row_std_ratio_min_median_max": [fn(x["row_std_p99_over_p50"] for x in losses
                                                                      if x["layer"]!=1 and x["projection"]==p)
                                                                 for fn in (min,median,max)],
                         "later_matrix_tail_energy_median": median(x["matrix_energy_gt_3std"] for x in losses
                                                                  if x["layer"]!=1 and x["projection"]==p),
                         "later_row_scaled_tail_energy_median": median(x["row_scaled_energy_gt_3std"] for x in losses
                                                                      if x["layer"]!=1 and x["projection"]==p)}
                     for p in PROJECTIONS},
        }
    table(HERE/"within_row_tails.csv",matrix_rows)
    table(HERE/"gain_planes.csv",all_gains)
    (HERE/"summary.json").write_text(json.dumps({
        "audit": "CPU, direct BF16 tensors converted to FP32 for statistics; zero forward/calibration.",
        "base_audit_script_sha256": sha256((HERE.parent/"recompute.py").read_bytes()).hexdigest(),
        "rope_definition": "Within a 128-axis head, max absolute gain for (i,i+64) at strictly less than the "
                           "threshold. Expanded counts the indexed Q plane and its shared K plane. "
                           "Complete GQA counts a shared K plane only if all associated Q planes also pass.",
        "models": summary,
    },indent=2)+"\n")


if __name__=="__main__":
    torch.set_num_threads(4)
    run()
