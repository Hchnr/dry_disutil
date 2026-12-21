"""Census OLMo query/key gain thresholds without loading a model or a corpus."""

import argparse
import csv
import json
from pathlib import Path

from safetensors import safe_open

DEFAULT_CUTOFFS = (1e-6, .001, .003, .01, .03, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .7, .8)


def scan(source, thresholds):
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(index.values()))
    gains = {}
    for shard in shards:
        with safe_open(source / shard, framework="pt", device="cpu") as file:
            keys = file.keys()
            for key in keys:
                if key.endswith(("q_norm.weight", "k_norm.weight")):
                    gains[key] = file.get_tensor(key).float().abs()

    records = []
    for shard in shards:
        with safe_open(source / shard, framework="pt", device="cpu") as file:
            keys = file.keys()
            for key in keys:
                if not key.endswith(("q_proj.weight", "k_proj.weight")):
                    continue
                gain = gains[key.replace("_proj", "_norm")]
                matrix = file.get_tensor(key).float()
                energy = matrix.square().sum(-1).double()
                weighted = energy * gain.double().square()
                total, total_weighted = float(energy.sum()), float(weighted.sum())
                layer = int(key.split(".")[2]) + 1
                projection = key.split(".")[-2][0]
                for threshold in thresholds:
                    mask = gain < threshold
                    count = int(mask.sum())
                    records.append({
                        "layer": layer, "projection": projection, "gain_cutoff": threshold,
                        "removed_rows": count, "original_rows": len(gain),
                        "net_parameters_rank_one": max(0, count - 1) * matrix.shape[1],
                        "removed_raw_energy": float(energy[mask].sum()), "all_raw_energy": total,
                        "removed_gain_weighted_energy": float(weighted[mask].sum()),
                        "all_gain_weighted_energy": total_weighted,
                    })
    return sorted(records, key=lambda row: (row["gain_cutoff"], row["projection"], row["layer"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/frontier_gain_scan.csv"))
    parser.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_CUTOFFS)
    args = parser.parse_args()
    rows = scan(args.source, args.thresholds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for cutoff in sorted(set(args.thresholds)):
        pair = [row for row in rows if row["gain_cutoff"] == cutoff]
        count = sum(row["removed_rows"] for row in pair)
        params = sum(row["net_parameters_rank_one"] for row in pair)
        raw = sum(row["removed_raw_energy"] for row in pair) / sum(row["all_raw_energy"] for row in pair)
        weighted = sum(row["removed_gain_weighted_energy"] for row in pair) / sum(row["all_gain_weighted_energy"] for row in pair)
        print(f"{cutoff:g}  rows {count:,}  params {params:,}  raw {100*raw:.5f}%  gain-weighted {100*weighted:.7f}%")


if __name__ == "__main__":
    main()
