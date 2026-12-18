"""Audit whether allocation differs at all from fixed and randomized slot counts."""

from pathlib import Path
import csv
import json

import numpy as np


def main():
    path = Path("reports/f")
    path.mkdir(exist_ok=True, parents=True)
    records = {
        name: json.loads((Path("artifacts/f") / name / "fusion.json").read_text())
        for name in ("allocate", "pair", "random", "mean")
    }
    active = records["allocate"]
    equality = {}
    for name, other in records.items():
        equality[name] = {
            "identical_weights": other["shards"] == active["shards"],
            "identical_config": other["extra_files"]["config.json"] == active["extra_files"]["config.json"],
            "matching_shards": sum(v == other["shards"].get(k) for k, v in active["shards"].items()),
            "shards": len(active["shards"]),
        }
    rows = []
    for layer in active["layers"]:
        with np.load(layer["mapping"]) as data:
            restore = float(data["one"].max())
            release = float((data["zero"] - data["one"]).min())
            rows.append(
                dict(
                    layer=layer["layer"] + 1,
                    doubled=layer["doubled"],
                    dropped=layer["dropped"],
                    max_benefit=restore,
                    min_cost=release,
                    upper_ratio=restore / release if release > 0 else None,
                    pair_correlation_median=layer["pair_correlation_median"],
                )
            )
    if not rows or len(rows) != 32:
        raise ValueError("Expected 32 layers")
    with (path / "exchange.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (path / "identity.json").write_text(json.dumps(equality, indent=2) + "\n")
    print(equality)
    print("exchange count", sum(row["doubled"] for row in rows))


if __name__ == "__main__":
    main()
