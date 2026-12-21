"""Measure BF16 gain distributions directly from the qualified parent checkpoint."""

from collections import defaultdict

import numpy as np
import torch

from scripts import olmo32b_exact_gain_codebooks as pack


def describe(name, weight):
    if weight.dtype != torch.bfloat16 or weight.ndim != 1 or not weight.isfinite().all():
        raise ValueError(f"Expected a finite one-dimensional BF16 gain for {name}")
    raw = weight.view(torch.int16).numpy().view(np.uint16)
    bits, counts = np.unique(raw, return_counts=True)
    order = np.argsort(counts)
    values = weight.float().numpy()
    abs_p05, abs_p50, abs_p95 = np.quantile(np.abs(values), (0.05, 0.50, 0.95))
    highest = int(order[-1])
    exponent_bits = (raw >> 7) & 0xff
    exponent_counts = np.bincount(exponent_bits.astype(np.int64))
    mode = torch.tensor([bits[highest]], dtype=torch.uint16).view(torch.bfloat16).item()
    return {
        "positions": len(raw),
        "distinct_bit_patterns": len(bits),
        "modal_value": mode,
        "modal_fraction": float(counts[highest] / len(raw)),
        "top16_fraction": float(counts[order[-16:]].sum() / len(raw)),
        "top_exponent_fraction": float(exponent_counts.max() / len(raw)),
        "abs_p05": float(abs_p05),
        "abs_p50": float(abs_p50),
        "abs_p95": float(abs_p95),
        "abs_p95_over_p05": float(abs_p95 / abs_p05) if abs_p05 else None,
        "zero_fraction": float(np.count_nonzero(values == 0) / len(raw)),
        "negative_fraction": float(np.count_nonzero(values < 0) / len(raw)),
    }


def run():
    torch.set_num_threads(2)
    groups = defaultdict(dict)
    for shard, names in sorted(pack.grouping(pack.PARENT).items()):
        with pack.rows.safe_open(pack.PARENT / shard, framework="pt", device="cpu") as source:
            for name in names:
                if name in pack.AUXILIARY:
                    continue
                group = name.rsplit(".", 2)[-2]
                groups[group][name] = describe(name, source.get_tensor(name))

    summary = {}
    for group, records in sorted(groups.items()):
        columns = list(records.values())
        stats = {
            "vectors": len(columns),
            "positions": sum(row["positions"] for row in columns),
            "distinct_bit_patterns": sum(row["distinct_bit_patterns"] for row in columns),
        }
        for metric in (
            "modal_fraction", "top16_fraction", "top_exponent_fraction", "abs_p50",
            "abs_p95_over_p05", "zero_fraction", "negative_fraction",
        ):
            measured = [row[metric] for row in columns if row[metric] is not None]
            stats[f"median_{metric}"] = float(np.median(measured)) if measured else None
        summary[group] = stats
    pack.shared.save(pack.REPORT / "gain_distribution.json", {
        "parent_index_sha256": pack.shared.sha256(pack.PARENT / pack.first.INDEX),
        "parent_manifest_sha256": pack.shared.sha256(pack.PARENT / pack.MANIFEST),
        "audit_code_sha256": pack.shared.sha256(__file__),
        "scope": "All normalization gain vectors in the qualified physical parent, including vectors "
                 "excluded from packing. Q/K covers the physically stored active gains. The three "
                 "additional input and output vectors used in the codebook experiment are excluded.",
        "summary": summary,
        "vectors": dict(groups),
    })
    print(summary, flush=True)


if __name__ == "__main__":
    run()
