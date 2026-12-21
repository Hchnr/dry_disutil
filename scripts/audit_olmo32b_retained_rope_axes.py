"""Measure which of the physically stored 32B Q/K axes still affect a score."""

from pathlib import Path

import olmo32b_vocab_context_metric as experiment
from score_sharded_olmo_qk import TensorShards, source_index
import torch

REPORT = experiment.REPORT / "rank_reallocation/retained_rope_axes.json"
THRESHOLDS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def planes(weight, shape):
    rows = weight.reshape(*shape, 128)
    return torch.stack((rows[..., :64], rows[..., 64:]), dim=-1)


@torch.inference_mode()
def audit():
    folder = experiment.OUT / "static_refit"
    source = experiment.base.SOURCE
    manifest = experiment.base.read(folder / "overlay.json")
    plans = manifest["projections"]
    counts, records = {str(x): 0 for x in THRESHOLDS}, []
    with TensorShards(source, source_index(source)) as checkpoint:
        for i, (query, key) in enumerate(zip(plans["q"], plans["k"], strict=True)):
            prefix = f"model.layers.{i}.self_attn."
            qgain = checkpoint.weight(prefix + "q_norm.weight").abs().float()
            kgain = checkpoint.weight(prefix + "k_norm.weight").abs().float()
            qkeep, kkeep = torch.zeros_like(qgain, dtype=torch.bool), torch.zeros_like(kgain, dtype=torch.bool)
            qkeep[query["keep"]], kkeep[key["keep"]] = True, True
            qlive, klive = planes(qkeep, (8, 5)), planes(kkeep, (8,))
            qgain, kgain = planes(qgain, (8, 5)), planes(kgain, (8,))
            q_signal = qlive & qgain.ne(0)
            k_signal = klive & kgain.ne(0)
            q_unused = qlive & ~k_signal.any(-1)[:, None, :, None]
            k_unused = klive & ~q_signal.any((1, 3))[:, :, None]
            product = qgain * (kgain * klive).amax(-1)[:, None, :, None]
            for threshold in THRESHOLDS:
                counts[str(threshold)] += int((qlive & ~q_unused & (product <= threshold)).sum())
            k_rows = k_unused.permute(0, 2, 1).reshape(-1)
            k_weight = checkpoint.weight(prefix + "k_proj.weight").float()
            relative = float(k_weight[k_rows].square().sum() / k_weight.square().sum())
            records.append({"layer": i + 1, "stored_q_axes_without_key_plane": int(q_unused.sum()),
                            "stored_k_axes_without_any_group_query_plane": int(k_unused.sum()),
                            "dormant_k_axis_fraction_of_original_k_weight_energy": relative})
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    experiment.shared.save(REPORT, {
        "bundle_sha256": experiment.shared.sha256(folder / experiment.MANIFEST),
        "source_sha256": experiment.shared.sha256(source / "source.json"),
        "count_disconnected_stored_q": sum(row["stored_q_axes_without_key_plane"] for row in records),
        "count_disconnected_stored_k": sum(row["stored_k_axes_without_any_group_query_plane"] for row in records),
        "retained_q_by_gain_times_max_partner_gain": counts,
        "layers": records,
        "scope": "Direct effect on an attention score at fixed denominator. These rows still contribute to RMS. "
                 "The gain-product count is a weight diagnostic, not a model error bound.",
    })


if __name__ == "__main__":
    audit()
