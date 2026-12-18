"""M0 reporting uses saved statistics and never needs a model or GPU."""

import importlib.util
from pathlib import Path

import pytest

location = Path(__file__).resolve().parents[1] / "scripts" / "stats_report.py"
spec = importlib.util.spec_from_file_location("stats_report", location)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_projection_summary_preserves_distinct_estimands():
    stats = dict(
        mean=0.2,
        rms=2,
        abs_quantiles=[1, 2.4, 3],
        top1_energy=0.1,
        mean_abs_bias=0.3,
        p95_over_median_energy=1.4,
        positive=0.5,
    )
    measurement = dict(
        a=dict(stats, head_rms=[0.5, 1.2]),
        b=dict(stats, head_rms=[0.6, 1.1]),
        relative=0.2,
        channel_corr=0.8,
        shuffled_corr=-0.1,
        top_overlap=0.7,
        doc_rms_a=[1.0, 2.0, 3.0],
        doc_rms_b=[2.0, 3.5, 5.0],
        rms_delta_b_a_ci=[1.5, 1.1, 1.9],
    )
    rows, heads = report.module_tables(5, "code_replication", {"heads": measurement})
    assert rows[0]["site"] == "heads" and rows[0]["layer"] == 5
    assert rows[0]["a_abs_p95"] == 2.4 and rows[0]["b_abs_p99"] == 3
    assert rows[0]["a_doc_rms_sd"] == 1.0 and rows[0]["b_doc_rms_sd"] == 1.5
    assert rows[0]["rms_b_minus_a"] == 1.5 and rows[0]["ci_high"] == 1.9
    assert [h["head"] for h in heads] == [1, 2]
    assert heads[1]["rms_b_minus_a"] == pytest.approx(-0.1)
    assert heads[1]["domain"] == "code" and heads[1]["split"] == "replication"
    measurement["a"]["head_rms"].pop()
    with pytest.raises(ValueError):
        report.module_tables(5, "code_replication", {"heads": measurement})


def test_equivalence_keeps_matching_separate_from_reconstruction():
    meta = dict(
        models=["olmo-math", "olmo-code", "olmo-base"],
        config=dict(relative_fp32_mlp_tolerance=1e-5, relative_bf16_logit_tolerance=0.05, bootstrap=2000),
        control=dict(checkpoint="olmo-math", repeat_rel=0, reload_rel=0, permutation_rel=0.02),
    )
    local = dict(
        permuted_relative=1e-7,
        expanded_relative=1e-8,
        restored_relative=0.0,
        auto_match_rate=1.0,
        matched_activation_relative=0.0,
    )
    layers = [{"index": i} for i in range(1, 5)]
    for i in (1, 2, 4):
        layers[i - 1]["control"] = local.copy()
    layers[1]["control"]["auto_match_rate"] = 0.95
    checks = report.controls("olmo", meta, layers)
    assert checks["bf16_logits"]["permutation_pass"]
    assert checks["fp32_mlp"]["known_mapping_pass"]
    assert not checks["fp32_mlp"]["auto_match_pass"]
    assert "post_ffn" in checks["sites"]
    del layers[3]["control"]
    with pytest.raises(ValueError, match="Missing"):
        report.controls("olmo", meta, layers)
