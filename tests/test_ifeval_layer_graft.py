from scripts.ifeval_layer_graft import match_spread, pick_pair


def test_spread_matches_layer_count_attention_types_and_physical_displacement():
    pairs, rejected = match_spread(
        [(0, 2), (2, 4)],
        [1.0, 2.0, 1.0, 2.0],
        ["sliding_attention", "full_attention"] * 2,
        k=1,
        max_error=0,
    )
    assert not rejected
    for record in pairs.values():
        assert record["spread"] == [0, 3]
        assert record["relative_bf16_difference"] == 0
        assert record["full_attention_layers_per_model"] == 1


def test_selection_does_not_use_probe_and_keeps_the_code_guard():
    plan = {
        "anchor": "code",
        "fit_code_cost_ceiling_nats_per_token_vs_code": 0.1,
        "fallback_code_cost_weight": 1.0,
    }
    scores = {
        "code": {"fit_code": 0.3},
        "first/contiguous": {"fit_code": 0.39, "fit_instruction": 1.6, "probe_instruction": 9},
        "second/contiguous": {"fit_code": 0.41, "fit_instruction": 1.4, "probe_instruction": 0},
    }
    assert pick_pair(plan, scores, ["first", "second"]) == ("first", ["first"], False)
    plan["fit_code_cost_ceiling_nats_per_token_vs_code"] = 0
    assert pick_pair(plan, scores, ["first", "second"]) == ("second", [], True)
