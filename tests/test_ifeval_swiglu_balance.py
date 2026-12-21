from scripts.ifeval_swiglu_balance import measure_training_coverage


def test_format_coverage_does_not_substitute_a_held_item_for_missing_training():
    items = [
        {"id": "s1", "kind": "square", "group": "if_fit"},
        {"id": "s2", "kind": "square", "group": "if_fit"},
        {"id": "a1", "kind": "angle", "group": "if_fit"},
        {"id": "a2", "kind": "angle", "group": "if_fit"},
        {"id": "p", "kind": "square", "group": "if_probe"},
    ]
    valid = {"score": {"exact_format": True, "eos": True}, "tokens": [1, 2, 3, 4, 5]}
    missing = {"score": {"exact_format": False, "eos": True}, "tokens": [9, 5]}
    responses = {item["id"]: valid for item in items}
    responses["s2"] = missing
    coverage = measure_training_coverage(items, responses, 2)
    assert coverage["exact_fit_counts"] == {"square": 1, "angle": 2}
    assert not coverage["balanced_fit_ready"]
    coverage = measure_training_coverage(items, {**responses, "s2": valid}, 2)
    assert coverage["positions_by_format"] == {"square": 10, "angle": 10}
    assert coverage["balanced_fit_ready"]
