import torch

from scripts.analyze_olmo3_prefix_cross_batch import fork, vectors
from scripts.eval_olmo3_prefix_cross_batch import WitnessDecoder, first_action


def test_first_visible_fork_treats_eos_as_a_terminating_action():
    ends = {"tokens": [4, 9], "finish": "eos"}
    continues = {"tokens": [4, 9, 5], "finish": "length"}
    assert fork(ends, continues) == 2
    assert fork(ends, ends | {"eos_id": 22}) is None
    assert first_action(ends, 2, [22, 23]) == (22, 23)
    assert first_action(ends | {"eos_id": 23}, 2, [22, 23]) == (23,)


def test_witness_retains_first_disagreement_and_actual_eos():
    trace = WitnessDecoder.__new__(WitnessDecoder)
    trace.active = ["tiny"]
    trace.offset = [0]
    trace.previous = [None]
    trace.stops = [5, 6]
    trace.cap = 8
    trace.references = {"b8": {"tiny": {"tokens": [2, 4], "finish": "eos"}}}
    trace.requests = {}
    trace.forks = {"b8": {}}
    trace.snapshots = {}
    trace.eos = {}
    logits = torch.zeros(8, dtype=torch.bfloat16)
    trace.witness(0, 2, logits)
    trace.offset[0] = 1
    trace.witness(0, 3, logits)
    trace.offset[0] = 2
    trace.witness(0, 5, logits)
    assert trace.forks["b8"]["tiny"] == {"offset": 1, "winner": 3, "reference_allowed": [4]}
    assert trace.eos == {"tiny": 5}
    assert trace.active == [None]
    assert set(trace.snapshots) == {"tiny@0", "tiny@1"}


def test_paired_logits_measure_actual_winner_margin_and_ulps():
    a = torch.tensor([1.0, 1 + 2**-7, 0.5, 2.0], dtype=torch.bfloat16)
    b = torch.tensor([1.0, 2.0, 0.5, 2 - 2**-7], dtype=torch.bfloat16)
    m = vectors(a, b)
    assert (m["left_winner"], m["right_winner"]) == (3, 1)
    assert m["left_winner_over_other"] == 1 - 2**-7
    assert m["right_winner_over_other"] == 2**-7
    assert m["bit_differ_fraction"] == 0.5
    assert m["logit_max_abs"] == 1 - 2**-7
