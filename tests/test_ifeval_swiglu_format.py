import torch

from scripts.ifeval_swiglu_format import answer, fit_gate_up


def test_swiglu_payload_puts_up_directions_outside_protected_inputs():
    positive = torch.tensor([[0.0, 1.0, 1.0], [0.0, 2.0, -1.0]])
    protected = torch.tensor([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    cfg = {
        "gate_signed_target": 3.0,
        "gate_ridge": 0.02,
        "protected_singular_cutoff": 1e-6,
        "selected_channels": 2,
    }
    gate, up, rank = fit_gate_up(positive, protected, cfg)
    assert rank == 1
    assert (positive @ gate.float().T > 2).all()
    assert (protected @ gate.float().T < 0).all()
    torch.testing.assert_close(protected @ up.float().T, torch.zeros((2, 2)))
    torch.testing.assert_close(
        (positive @ up.float().T).square().mean(0).sqrt(), torch.ones(2), atol=0.01, rtol=0
    )


def test_natural_format_requires_exact_answer_and_an_actual_stop():
    class Tokenizer:
        def decode(self, ids, *, skip_special_tokens):
            return "".join({1: "<", 2: "FERN", 3: ">", 4: "Extra"}[token] for token in ids)

    tok = Tokenizer()
    assert answer(tok, [1, 2, 3, 9], [9], "<FERN>")["exact_format"]
    assert not answer(tok, [1, 2, 3], [9], "<FERN>")["exact_format"]
    assert not answer(tok, [1, 2, 3, 4, 9], [9], "<FERN>")["exact_format"]
