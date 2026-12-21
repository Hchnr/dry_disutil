import torch

from scripts.eval_olmo3_causal_late_margin_long_math import prefix_parity
from scripts.olmo3_causal_late_margin_fit import pull_back
from scripts.olmo3_causal_late_margin_probe import ForcedFirstActions


def make_branch(dose):
    active = ForcedFirstActions.__new__(ForcedFirstActions)
    active.item = {"pivot": 2, "common": [7, 11], "old_token": 13, "teacher_tokens": [17, 19, 23]}
    active.dose = dose
    active.offset = 0
    active.path = []
    active.executed = []
    active.native = None
    return active


def test_only_verified_natural_fork_accepts_the_teacher_actions():
    branch = make_branch(3)
    assert [branch.choose(q) for q in (7, 11, 13, 28, 29, 30)] == [7, 11, 17, 19, 23, 30]
    assert branch.native == 13
    assert branch.executed == [17, 19, 23]
    for actions in ((7, 12, 13, 28), (7, 11, 14, 28)):
        branch = make_branch(1)
        assert [branch.choose(q) for q in actions] == list(actions)
        assert not branch.executed


def test_two_rms_pullbacks_match_exact_autograd_gradient():
    gen = torch.Generator().manual_seed(311)
    residual, down, post_gain, final_gain, margin = [
        torch.randn(17, generator=gen, dtype=torch.float64) for _ in range(5)
    ]
    e1, e2 = 1e-5, 1e-6
    tracked = down.clone().requires_grad_()
    inner = tracked * torch.rsqrt(tracked.square().mean() + e1) * post_gain + residual
    output = inner * torch.rsqrt(inner.square().mean() + e2) * final_gain
    expected, = torch.autograd.grad(output @ margin, tracked)
    got = pull_back(pull_back(margin, inner, final_gain, e2), down, post_gain, e1)
    torch.testing.assert_close(expected, got)


def test_budget_replay_scores_only_the_witnessed_prefix_and_respects_early_eos():
    class CharacterTokenizer:
        def decode(self, tokens, skip_special_tokens):
            assert not skip_special_tokens
            return "".join(map(chr, tokens))

    case, tokenizer = {"gold": "7"}, CharacterTokenizer()
    first = list(map(ord, r"\boxed{7}"))
    continued = first + list(map(ord, "\n" + r"\boxed{8}"))
    old = {"tokens": first, "finish": "length", "correct": True, "strict": False, "score": "7"}
    new = {"tokens": continued, "finish": "eos", "correct": False, "strict": False, "score": "8"}
    assert prefix_parity(case, old, new, len(first), tokenizer)["parity"]

    ended = old | {"finish": "eos", "strict": True}
    assert prefix_parity(case, ended, ended, len(first) + 1, tokenizer)["parity"]
    assert not prefix_parity(case, ended, new, len(first) + 1, tokenizer)["parity"]
