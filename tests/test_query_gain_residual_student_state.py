from contextlib import nullcontext
from pathlib import Path
from runpy import run_path

import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = self.k_proj = self.q_norm = self.k_norm = self.v_proj = nn.Identity()

    def forward(self, hidden_states, position_embeddings):
        return self.v_proj(hidden_states) + 1


class StudentBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in self.layers:
            layer.self_attn = Attention()

    def forward(self, input_ids, use_cache):
        hidden = input_ids[..., None].float()
        for layer in self.layers:
            hidden = layer.self_attn(hidden_states=hidden, position_embeddings=None)
        return hidden


def test_dense_qk_uses_real_student_trajectory_for_both_layers(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    capture = run_path(str(scripts / "query_gain_residual_student_state.py"))["capture_student"]

    def measure(_layer, state, hidden, _position, compact, _begin, _chunk, _updated):
        assert torch.equal(state["q"], hidden + 100)
        assert torch.equal(state["k"], hidden - 100)
        assert torch.equal(state["v"], hidden)
        assert torch.equal(compact[0](hidden), hidden)
        return hidden.mean()

    monkeypatch.setitem(capture.__globals__, "layer_measure", measure)
    monkeypatch.setitem(capture.__globals__, "olmo_layer_rope", lambda model: nullcontext())
    student = nn.Module()
    student.model = StudentBody()
    student.device = torch.device("cpu")
    dense = [(lambda x: x + 100, lambda x: x - 100, nn.Identity(), nn.Identity())] * 2
    observed = capture(student, [1, 2], dense, {"tail_queries": 1, "query_chunk": 1})
    assert observed.tolist() == [1.5, 2.5]
