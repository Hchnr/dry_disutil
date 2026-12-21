from pathlib import Path

import torch


def test_greedy_group_order_uses_selected_channel_interactions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from olmo32b_ffn_group_profiles import greedy_indices, prefix_cost

    features = torch.tensor([[1.0, 0.0], [1.05, 0.1], [-1.2, 0.4], [0.2, 1.5]], dtype=torch.double)
    gram = features @ features.T
    order = greedy_indices(gram, len(gram))
    assert order[:2].tolist() == [0, 2]
    selected = []
    for observed in order.tolist():
        candidates = [i for i in range(len(gram)) if i not in selected]
        objective = {}
        for candidate in candidates:
            subset = selected + [candidate]
            block = gram[subset][:, subset]
            objective[candidate] = (0.5 * block.sum() + 0.5 * block.diagonal().sum()).item()
        assert observed == min(candidates, key=objective.__getitem__)
        selected.append(observed)
    expected = [0.0]
    for i in range(1, len(gram) + 1):
        prefix = order[:i]
        block = gram[prefix][:, prefix]
        expected.append(float(0.5 * block.sum() + 0.5 * block.diagonal().sum()))
    torch.testing.assert_close(prefix_cost(gram[order][:, order]), torch.tensor(expected, dtype=torch.double))
