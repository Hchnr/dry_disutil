import torch

from scripts.export_olmo31_qk_plane_exchange import exact_softmax_swaps


def test_exact_plane_swap_keeps_added_query_key_cross_term():
    query = torch.tensor([[[1.0, 0.0, 2.0, 0.0], [-1.0, 0.0, 0.5, 0.0]]])
    key = torch.tensor([[[2.0, 0.0, -1.0, 0.0], [0.5, 0.0, 2.0, 0.0]]])
    full_query = torch.tensor([[[1.0, 1.0, 2.0, -1.0], [-1.0, 2.0, 0.5, 1.5]]])
    full_key = torch.tensor([[[2.0, 0.5, -1.0, 2.0], [0.5, -2.0, 2.0, 1.0]]])
    z = {"q": query, "k": key, "restoreq": full_query, "restorek": full_key}
    scale = 0.5
    logits = (query @ key.transpose(1, 2)) * scale
    logits[:, 0, 1] = -torch.inf
    target_logits = (full_query @ full_key.transpose(1, 2)) * scale
    target_logits[:, 0, 1] = -torch.inf
    teacher = target_logits.softmax(-1)
    value_adjoint = torch.tensor([[[0.3, -0.7], [0.5, 0.8]]])

    actual = exact_softmax_swaps(z, logits, teacher, value_adjoint, scale, 0, [(1, 0)])[0]
    q_only = full_query[..., [1, 3]]
    k_only = full_key[..., [1, 3]]
    new_logits = (q_only @ k_only.transpose(1, 2)) * scale
    new_logits[:, 0, 1] = -torch.inf
    expected_action = ((new_logits.softmax(-1) - logits.softmax(-1)) * value_adjoint).sum()
    log_ratio = (new_logits.log_softmax(-1) - logits.log_softmax(-1)).nan_to_num()
    expected_kl_gain = (teacher * log_ratio).sum(-1).mean()

    torch.testing.assert_close(actual, torch.stack((expected_action, expected_kl_gain)).double(), atol=1e-6, rtol=1e-6)
