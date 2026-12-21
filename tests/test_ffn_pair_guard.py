import torch

from drydistill.ffn_pair_guard import local_pair_gradient, projected_grams, projected_pair_update


def test_pair_gradient_matches_two_normalizations():
    torch.manual_seed(18)
    raw, skip, post, final, pairs = [torch.randn((3, 5), dtype=torch.double) for _ in range(5)]
    eps_post, eps_final = .17, .2
    raw.requires_grad_()
    residual = skip + post * raw / (raw.square().mean(-1, keepdim=True) + eps_post).sqrt()
    output = torch.sum(pairs * final * residual / (residual.square().mean(-1, keepdim=True) + eps_final).sqrt())
    actual = local_pair_gradient(raw, skip, post, final, pairs, eps_post, eps_final)
    torch.testing.assert_close(actual, torch.autograd.grad(output, raw)[0])


def test_pair_product_constraints_can_coexist_on_the_same_input():
    features = torch.tensor([[1., 3.], [1., 3.]])
    broad = torch.tensor([[0., 1.]])
    readout = torch.eye(2)
    targets = torch.tensor([2., 0.])
    x, projected, norms = projected_grams(features, broad, 0.)
    edit = projected_pair_update(x, projected, norms, readout, targets, 0.)
    torch.testing.assert_close(edit @ broad.T, torch.zeros(2, 1))
    torch.testing.assert_close(torch.diag(features @ edit.T), targets)
