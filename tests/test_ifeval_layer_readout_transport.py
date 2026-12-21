import torch

from scripts.ifeval_layer_readout_transport import fit_transport, fold_head


def test_signed_transport_protects_guard_states_and_selected_bf16_head_rows():
    student = torch.eye(3)[:2].bfloat16()
    teacher = torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, -2.0]]).bfloat16()
    guards = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).bfloat16()
    basis, coefficients, guard_rank, _ = fit_transport(student, teacher, guards, 1, 0.01, 1e-6)
    assert guard_rank == 2
    torch.testing.assert_close(guards.double() @ coefficients.T, torch.zeros((2, 1), dtype=torch.float64))
    shifts = student.double() @ coefficients.T @ basis.T
    assert shifts[0, 2] > 1.9
    assert shifts[1, 2] < -1.9

    head = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 2.0], [0.0, 0.0, -3.0]]).bfloat16()
    original = head.clone()
    folded = fold_head(head, basis, coefficients, [0, 2], "cpu")
    assert torch.equal(folded[[0, 2]].view(torch.uint8), head[[0, 2]].view(torch.uint8))
    assert torch.equal(head, original)
    torch.testing.assert_close(
        folded[1], (head[1].double() + (head[1].double() @ basis) @ coefficients).bfloat16()
    )
