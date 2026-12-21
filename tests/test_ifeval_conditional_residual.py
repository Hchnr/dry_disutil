import torch

from scripts.ifeval_conditional_residual import residual_fit, strict_instruction


def test_conditional_residual_solves_a_signed_weight_mapping():
    x = torch.eye(2).bfloat16()
    y = torch.tensor([[1.0, 3.0, 2.0], [2.0, -1.0, 0.5]])
    update = residual_fit(x, y, 0.05)
    torch.testing.assert_close(x.float() @ update.float().T, y / 1.05, atol=0.01, rtol=0)


def test_strict_instruction_checks_content_and_complete_response_structure():
    assert strict_instruction('{"Grove":"mossy"}', {"kind": "json", "expected": {"Grove": "mossy"}})
    assert not strict_instruction('Sure! {"Grove":"mossy"}', {"kind": "json", "expected": {"Grove": "mossy"}})
    spec = {"kind": "numbered", "values": [["oil", "hinge"], ["paint", "rail"]]}
    assert strict_instruction("1. Oil the hinge\n2. Paint the rail", spec)
    assert not strict_instruction("1. Paint the rail\n2. Oil the hinge", spec)
    assert not strict_instruction("1. Oil the hinge\n2. Paint the rail\nThank you.", spec)
