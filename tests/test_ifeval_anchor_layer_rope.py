import numpy as np
import torch

from scripts.ifeval_anchor_layer_rope import PLAN, aliases, protected_step, read_json
from scripts.report_ifeval_anchor_layer_rope import decision, paired_summary


def test_projected_update_preserves_its_norm_and_removes_protected_direction():
    code = torch.tensor([[3.0, 0], [0, 1.0]])
    update = torch.tensor([[2.0, 2.0], [0, 1.0]])
    projected, basis, scale = protected_step(code, update, rank=1, oversample=1, power=2)
    torch.testing.assert_close(projected.norm(), update.norm())
    torch.testing.assert_close(projected @ basis, torch.zeros(2, 1), atol=1e-6, rtol=0)
    assert scale > 1


def test_anchor_gate_rejects_code_and_instruction_regressions_despite_math_recovery():
    plan = read_json(PLAN)
    names = [*aliases(plan), *plan["candidates"]]
    counts = {
        "gsm_diag": [18, 10, 11, 17, 18, 15],
        "mbpp_diag": [13, 11, 14, 14, 12, 15],
        "ifeval_direct": [20, 100, 80, 40, 43, 60],
    }
    matrices = {
        task: np.array(
            [[i < count for i in range(plan["diagnostics"][task])] for count in values], dtype=float
        )
        for task, values in counts.items()
    }
    paired = paired_summary(names, matrices, plan)
    floors, outcomes, selected = decision(names, matrices, paired, plan)
    assert floors == {"gsm_diag": 17, "mbpp_diag": 14, "ifeval_direct": 28}
    assert [r["joint_pass"] for r in outcomes] == [True, False, False]
    assert selected == plan["candidates"][0]
