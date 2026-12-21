"""Test the only prospective token divergence with the actual row and a fixed state."""

from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo3_paired_loop_generalization as panel
from scripts.ifeval_run import sha, verify, write_json


OUTCOME = panel.REPORT / "first_divergence.json"


@torch.inference_mode()
def run():
    prior, merge = panel.prior, panel.merge
    plan, comparison = panel.freeze(), prior.pinned(panel.RESULT)
    events = [(int(shape[-1]), row) for shape, records in comparison["changed_first_actions"].items()
              for row in records]
    (shape, event), = events
    if shape != 1:
        raise ValueError("This diagnostic is for the single-line paired divergence")
    case_index = plan["cases"].index(event["id"])
    case = prior.READ(panel.CASES)[case_index]
    baseline = panel.parent.ROLE
    before, after = plan["models"][baseline], prior.READ(merge.MODEL)
    pins = {str(p): sha(p) for p in (Path(__file__), panel.RESULT, panel.LOCK, panel.JOIN, merge.MODEL)}
    paths = []
    with patch.multiple(panel.runner, REPORT=panel.REPORT, WORK=panel.WORK):
        for role in (baseline, merge.ROLE):
            raw, receipt = panel.runner.raw_paths(role, shape)
            verify(raw, prior.READ(receipt)["raw_sha256"])
            pins[str(receipt)] = sha(receipt)
            paths.append(merge.original.first.tokens_of(prior.READ(raw)["rows"][case_index]))
    offset = event["offset"]
    old, new = paths
    if old[:offset] != new[:offset] or [old[offset], new[offset]] != event["actions"]:
        raise ValueError("The actual generated action prefix does not match the sealed divergence")
    row, = prior.pinned(merge.REQUIREMENTS)["editable"]
    tasks = [{"id": event["id"], "input_ids": case["input_ids"], "kind": "preserve",
              "target": [*old[:offset + 1], plan["stops"][0]]}]
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, _ = prior.model({"models": {baseline: before}}, baseline, device)
        head = net.lm_head
        original, modified = (prior.head_rows(role, [row])[0].to(device) for role in (before, after))
        if not torch.equal(head.weight[row], original):
            raise ValueError("Physical baseline output-row validation failed")
        steps, _, _, _ = merge.native.capture(
            net, plan | {"calibration": [{"cohort": "first_divergence_b1", "rows": tasks}]},
            torch.tensor([row], device=device), allow_conflicts=True)
        step = steps[offset]
        exact_before = torch.equal(head(step.hidden), step.loaded_logits)
        head.weight[row].copy_(modified)
        try:
            changed = head(step.hidden)
        finally:
            head.weight[row].copy_(original)
        exact_after = torch.equal(head(step.hidden), step.loaded_logits)
    a, b = step.loaded_logits[0, -1], changed[0, -1]
    different = (a.view(torch.int16) != b.view(torch.int16)).nonzero().flatten().tolist()
    winners = [int(a.argmax()), int(b.argmax())]
    result = {"pins": pins, "gpu": plan["gpu"], "event": event, "edited_row": row,
              "aa_exact": [exact_before, exact_after], "different_ids": different,
              "winners": winners, "scores": {str(token): [float(a[token]), float(b[token])]
                                           for token in (*event["actions"], row)},
              "reproduces_observed_switch": exact_before and exact_after and winners == event["actions"]}
    write_json(OUTCOME, result)
    print({key: val for key, val in result.items() if key != "pins"}, flush=True)


if __name__ == "__main__":
    run()
