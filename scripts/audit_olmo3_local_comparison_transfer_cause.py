"""Check whether the only edited readout row caused the fresh paired first divergence."""

from pathlib import Path

import torch

from scripts import eval_olmo3_local_comparison_transfer as panel
from scripts.ifeval_run import sha, verify, write_json


prior, candidate = panel.prior, panel.candidate
OUTCOME = panel.REPORT / "same_state_cause.json"


@torch.inference_mode()
def run():
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    plan = panel.freeze()
    pairs = prior.pinned(panel.RESULT)
    editable, = prior.pinned(candidate.REQUIREMENTS)["editable"]
    case_book = prior.READ(panel.CASES)
    roles = {panel.BASE: plan["models"][panel.BASE], candidate.ROLE: prior.READ(candidate.MODEL)}
    pins = {str(path): sha(path) for path in (
        Path(__file__), panel.RESULT, panel.LOCK, panel.JOIN, candidate.MODEL, panel.incumbent.MODEL)}
    results = {}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, _ = prior.model({"models": roles}, panel.BASE, device)
        head = net.lm_head
        original, modified = (prior.head_rows(roles[role], [editable])[0].to(device) for role in roles)
        if not torch.equal(head.weight[editable], original):
            raise ValueError("The cold-loaded baseline has an unexpected head row")
        for shape in plan["shapes"]:
            key = f"B{shape}"
            record, = pairs["first_changed_actions"][key]
            if not record["touches_edited"]:
                raise ValueError("The reported action does not include the physical row")
            offset, case_id = record["offset"], record["id"]
            case_index = plan["cases"].index(case_id)
            start = case_index - case_index % shape
            batch = case_book[start:start + shape]
            lane = case_index - start
            raw = []
            for role, registration in ((panel.BASE, panel.LOCK), (candidate.ROLE, panel.JOIN)):
                name = f"{role}_b{shape}.json"
                path, receipt = panel.WORK / name, panel.REPORT / name
                evidence = prior.READ(receipt)
                verify(path, evidence["raw_sha256"])
                verify(registration, evidence["registration_sha256"])
                pins[str(receipt)] = sha(receipt)
                raw.append(prior.READ(path)["rows"][start:start + shape])
            old, new = [candidate.first.tokens_of(records[lane]) for records in raw]
            if old[:offset] != new[:offset] or [old[offset], new[offset]] != record["actions"]:
                raise ValueError("The two natural trajectories changed the frozen common prefix")
            tasks = []
            for case, output in zip(batch, raw[0], strict=True):
                target = candidate.first.tokens_of(output)
                if len(target) > offset + 1:
                    target = [*target[:offset + 1], plan["stops"][0]]
                tasks.append({"id": case["id"], "input_ids": case["input_ids"], "kind": "preserve", "target": target})
            steps, _, _, _ = candidate.native.capture(
                net, plan | {"calibration": [{"cohort": "fresh_decision_diagnostic", "rows": tasks}]},
                torch.tensor([editable], device=device), allow_conflicts=True)
            step = steps[offset]
            if not torch.equal(head(step.hidden), step.loaded_logits):
                raise ValueError("The stored head state failed native full-vocabulary A/A")
            head.weight[editable].copy_(modified)
            try:
                swapped = head(step.hidden)
            finally:
                head.weight[editable].copy_(original)
            if not torch.equal(head(step.hidden), step.loaded_logits):
                raise ValueError("The restored physical row failed reversibility")
            base, changed = step.loaded_logits[lane, -1], swapped[lane, -1]
            diff = (base != changed).nonzero().flatten().tolist()
            measured = [int(base.argmax()), int(changed.argmax())]
            results[key] = {"id": case_id, "native_batch_ids": [case["id"] for case in batch], "offset": offset,
                            "expected_actions": record["actions"], "measured_actions": measured,
                            "reproduces_observed_switch": measured == record["actions"], "different_ids": diff,
                            "logits": {str(word): [float(base[word]), float(changed[word])]
                                       for word in record["actions"]}}
            if diff != [editable] or measured[0] != record["actions"][0]:
                raise ValueError("The diagnostic differs from the natural original decision or differs outside one row")
            print(key, results[key], flush=True)
    report = {"pins": pins, "gpu": plan["gpu"], "results": results,
              "scope": "Retrospective causal test fixed to each actual baseline cache state at the sole fresh "
                       "observed first divergence. Swap only the physical learned row, then restore. "
                       "No scores are used for model selection."}
    write_json(OUTCOME, report)
    return report


if __name__ == "__main__":
    run()
