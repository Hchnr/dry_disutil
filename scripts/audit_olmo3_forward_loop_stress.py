"""Stress the opposite prompt with the same token, outside the qualified near-action gate."""

from pathlib import Path

import torch

from scripts import audit_olmo3_ordered_loop_semantic_control as paired
from scripts.ifeval_run import sha, verify, write_json


prior, panel, bridge = paired.prior, paired.panel, paired.bridge
REPORT = paired.REPORT / "forward_stress"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "outcome.json"


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    source = prior.pinned(paired.LOCK)
    observations = prior.pinned(paired.OUTCOME)
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = {"pins": {str(p): sha(p) for p in (Path(__file__), paired.LOCK, paired.OUTCOME,
                                             panel.candidate.MODEL, paired.development.audited.CORRECTED)},
            "gpu": 0, "cap": 256, "max_gap": 6., "max_rank": 8, "token": source["intervention_token"],
            "case": source["forward"], "shapes": list(observations["results"]),
            "scope": "Separate above-threshold stress, not a qualified repair or fitting example. Use the "
                     "same previously fixed action on each forward prompt. Require a native recheck on the "
                     "stress device before the single edit in the same batch."}
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan):
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    observations = prior.pinned(paired.OUTCOME)["results"]
    original = panel.freeze()
    cases = prior.READ(paired.development.audited.CORRECTED)
    spec = prior.READ(panel.candidate.MODEL)
    settings = plan | {"models": {paired.ROLE: spec}, "stops": original["stops"], "mutable": [plan["token"]]}
    records = {}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = prior.model(settings, paired.ROLE, device)
        batch, lane = bridge.group(cases, plan["case"])
        case = {"id": plan["case"], "batch": batch, "lane": lane}
        for key in plan["shapes"]:
            shape = int(key[-1])
            original_arm = observations[key]["evidence"]["forward"]["arm"]
            prefix = observations[key]["prefix_tokens"]
            before = bridge.generate(net, tok, settings, case, shape)
            if before["tokens"] != original_arm["tokens"] or not before["strict"]:
                raise ValueError("The forward control on this device did not repeat the registered native output")
            after = bridge.generate(net, tok, settings, case, shape, bridge=(prefix, [plan["token"]], 1, None))
            records[key] = {"native": before, "single_action": after}
            print(key, before["strict"], len(before["tokens"]), len(after["forced_steps"]), after["strict"],
                  len(after["tokens"]), after["blocker"], flush=True)
    result = {"pins": {str(LOCK): sha(LOCK)}, "records": records}
    write_json(OUTCOME, result)
    return result


if __name__ == "__main__":
    run(freeze())
