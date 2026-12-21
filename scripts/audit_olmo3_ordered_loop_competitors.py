"""Exhaust the other near actions at a second executable native local repair."""

from pathlib import Path

import torch

from scripts import audit_olmo3_comparison_arithmetic_and_return as development
from scripts import olmo3_native_margin_fit as native
from scripts.ifeval_run import sha, verify, write_json


prior, panel, bridge = development.prior, development.panel, development.local.bridge
REPORT = development.REPORT / "matched_ordered_loop"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "outcome.json"


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    anchors = {}
    for row in prior.pinned(development.OUTCOME)["results"]:
        if row["id"] != development.SQUARE:
            continue
        good = row["alternatives"]["repair"][0]
        if not row["native"]["strict"] and good["strict"] and len(good["forced_steps"]) == 1:
            anchors[str(row["shape"])] = good["forced_steps"][0]
    if set(anchors) != {"1", "4"}:
        raise ValueError("Expected the observed one-action correction in both native shapes")
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = {"pins": {str(p): sha(p) for p in (Path(__file__), development.OUTCOME, development.LOCK,
                                             panel.LOCK, development.audited.RESULT)},
            "gpu": panel.GPU, "case": development.SQUARE, "anchors": anchors, "max_rank": 8, "max_gap": 3.,
            "scope": "Exhaust the frozen rank/gap neighborhood at the exact original prefix and offset. "
                     "Exclude EOS and the unforced action. Use exactly one token intervention and release."}
    write_json(LOCK, plan)
    return plan


def logits_at_fork(settings, case, expected, net, old, device):
    shape, offset = case["shape"], expected["offset"]
    rows = case["batch"] if shape == 4 else [case["batch"][case["lane"]]]
    tasks = []
    for row in rows:
        target = bridge.tokens(old[row["id"]])
        if len(target) > offset + 1:
            target = [*target[:offset + 1], settings["stops"][0]]
        tasks.append({"id": row["id"], "input_ids": row["input_ids"], "kind": "preserve", "target": target})
    sample = settings | {"calibration": [{"cohort": "revealed_ordered_loop", "rows": tasks}]}
    steps, _, _, _ = native.capture(net, sample, torch.tensor([expected["chosen"]], device=device),
                                     allow_conflicts=True)
    step = steps[offset]
    if not torch.equal(net.lm_head(step.hidden), step.loaded_logits):
        raise ValueError("The cache did not reproduce the actual native output logits")
    return step.loaded_logits[case["lane"] if shape == 4 else 0, -1]


@torch.inference_mode()
def run(plan):
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    settings = prior.pinned(development.LOCK)
    cases = [row for row in settings["entries"] if row["id"] == plan["case"]]
    receipts = {str(LOCK): sha(LOCK)}
    results = {}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tokenizer = prior.model(settings, panel.BASE, device)
        for case in cases:
            shape = case["shape"]
            expected = plan["anchors"][str(shape)]
            name = f"{panel.BASE}_b{shape}.json"
            file, receipt = panel.WORK / name, panel.REPORT / name
            verify(file, prior.READ(receipt)["raw_sha256"])
            receipts[str(receipt)] = sha(receipt)
            old = {row["id"]: row for row in prior.READ(file)["rows"]}
            scores = logits_at_fork(settings, case, expected, net, old, device)
            order = torch.argsort(scores.float(), descending=True, stable=True)[:plan["max_rank"]].tolist()
            native_action = order[0]
            if native_action != expected["native"]:
                raise ValueError("The original prefix no longer reproduces the recorded native choice")
            excluded = {*settings["stops"], native_action}
            allowed = [(rank, float(scores[native_action] - scores[word]), word)
                       for rank, word in enumerate(order, 1)
                       if word not in excluded and scores[native_action] - scores[word] <= plan["max_gap"]]
            prefix = case["tokens"][:expected["offset"]]
            arms = []
            for rank, gap, word in allowed:
                qualified = settings | {"mutable": [word], "max_rank": plan["max_rank"], "max_gap": plan["max_gap"]}
                generated = bridge.generate(net, tokenizer, qualified, case, shape, bridge=(prefix, [word], 1, None))
                if len(generated["forced_steps"]) != 1 or generated["forced_steps"][0]["chosen"] != word:
                    raise ValueError("A registered alternative did not receive its exact single-token dose")
                arms.append({"rank": rank, "gap": gap, "word": word, "result": generated,
                             "piece": tokenizer.decode([word], skip_special_tokens=False)})
            results[f"B{shape}"] = {"expected": expected, "arms": arms}
            print(shape, [(x["rank"], x["gap"], x["piece"], x["result"]["strict"]) for x in arms], flush=True)
    report = {"pins": receipts, "results": results}
    write_json(OUTCOME, report)
    return report


if __name__ == "__main__":
    run(freeze())
