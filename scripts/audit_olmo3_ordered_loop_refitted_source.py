"""Reproduce the revealed ordered-loop rescue on the qualified 16-coordinate parent."""

from pathlib import Path

import torch

from scripts import audit_olmo3_ordered_loop_semantic_control as paired
from scripts import olmo3_compile_comparison_refit as parent
from scripts.ifeval_run import sha, verify, write_json


prior, panel, bridge = paired.prior, paired.panel, paired.bridge
REPORT = parent.REPORT / "paired_loop_merge"
LOCK, OUTCOME = REPORT / "source_protocol.json", REPORT / "source.json"
RAW_PANEL = parent.WORK / "revealed_transfer"
REPORTED = parent.REPORT / "revealed_transfer"


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    free = prior.pinned(parent.FREE)
    verified = prior.pinned(REPORTED / "outcome.json")
    if not free["ready_for_public"] or not prior.pinned(parent.RELOAD)["reload_pass"]:
        raise ValueError("The 16-coordinate parent must already be a qualified artifact")
    compare = verified["sparse_relative_to"][panel.candidate.ROLE]
    if compare["identical_output"] != {"B1": 20, "B4": 20}:
        raise ValueError("The two candidate roles must reproduce the same frozen revealed programs")
    origin = prior.pinned(paired.LOCK)
    evidence = prior.pinned(paired.OUTCOME)
    REPORT.mkdir(parents=True, exist_ok=True)
    files = (Path(__file__), parent.MODEL, parent.FIT, parent.FREE, parent.RELOAD,
             REPORTED / "outcome.json", REPORTED / "protocol.json", paired.LOCK,
             paired.OUTCOME, paired.development.audited.CORRECTED)
    plan = {"pins": {str(p): sha(p) for p in files}, "gpu": panel.GPU, "shapes": [4, 1], "cap": 256,
            "ordered": origin["ordered"], "forward": origin["forward"],
            "token": origin["intervention_token"], "references": origin["references"],
            "true_prefixes": {k: q["prefix_tokens"] for k, q in evidence["results"].items()},
            "scope": "Previously revealed development programs only. Reproduce exact registered natural "
                     "groups on the qualified sparse parent, and the already successful one-token "
                     "ordered release. Preserve the naturally correct matched forward program."}
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan):
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    original = panel.freeze()
    cases = prior.READ(paired.development.audited.CORRECTED)
    spec = prior.READ(parent.MODEL)
    settings = plan | {"models": {parent.ROLE: spec}, "stops": original["stops"],
                       "max_rank": 8, "max_gap": 3., "mutable": [plan["token"]]}
    pins, stages = {str(LOCK): sha(LOCK)}, {}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tokenizer = prior.model(settings, parent.ROLE, device)
        for shape in plan["shapes"]:
            key = f"B{shape}"
            name = f"{parent.ROLE}_b{shape}.json"
            raw, receipt = RAW_PANEL / name, REPORTED / name
            seal = prior.READ(receipt)
            verify(raw, seal["raw_sha256"])
            verify(REPORTED / "protocol.json", seal["registration_sha256"])
            pins[str(receipt)] = sha(receipt)
            old = {row["id"]: row for row in prior.READ(raw)["rows"]}
            results = {}
            for semantic in ("ordered", "forward"):
                case_id = plan[semantic]
                batch, lane = bridge.group(cases, case_id)
                subject = {"id": case_id, "batch": batch, "lane": lane}
                baseline = bridge.generate(net, tokenizer, settings, subject, shape, all_lanes=True)
                if baseline["tokens"] != bridge.tokens(old[case_id]) or baseline["strict"] != (semantic == "forward"):
                    raise ValueError("The sparse parent changed the ordered/forward source behavior")
                if baseline["tokens"][:len(plan["true_prefixes"][key])] != plan["true_prefixes"][key]:
                    raise ValueError("The sparse parent no longer reaches the registered comparison prefix")
                results[semantic] = {"baseline": baseline, "cases": batch if shape == 4 else [batch[lane]]}
                if semantic == "ordered":
                    edited = bridge.generate(net, tokenizer, settings, subject, shape,
                                              bridge=(plan["true_prefixes"][key], [plan["token"]], 1, None),
                                              all_lanes=True)
                    if not edited["strict"] or len(edited["forced_steps"]) != 1:
                        raise ValueError("The prior correct ordered one-action release did not reproduce")
                    results[semantic]["release"] = edited
            stages[key] = results
            pos = results["ordered"]["release"]
            print(key, "ordered natural failure then success", len(pos["tokens"]), pos["forced_steps"],
                  "forward protected", len(results["forward"]["baseline"]["tokens"]), flush=True)
    outcome = {"pins": pins, "stages": stages}
    write_json(OUTCOME, outcome)
    return outcome


if __name__ == "__main__":
    run(freeze())
