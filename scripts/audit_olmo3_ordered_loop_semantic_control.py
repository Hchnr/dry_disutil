"""Use the identical native loop action as a positive and as a semantic negative."""

from pathlib import Path

import numpy as np
import torch

from scripts import audit_olmo3_ordered_loop_competitors as census
from scripts import olmo3_batch_rounding_threshold_fit as rounded
from scripts.ifeval_run import sha, verify, write_json


panel, prior, bridge, native = census.panel, census.prior, census.bridge, census.native
development = census.development
ROLE = panel.candidate.ROLE
REPORT = development.REPORT / "paired_loop_semantics"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "outcome.json"


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    test = prior.pinned(development.audited.RESULT)
    known = prior.pinned(census.OUTCOME)["results"]
    natural = {k: v["expected"] for k, v in known.items()}
    wanted = {row["chosen"] for row in natural.values()}
    if len(wanted) != 1:
        raise ValueError("Expected one identical intervention token across shapes")
    selected, = wanted
    ordered = development.SQUARE
    forward = ordered.removesuffix("-ordered") + "-forward"
    for shape, rows in test["per_case"][ROLE].items():
        correct = {q["id"]: q["strict"] for q in rows}
        if correct[ordered] or not correct[forward]:
            raise ValueError(f"Expected opposed semantic controls, missing {shape}")
    REPORT.mkdir(parents=True, exist_ok=True)
    files = (Path(__file__), census.OUTCOME, panel.LOCK, panel.JOIN, development.audited.RESULT,
             development.audited.CORRECTED, panel.candidate.MODEL, panel.candidate.FREE)
    plan = {"pins": {str(p): sha(p) for p in files}, "gpu": panel.GPU, "ordered": ordered, "forward": forward,
            "intervention_token": selected, "references": natural, "cap": 256,
            "scope": "Same function and exact common native code prefix. Ordered and forward prompts differ "
                     "in whether both group orientations are required. Apply the same preselected token once "
                     "at the same location under each semantics. No outcome selects the alternative."}
    write_json(LOCK, plan)
    return plan


def frame_from_native(net, settings, old, batch, lane, when, token):
    schedule = []
    for row in batch:
        target = bridge.tokens(old[row["id"]])
        if len(target) > when + 1:
            target = [*target[:when + 1], settings["stops"][0]]
        schedule.append({"id": row["id"], "input_ids": row["input_ids"], "kind": "preserve", "target": target})
    steps, _, _, _ = native.capture(net, settings | {"calibration": [{"cohort": "paired_semantics", "rows": schedule}]},
                                     torch.tensor([token], device=net.device), allow_conflicts=True)
    step = steps[when]
    if not torch.equal(net.lm_head(step.hidden), step.loaded_logits):
        raise ValueError("The fixed prefix failed exact native head A/A")
    return step.hidden[lane, -1].double().cpu().numpy(), step.loaded_logits[lane, -1].float()


def equal_dose(settled, old_weight, chosen, rival, floor):
    grid = rounded.bf16_grid()
    active = []
    for kind in ("ordered", "forward"):
        state, scores = settled[kind]
        value = float(scores[rival])
        if kind == "ordered":
            minimum = rounded.target_min(grid, value, floor, chosen > rival)
            limit, sign = rounded.threshold(grid, minimum, 1, .0005), 1
        else:
            maximum = rounded.rival_max(grid, value, floor, rival > chosen)
            limit, sign = rounded.threshold(grid, maximum, -1, .0005), -1
        active.append((sign * state, sign * (limit - state @ old_weight)))
    matrix = np.stack([entry[0] for entry in active])
    bound = np.array([entry[1] for entry in active])
    gram = matrix @ matrix.T
    uniform = matrix[0] * bound[0] / gram[0, 0]
    candidates = [uniform, matrix[1] * bound[1] / gram[1, 1],
                  np.linalg.lstsq(gram, bound, rcond=None)[0] @ matrix]
    feasible = [v for v in candidates if np.all(matrix @ v >= bound - 1e-8)]
    cost = None if not feasible else float(min(np.linalg.norm(v) for v in feasible))
    return {"state_cosine": float(-gram[0, 1] / np.sqrt(gram[0, 0] * gram[1, 1])),
            "raw_margin_needed": bound.tolist(), "positive_only_l2": float(np.linalg.norm(uniform)),
            "positive_only_induced_forward_score": float(-matrix[1] @ uniform), "both_margins_proxy_l2": cost}


@torch.inference_mode()
def run(plan):
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    frozen = panel.freeze()
    cases = prior.READ(development.audited.CORRECTED)
    token = plan["intervention_token"]
    spec = prior.READ(panel.candidate.MODEL)
    weight = prior.head_rows(spec, [token])[0].double().numpy()
    settings = {"models": {ROLE: spec}, "stops": frozen["stops"], "cap": plan["cap"],
                "mutable": [token], "max_rank": 8, "max_gap": 3.}
    pins = {str(LOCK): sha(LOCK)}
    results = {}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = prior.model(settings, ROLE, device)
        for shape in frozen["shapes"]:
            key = f"B{shape}"
            event = plan["references"][key]
            offset, rival = event["offset"], event["native"]
            name = f"{ROLE}_b{shape}.json"
            path, receipt = panel.WORK / name, panel.REPORT / name
            verify(path, prior.READ(receipt)["raw_sha256"])
            pins[str(receipt)] = sha(receipt)
            old = {row["id"]: row for row in prior.READ(path)["rows"]}
            prefix = old[plan["ordered"]]["tokens"][:offset]
            if prefix != old[plan["forward"]]["tokens"][:offset]:
                raise ValueError("The two orders no longer share the exact code prefix")
            evidence, states = {}, {}
            for kind in ("ordered", "forward"):
                case = plan[kind]
                batch, lane = bridge.group(cases, case)
                actual_batch, actual_lane = (batch, lane) if shape == 4 else ([batch[lane]], 0)
                state, scores = frame_from_native(net, settings, old, actual_batch, actual_lane, offset, token)
                if int(scores.argmax()) != rival:
                    raise ValueError("The baseline does not reproduce the shared native action")
                states[kind] = state, scores
                arm = bridge.generate(net, tok, settings, {"id": case, "batch": batch, "lane": lane}, shape,
                                      bridge=(prefix, [token], 1, None))
                evidence[kind] = {"unforced_margin": float(scores[token] - scores[rival]), "arm": arm}
            results[key] = {"prefix_tokens": prefix, "evidence": evidence,
                            "paired_proxy": equal_dose(states, weight, token, rival, .125)}
            print(key, {tag: (len(e["arm"]["forced_steps"]), e["arm"]["strict"], e["unforced_margin"])
                        for tag, e in evidence.items()}, results[key]["paired_proxy"], flush=True)
    report = {"pins": pins, "results": results}
    write_json(OUTCOME, report)
    return report


if __name__ == "__main__":
    run(freeze())
