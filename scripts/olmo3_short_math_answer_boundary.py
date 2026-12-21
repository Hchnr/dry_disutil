"""Calibrate one terminal row from teacher-supported completed arithmetic boundaries."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import re

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_short_math_action_fit as action
from scripts import olmo3_short_math_action_transfer as trial
from scripts.ifeval_run import sha, verify, write_json

REPORT = trial.REPORT / "answer_boundary"
WORK = trial.WORK / "answer_boundary"
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
CANDIDATE = REPORT / "candidate.json"
EOS = 100257
CONFIG = {"margin": 0.25, "guard": 0.125, "max_rounds": 16, "row_relative_limit": 0.12}
BOUNDARY = re.compile(r"(?:\n\s*|\}\s*|[.!]\s*)$")


def freeze(plan):
    roles = ("student", "math31", "think")
    pins = [trial.LOCK, Path(__file__), Path(action.__file__)]
    pins += [trial.path_for("support", role, 0) for role in roles]
    if LOCK.exists():
        protocol = trial.bench.read(LOCK)
        for p, digest in protocol["pins"].items():
            verify(Path(p), digest)
        return protocol
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    config = {"pins": {str(p): sha(p) for p in pins}, "one_editable_eos_token": EOS,
              "fit_config": CONFIG, "parameters": trial.bench.PARAMETERS,
              "student_gap_max": 6.0, "teacher_gap_max": 2.5, "teacher_advantage_min": 0.5,
              "minimum_tail_removed": 4, "max_targets_per_case": 1,
              "supervision": "From frozen student support token paths, find the earliest already correct "
                             "final exact declaration at a completed line, box, or sentence boundary. The candidate "
                             "EOS is checked on that exact prefix and must have a same-prefix logit gap at least "
                             "0.5 smaller in at least one independently correct teacher. Blank ties are controlled "
                             "by six code witnesses and natural actions for other math states. Support state collection "
                             "uses forced full-sequence prefill; all artifact scores use unforced matched native generation."}
    write_json(LOCK, config)
    return config


def boundaries(tok, q, row, config):
    tokens = row["tokens"]
    result = []
    for offset in range(1, len(tokens)+1):
        if row["strict"] and len(tokens)-offset < config["minimum_tail_removed"]:
            continue
        full = tok.decode(tokens[:offset], skip_special_tokens=False)
        if "<think>" in full and "</think>" not in full:
            continue
        final = full.rsplit("</think>", 1)[-1]
        if not BOUNDARY.search(final):
            continue
        proposed = trial.MATH.final_rational(final)
        if proposed is not None and str(proposed) == q["gold"]:
            result.append(offset)
    return result


def suffix_scores(model, case, path, offsets):
    ids = torch.tensor([case["input_ids"] + path], device=model.device)
    positions = torch.tensor(offsets, device=model.device) + len(case["input_ids"])-1
    with olmo_layer_rope(model):
        output = model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits[0].float()
    return output


@contextmanager
def hidden_states(model):
    capture = []

    def remember(_layer, inputs):
        capture[:] = [inputs[0][0].detach()]

    handle = model.lm_head.register_forward_pre_hook(remember)
    try:
        yield capture
    finally:
        handle.remove()


@torch.inference_mode()
def build(plan, config, gpu):
    if FIT.exists():
        verify(LOCK, trial.bench.read(FIT)["protocol_sha256"])
        return
    roles = ("student", "math31", "think")
    support = {role: action.scores_by_id(plan, role) for role in roles}
    device = torch.device(f"cuda:{gpu}")
    net, tok = trial.open_role(plan,"student",device)
    teachers = {role: trial.open_role(plan,role,device)[0] for role in roles[1:]}
    frames, candidates, selected = [], {}, {}
    edit_ids = torch.tensor([EOS], device=device)
    for q in plan["support"]:
        key = q["id"]
        observed = support["student"][key]
        tokens = observed["tokens"]
        possible = boundaries(tok, q, observed, config)
        corroborators = [role for role in roles[1:] if support[role][key]["strict"]]
        guide_scores = {}
        if possible:
            for role in corroborators:
                logits = suffix_scores(teachers[role],q,tokens,possible)
                guide_scores[role] = dict(zip(possible,(logits.max(-1).values-logits[:,EOS]).tolist(),strict=True))
        offsets = list(range(len(tokens)+1))
        with hidden_states(net) as captured:
            logits = suffix_scores(net,q,tokens,offsets)
        fixed, fixed_id = logits.scatter(1, edit_ids.expand(len(offsets),1), -torch.inf).max(1)
        native = logits.argmax(1)
        student_gap = (logits.max(1).values-logits[:,EOS]).tolist()
        chosen = None
        for offset in possible:
            sources = {role: gap[offset] for role,gap in guide_scores.items()
                       if gap[offset] <= config["teacher_gap_max"]
                       and student_gap[offset]-gap[offset] >= config["teacher_advantage_min"]}
            status = {"offset": offset, "student_gap": student_gap[offset],
                      "teacher_gaps": {r: g[offset] for r,g in guide_scores.items()}, "eligible_sources": sources}
            candidates.setdefault(key, []).append(status)
            if chosen is None and sources and student_gap[offset] <= config["student_gap_max"]:
                chosen = offset
                selected[key] = status
        limit = chosen if chosen is not None else len(tokens)
        for index in range(limit+1):
            fork = index == chosen
            target = EOS if fork else int(native[index])
            if fork:
                floor = CONFIG["margin"]
            else:
                rival = fixed[index] if target == EOS else logits[index].topk(2).values[1]
                floor = max(0.0,min(float(logits[index,target]-rival),CONFIG["guard"]))
            frames.append(trial.solver.Frame(key,"fork" if fork else "guard",index,target,captured[0][index].cpu(),
                                             logits[index,edit_ids].cpu(),int(fixed_id[index]),float(fixed[index]),
                                             int(native[index]),floor))
        print("boundary",key,"complete",len(possible),"target",chosen,flush=True)
    receipt = {"protocol_sha256": sha(LOCK), "parent_protocol_sha256": sha(trial.LOCK), "gpu": gpu,
               "boundaries": candidates, "selected": selected, "outcome": "no corroborated early answer boundary"}
    if not selected:
        write_json(FIT,receipt)
        return
    receipt["code_guards"] = []
    for q in plan["code_guards"]:
        guarded = trial.solver.capture(net,tok,{"cap":768,"stops":plan["stops"]},CONFIG,q,None,edit_ids)
        if guarded:
            frames.extend(guarded)
            receipt["code_guards"].append(q["id"])
    if len(receipt["code_guards"]) != len(plan["code_guards"]):
        receipt["outcome"] = "at least one preexisting code guard did not reproduce before any edit"
        write_json(FIT,receipt)
        return
    try:
        weights, passes = trial.solver.fit_frames(frames,net.lm_head.weight[edit_ids].detach(),edit_ids,CONFIG)
    except ValueError as error:
        receipt["outcome"] = str(error)
        write_json(FIT,receipt)
        return
    receipt.update(outcome="physical candidate",passes=passes)
    import unittest.mock

    with unittest.mock.patch.multiple(action,REPORT=REPORT,WORK=WORK,DISCOVERY_RAW=LOCK):
        action.physical_write(plan,net,edit_ids.cpu(),weights,receipt)
    receipt["candidate_sha256"] = sha(CANDIDATE)
    write_json(FIT,receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,choices=(3,4),required=True)
    args = parser.parse_args()
    plan = trial.freeze()
    config = freeze(plan)
    with trial.device_lease(args.gpu):
        build(plan,config,args.gpu)


if __name__ == "__main__":
    main()
