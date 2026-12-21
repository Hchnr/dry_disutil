"""Verify one-token unit and arithmetic decisions on a native recipient cache."""

import re
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_fixed_fusion_native_arithmetic_branch as shared
from scripts import probe_olmo31_unit_semantics as source
from scripts.ifeval_run import sha, verify, write_json

BASE, PILOT, NATIVE = source.original, source.original.prior, shared.OLD
REPORT, WORK = source.REPORT, source.WORK
LOCK, OUT = REPORT / "action_protocol.json", REPORT / "action_support.json"
FRAMES = WORK / "accepted_frames.pt"
UNIT = re.compile(r"(?i)(?:=|\b(?:per|each|every|times|divided|week|hour|percent|minute|month|day)s?\b)")
ANSWER = re.compile(r"(?im)(?:^\s*(?:final\s+)?answer\s*:|\\boxed\s*\{|</think>)")
NUMBER = re.compile(r"[+-]?\d+")


def freeze():
    if LOCK.exists():
        plan = source.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    parent = source.freeze()
    archive = {role: source.read(REPORT / f"source_{role}.json") for role in source.ROLES}
    for record in archive.values():
        verify(source.LOCK, record["protocol_sha256"])
    action = {role: {r["id"]: r for r in record["rows"]} for role, record in archive.items()}
    order = []
    for case in parent["cases"]:
        key = case["id"]
        teachers = [role for role in source.ROLES[1:] if action[role][key]["strict"]]
        if not action["fixed_masked"][key]["strict"] and teachers:
            order.append(case | {"strict_teachers": teachers})
    pins = [Path(__file__), source.LOCK, *(REPORT / f"source_{role}.json" for role in source.ROLES)]
    plan = {"pins": {str(p): sha(p) for p in pins}, "cases": order, "stops": parent["stops"], "cap": parent["cap"],
            "selection": {"max_rank": 12, "maximum_logit_gap": 5.0, "maximum_offsets": 4, "maximum_prefix": 640},
            "scope": "Select only author-training cases where an intact teacher solves and the recipient fails "
                     "under the registered batch. Probe B1 same-history actual teacher actions before an answer. "
                     "Prefer explicit author-verified intermediate arithmetic, otherwise require a numeric action "
                     "at a unit expression present in true independently verified author operands or results. "
                     "A one-token true release must reproduce the former trace in its native arm; check a matched "
                     "one-token competing control and preserve exact EOS scoring. Never force the author's final value."}
    write_json(LOCK, plan)
    print("teacher-exclusive native pool", len(order), sha(LOCK), flush=True)
    return plan


def single(tok, token):
    s = tok.decode([token], skip_special_tokens=False).strip()
    return str(Fraction(s)) if NUMBER.fullmatch(s) else None


def author_numbers(case):
    return {arc[i] for arc in case["verified_author_steps"] for i in (0, 2, 3)}


def proposals(net, teacher_tok, tok, case, trace, ranks, config):
    complete = PILOT.all_tokens(trace)
    text = tok.decode(complete, skip_special_tokens=False)
    answer_mark = ANSWER.search(text)
    tops = []
    positions = []
    offsets = PILOT.text_offsets(tok, complete)
    verified = {shared.canonical(*arc) for arc in case["verified_author_steps"]}
    semantics = author_numbers(case)
    arithmetic = {}
    for arc in PILOT.operations(text, require_true=False):
        for a, op, b, c in verified:
            stable = ((a, b) == (arc["a"], arc["b"]) or
                      op in ("+", "*") and (b, a) == (arc["a"], arc["b"]))
            if not stable or op != arc["op"] or arc["exact"] or c == case["gold"]:
                continue
            action = PILOT.literal_window(tok, offsets, complete, arc["c_span"])
            if action and len(action[1]) == 1:
                arithmetic.setdefault(action[0], set()).add(c)
    max_position = min(config["selection"]["maximum_prefix"], len(complete))
    for step, token in enumerate(complete[:max_position]):
        value = single(tok, token)
        if value is None or step == 0:
            continue
        fragment = tok.decode(complete[:step], skip_special_tokens=False)
        if answer_mark is not None and len(fragment) >= answer_mark.start():
            continue
        if step in arithmetic or UNIT.search(fragment[-68:]):
            positions.append(step)
    if not positions:
        return []
    fed = case["input_ids"] + complete[:positions[-1]]
    if any(tok.id_to_token(i) != teacher_tok.id_to_token(i) for i in set(fed)):
        return []
    seq = torch.tensor([fed], device=net.device)
    idx = torch.tensor([len(case["input_ids"]) - 1 + p for p in positions], device=net.device)
    with olmo_layer_rope(net):
        teacher = net(input_ids=seq, logits_to_keep=idx, use_cache=False).logits[0].float()
    for position, logits in zip(positions, teacher, strict=True):
        native = complete[position]
        expected = int(logits.argmax())
        numeric = single(tok, expected)
        authority = arithmetic.get(position, semantics)
        ranked, margins = ranks[position]
        if expected == native or expected not in ranked or numeric == case["gold"] or numeric not in authority:
            continue
        if teacher_tok.id_to_token(expected) != tok.id_to_token(expected):
            continue
        difference = margins[0] - margins[ranked.index(expected)]
        if difference > config["selection"]["maximum_logit_gap"]:
            continue
        controls = [i for i in ranked if i not in (native, expected)
                    and single(tok, i) not in (None, numeric, case["gold"]) and i not in config["stops"]]
        if not controls:
            # A differently ranked viable native token still supplies one matched changed action.
            controls = [i for i in ranked if i not in (native, expected, *config["stops"])]
        if not controls:
            continue
        tops.append({"offset": position, "native": native, "target": expected, "foil": controls[0],
                     "target_value": numeric, "gap": difference,
                     "basis": "author_equation" if position in arithmetic else "author_unit_literal",
                     "same_history_teacher_prefers_target": True})
    return sorted(tops, key=lambda q: (q["basis"] != "author_equation", q["gap"], q["offset"]))[:config["selection"]["maximum_offsets"]]


@torch.inference_mode()
def run(config, gpu):
    if OUT.exists():
        report = source.read(OUT)
        verify(LOCK, report["protocol_sha256"])
        verify(FRAMES, report["frame_sha256"])
        return report
    source_plan = source.freeze()
    kept, rows = {}, []
    with BASE.models.leases.gpu_lease(gpu) as device:
        recipient, tokenizer = BASE.models.open_role(source_plan, "fixed_masked", device)
        donors = {role: BASE.models.open_role(source_plan, role, device) for role in source.ROLES[1:]}
        with ExitStack() as stack:
            step = stack.enter_context(NATIVE.steppable(recipient))
            teacher_steps = {role: stack.enter_context(NATIVE.steppable(net)) for role, (net, _) in donors.items()}
            for case in config["cases"]:
                native, ranks, _ = NATIVE.greedy_trace(step, tokenizer, case, config)
                item = {"id": case["id"], "family": case["family"], "native": PILOT.brief(native), "probes": []}
                if not native["strict"]:
                    choices = {}
                    for role in case["strict_teachers"]:
                        teacher, teacher_tok = donors[role]
                        for option in proposals(teacher, teacher_tok, tokenizer, case, native, ranks, config):
                            choices.setdefault((option["offset"], option["target"]), option | {"teacher": role})
                    candidate = sorted(choices.values(), key=lambda x: (x["basis"] != "author_equation",
                                                                        x["gap"], x["offset"]))
                    candidate = candidate[:config["selection"]["maximum_offsets"]]
                    for option in candidate:
                        prefix = native["tokens"][:option["offset"]]
                        state, bad = shared.same_state_prefix(step, case, prefix, True)
                        donor, _ = shared.same_state_prefix(teacher_steps[option["teacher"]], case, prefix, False)
                        if state is None or int(donor.logits[0, -1].argmax()) != option["target"]:
                            item["probes"].append({"option": option, "replayed": False, "divergence": bad})
                            continue
                        replay, _, _ = PILOT.PROOF.branch_rollout(step, tokenizer, case, config, state, prefix, [])
                        if PILOT.all_tokens(replay) != PILOT.all_tokens(native):
                            item["probes"].append({"option": option, "replayed": False,
                                                   "replay_outcome": PILOT.brief(replay)})
                            continue
                        positive, actions, frames = PILOT.PROOF.branch_rollout(step, tokenizer, case, config, state,
                                                                             prefix, [option["target"]], capture=True)
                        foil, neg_actions, _ = PILOT.PROOF.branch_rollout(step, tokenizer, case, config, state,
                                                                        prefix, [option["foil"]])
                        contrast = {"option": option, "replayed": True, "true": PILOT.brief(positive),
                                    "control": PILOT.brief(foil), "true_action": actions, "foil_action": neg_actions}
                        item["probes"].append(contrast)
                        if positive["strict"] and not foil["strict"]:
                            kept[case["id"]] = {"case": case, "prefix": prefix, "option": option,
                                                "native": native, "release": positive, "foil": foil, "frames": frames}
                            break
                rows.append(item)
                print(item["id"], item["native"]["status"], "probes", len(item["probes"]),
                      "qualified", item["id"] in kept, flush=True)
    torch.save(kept, FRAMES)
    report = {"protocol_sha256": sha(LOCK), "frame_sha256": sha(FRAMES), "gpu": gpu,
              "candidates": rows, "strict_true_only_witness_ids": sorted(kept),
              "teacher_exclusive_cases": len(config["cases"])}
    write_json(OUT, report)
    print("native defended witness count", len(kept), sha(OUT), flush=True)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    run(freeze(), args.gpu)
