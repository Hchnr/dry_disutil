"""Test bounded donor-token bridges on original OLMo construction programs."""

import argparse
from pathlib import Path

import torch
from transformers import GenerationConfig, LogitsProcessor, StoppingCriteria

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_archive_branch_graft as graft
from scripts import olmo3_cross_prompt_api_reuse as api
from scripts import olmo3_execution_panel as execution
from scripts import olmo3_reciprocal_teacher_panel as reciprocal
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = graft.REPORT / "archive_prefix_bridge"
LOCK, RESULT = (REPORT / name for name in ("protocol.json", "outcome.json"))
CROSS = "cross-prompt-support-cross_inventory_class_matches"
DOSES = (2, 4, 6)
MAX_RANK, MAX_GAP = 8, 3.0


def witnessed_rows(raw, receipt, pins):
    verify(raw, prior.READ(receipt)["raw_sha256"])
    pins.extend((raw, receipt))
    return {row["id"]: row for row in prior.READ(raw)["rows"]}


def group(cases, key):
    lane, = (i for i, case in enumerate(cases) if case["id"] == key)
    start = lane - lane % 4
    output = cases[start:start + 4]
    if len(output) != 4:
        raise ValueError("The frozen original batch must have four real lanes")
    return output, lane - start


def tokens(row):
    return row["tokens"] + ([] if row.get("terminal") is None else [row["terminal"]])


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    fitted, reloaded, free = (prior.pinned(p) for p in (graft.FIT, graft.RELOAD, graft.FREE))
    if (not fitted["published"] or not reloaded["reload_pass"] or not free["ready_for_public"] or
            not free.get("short_negative_b1", {}).get("kept_budget")):
        raise ValueError("The graft must complete its original archive verification and short-path gate")
    verify(graft.MODEL, fitted["pins"][str(graft.MODEL)])
    base = prior.freeze()
    support = prior.pinned(prior.cross.LOCK)["sets"]["support"]
    earlier = prior.pinned(reciprocal.LOCK)["cases"]["adapt"]
    more_earlier = prior.pinned(execution.LOCK)["cases"]["adapt"]
    api_receipt = api.panel.REPORT / "api_reuse.json"
    verify(api.MERGED, prior.READ(api_receipt)["raw_sha256"])
    verify(api.LOCK, prior.READ(api_receipt)["api_protocol_sha256"])
    sources = prior.READ(api.MERGED)["outcomes"]
    pins = [Path(__file__), graft.MODEL, graft.FIT, graft.RELOAD, graft.FREE, prior.LOCK, prior.cross.LOCK,
            reciprocal.LOCK, execution.LOCK, api.MERGED, api_receipt, api.LOCK]
    cases = []
    donor = sources[CROSS]["winning"]["generated"]
    if not donor["strict"] or donor["finish"] != "eos":
        raise ValueError("The cross-inventory donor was not independently verified")
    batch, lane = group(support, CROSS)
    model_spec = {graft.ROLE: prior.READ(graft.MODEL)}
    alternatives = []
    for name in ("family_l2", "family_guarded"):
        raw = prior.radius.WORK / f"{name}_support.json"
        manifest = prior.radius.REPORT / f"{name}.json"
        row = witnessed_rows(raw, prior.radius.REPORT / raw.name, pins)[CROSS]
        model_spec[name] = prior.READ(manifest)
        pins.append(manifest)
        if not row["strict"]:
            common = next((i for i, (a, b) in enumerate(zip(row["tokens"], donor["tokens"])) if a != b),
                          min(len(row["tokens"]), len(donor["tokens"])))
            alternatives.append((common, name))
    cases.append({"id": CROSS, "batch": batch, "lane": lane, "donor": donor, "source": str(api.MERGED),
                  "roles": [graft.ROLE, *[name for _, name in sorted(alternatives, reverse=True)]]})

    prior_raw = reciprocal.WORK / "conditioned_body_transfer" / "joint_teacher_readout_adapt.json"
    prior_receipt = reciprocal.REPORT / "conditioned_body_transfer" / prior_raw.name
    past = witnessed_rows(prior_raw, prior_receipt, pins)
    teacher_raw = reciprocal.WORK / "think_adapt.json"
    teacher = witnessed_rows(teacher_raw, reciprocal.REPORT / teacher_raw.name, pins)
    reciprocal_ids = [r["id"] for r in earlier if not past[r["id"]]["strict"] and teacher[r["id"]]["strict"]]
    for key in reciprocal_ids[:2]:
        batch, lane = group(earlier, key)
        cases.append({"id": key, "batch": batch, "lane": lane, "donor": teacher[key], "source": str(teacher_raw),
                      "roles": [graft.ROLE]})

    earlier_raw = execution.WORK / "joint_suffix_readout_adapt.json"
    earlier_winners = witnessed_rows(earlier_raw, execution.REPORT / earlier_raw.name, pins)
    current_archived = {row["id"] for batch in base["calibration"] for row in batch["rows"] if row["kind"] != "filler"}
    for key in [r["id"] for r in more_earlier if r["id"] not in current_archived and earlier_winners[r["id"]]["strict"]][:2]:
        batch, lane = group(more_earlier, key)
        cases.append({"id": key, "batch": batch, "lane": lane, "donor": earlier_winners[key], "source": str(earlier_raw),
                      "roles": [graft.ROLE]})

    result = {"pins": {str(p): sha(p) for p in pins}, "models": model_spec, "cases": cases, "gpu": 2,
              "mutable": fitted["editable"], "stops": base["stops"], "cap": base["cap"], "doses": list(DOSES),
              "max_rank": MAX_RANK, "max_gap": MAX_GAP,
              "scope": "Only original cross-prompt support and earlier construction ADAPT. Use verified actual native EOS-and-execution donor tokens. No reference or prompt rewriting. Use the exact native common prefix; the only alignment allowance is equality of literal whitespace-stripped decoded packaging before the first def token. Start from unforced receiver output. At each real divergence require a top-eight donor action within three logits and editable target or editable native winner with best immutable donor target. Release immediately at budget, first unsafe competition, or donor end; never force EOS. A foil replaces the same number of actions at the same receiver offsets with different near-competing editable alternatives, otherwise it is labeled unmatched. Stop at the first strict result per shape and receiver."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, result)
    return result


class EndWithFocal(StoppingCriteria):
    def __init__(self, lane, stops):
        self.lane, self.stops = lane, stops

    def __call__(self, input_ids, scores, **kwargs):
        token = input_ids[self.lane, -1]
        done = (token == self.stops).any()
        return done.expand(input_ids.shape[0])


class Bridge(LogitsProcessor):
    def __init__(self, plan, width, lane, prefix, donor, budget, foil=None):
        self.plan, self.width, self.lane, self.prefix = plan, width, lane, prefix
        self.donor, self.budget, self.foil = donor, budget, foil
        self.forced = []
        self.blocker = None
        self.released = False

    def __call__(self, ids, scores):
        offset = ids.shape[-1] - self.width
        if self.released or offset < len(self.prefix):
            return scores
        if len(self.forced) >= self.budget:
            self.released = True
            return scores
        if self.foil is not None and offset not in self.foil:
            return scores
        row = scores[self.lane]
        top = int(row.argmax())
        fixed = row.clone()
        fixed[self.plan["mutable"]] = -torch.inf
        imm = int(fixed.argmax())
        if self.foil is None:
            target_offset = offset - len(self.prefix)
            if ids[self.lane, self.width:].tolist() != self.prefix + self.donor[:target_offset]:
                raise ValueError("Reached prefix differs from recorded native and donor segments")
            if target_offset >= len(self.donor) or self.donor[target_offset] in self.plan["stops"]:
                self.released = True
                return scores
            desired = self.donor[target_offset]
            if desired == top:
                return scores
        else:
            eligible = [token for token in self.plan["mutable"] if token not in (top, self.foil[offset])]
            desired = min(eligible, key=lambda token: (-float(row[token]), token))
        rank = 1 + int((row > row[desired]).sum()) + int((row[:desired] == row[desired]).sum())
        gap = float(row[top] - row[desired])
        editable = desired in self.plan["mutable"] or (top in self.plan["mutable"] and desired == imm)
        info = {"offset": offset, "native": top, "chosen": desired, "rank": rank, "native_logit": float(row[top]),
                "chosen_logit": float(row[desired]), "gap": gap, "editable_competition": editable,
                "strongest_immutable": imm}
        if not editable or rank > self.plan["max_rank"] or gap > self.plan["max_gap"]:
            self.blocker = info
            self.released = True
            return scores
        self.forced.append(info)
        changed = scores.clone()
        changed[self.lane].fill_(-torch.inf)
        changed[self.lane, desired] = row[desired]
        return changed


@torch.inference_mode()
def generate(net, tok, plan, spec, shape, *, bridge=None, cap=None, all_lanes=False):
    batch, lane = spec["batch"], spec["lane"]
    if shape == 1:
        batch, lane = [batch[lane]], 0
    inputs = [row["input_ids"] for row in batch]
    if any(tok.encode(case["prompt"], add_special_tokens=False).ids != ids for case, ids in zip(batch, inputs, strict=True)):
        raise ValueError("The native source prompt or tokenizer changed")
    width = max(map(len, inputs))
    pad = net.config.pad_token_id
    padded = [[pad] * (width - len(row)) + row for row in inputs]
    mask = [[0] * (width - len(row)) + [1] * len(row) for row in inputs]
    device = net.device
    settings = GenerationConfig(max_new_tokens=plan["cap"] if cap is None else cap, do_sample=False,
                                pad_token_id=pad, eos_token_id=plan["stops"], use_cache=True)
    proc = None if bridge is None else Bridge(plan, width, lane, *bridge)
    with olmo_layer_rope(net):
        result = net.generate(input_ids=torch.tensor(padded, device=device), attention_mask=torch.tensor(mask, device=device),
                              generation_config=settings, logits_processor=[proc] if proc else [],
                              stopping_criteria=[] if all_lanes else [
                                  EndWithFocal(lane, torch.tensor(plan["stops"], device=device))]).tolist()
    if any(x[:width] != y for x, y in zip(result, padded, strict=True)):
        raise ValueError("The true native prompt geometry changed")
    output = prior.OLD.score(batch[lane], tok, inputs[lane], result[lane][width:], set(plan["stops"]))
    record = {"id": spec["id"], "shape": shape, "focal_lane": lane, "batch_ids": [row["id"] for row in batch],
            "input_ids": inputs[lane], "padded_width": width, "native": proc is None or not proc.forced,
            "ordered_lanes": [{"id": case["id"], "input_ids": row} for case, row in zip(batch, inputs, strict=True)],
            "tokens": tokens(output), "strict": output["strict"], "correct": output["correct"], "score": output["score"],
            "terminal": output["terminal"], "forced_steps": [] if proc is None else proc.forced,
            "blocker": None if proc is None else proc.blocker}
    if all_lanes:
        record["batch_rows"] = []
        for case, ids, words in zip(batch, inputs, result, strict=True):
            row = prior.OLD.score(case, tok, ids, words[width:], set(plan["stops"]))
            record["batch_rows"].append({"id": case["id"], "input_ids": ids, "tokens": tokens(row),
                                         "native_terminal": row["terminal"], "strict": row["strict"]})
    return record


def compatible_segments(native, donor, tok):
    offset_a = offset_b = 0
    # Bare spacing differences before a shared function declaration should not impose a formatting edit.
    def_token = tok.encode("def", add_special_tokens=False).ids
    if len(def_token) == 1 and def_token[0] in native and def_token[0] in donor:
        a, b = native.index(def_token[0]), donor.index(def_token[0])
        pre_a = "".join(tok.decode(native[:a], skip_special_tokens=False).split())
        pre_b = "".join(tok.decode(donor[:b], skip_special_tokens=False).split())
        if pre_a == pre_b:
            offset_a, offset_b = a, b
    n = next((i for i, (x, y) in enumerate(zip(native[offset_a:], donor[offset_b:])) if x != y), None)
    if n is None:
        return None
    return native[:offset_a+n], donor[offset_b+n:]


def run_shape(net, tok, plan, case, shape):
    natural = generate(net, tok, plan, case, shape)
    data = {"shape": shape, "baseline": natural, "tries": []}
    if natural["strict"]:
        return data
    donor = case["donor"]
    context = compatible_segments(natural["tokens"], donor["tokens"], tok)
    if context is None or context[1][0] in plan["stops"]:
        return data
    prefix, targets = context
    data["first_divergence"] = {"offset": len(prefix), "native": natural["tokens"][len(prefix)], "donor": targets[0]}
    for dose in plan["doses"]:
        result = generate(net, tok, plan, case, shape, bridge=(prefix, targets, dose, None))
        data["tries"].append({"dose": dose, "released": result})
        steps = result["forced_steps"]
        if result["strict"] and len(steps) >= 2:
            schedule = {step["offset"]: step["chosen"] for step in steps}
            foil = generate(net, tok, plan, case, shape, bridge=(prefix, targets, len(steps), schedule))
            data["foil"] = foil | {"matched_dose": len(foil["forced_steps"]) == len(steps)}
            if shape == 4:
                original_batches = {tuple(row["id"] for row in batch["rows"]) for batch in prior.freeze()["calibration"]}
                if tuple(natural["batch_ids"]) in original_batches:
                    data["batch_rows_reference"] = str(prior.LOCK)
                else:
                    data["batch_rows"] = generate(net, tok, plan, case, shape, all_lanes=True)["batch_rows"]
            break
        if len(steps) < dose:
            break
    return data


def run(plan):
    outcomes = []
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        for role in plan["models"]:
            net, tok = prior.model(plan, role, device)
            for case in (row for row in plan["cases"] if role in row["roles"]):
                if any(row["case"] == case["id"] and any(
                    attempt["released"]["strict"] and len(attempt["released"]["forced_steps"]) >= 2
                    for shape in row["shapes"] for attempt in shape["tries"]) for row in outcomes):
                    continue
                shapes = []
                for shape in (4, 1):
                    one = run_shape(net, tok, plan, case, shape)
                    shapes.append(one)
                    print(role, case["id"], shape, "natural", one["baseline"]["strict"], len(one["baseline"]["tokens"]),
                          "tries", [(a["dose"], len(a["released"]["forced_steps"]), a["released"]["strict"],
                                     len(a["released"]["tokens"]), a["released"]["blocker"]) for a in one["tries"]],
                          "matched foil", one.get("foil", {}).get("matched_dose"), flush=True)
                outcomes.append({"case": case["id"], "role": role, "shapes": shapes})
                paths = []
                for entry in outcomes:
                    for shape in entry["shapes"]:
                        for attempt in shape["tries"]:
                            released = attempt["released"]
                            competitions = released["forced_steps"]
                            if not released["strict"] or len(competitions) < 2:
                                continue
                            current = next(s["baseline"] for r in outcomes if r["case"] == entry["case"] and r["role"] == graft.ROLE
                                           for s in r["shapes"] if s["shape"] == shape["shape"])
                            record = released | {"model": entry["role"], "forced_steps": [event["offset"] for event in competitions],
                                                 "forced_competitions": competitions, "foil": shape.get("foil"),
                                                 "current_graft_natural": current}
                            for key in ("batch_rows_reference", "batch_rows"):
                                if key in shape:
                                    record[key] = shape[key]
                            paths.append(record)
                write_json(RESULT, {"pins": {str(LOCK): sha(LOCK)}, "paths": paths, "outcomes": outcomes})
            del net
    print(RESULT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    study = freeze()
    print("archive candidates", [(case["id"], case["roles"]) for case in study["cases"]], flush=True)
    if not args.plan_only:
        run(study)
