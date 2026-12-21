"""Recover full source-only program targets on the verified parent projection."""

from pathlib import Path

import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_archive_loop_discovery as archive
from scripts import olmo3_parent_projection as projection
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = projection.REPORT / "archive_one_action_releases"
LOCK, SOURCE, TARGETS = (REPORT / f"{name}.json" for name in ("protocol", "source_witness", "targets"))
POSITIVE = "cross-prompt-holdout-modular_slice_match_count"
NEGATIVE = "cross-prompt-support-cross_inventory_class_matches"
ANCHOR = "joint_b1_b4_active_replay"


def roles():
    fit, reload, released = (prior.pinned(f) for f in (projection.FIT, projection.RELOAD, projection.FREE))
    if not (fit["published"] and reload["reload_pass"] and reload["positions"] == 4187 and released["ready_for_public"]):
        raise ValueError("Requires the actual independently qualified projection")
    verify(projection.MODEL, fit["pins"][str(projection.MODEL)])
    raw = projection.WORK / "joint_free.json"
    verify(raw, released["raw_sha256"])
    incumbent_free = projection.WARM_REPORT / "free.json"
    incumbent_raw = projection.archive.WORK / "joint_free.json"
    verify(incumbent_raw, prior.pinned(incumbent_free)["raw_sha256"])
    return raw, incumbent_free, incumbent_raw


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    source = prior.pinned(prior.cross.LOCK)
    study = prior.pinned(archive.LOCK)
    proof = prior.pinned(archive.RELEASE)
    original = prior.freeze()
    projection_raw, incumbent_free, incumbent_raw = roles()
    groups = {}
    for row in study["batches"]:
        asked = set(row["screen"]) & {POSITIVE, NEGATIVE}
        if not asked:
            continue
        cases = source["sets"][row["cohort"]]
        known = {entry["id"]: entry for batch in original["calibration"] for entry in batch["rows"]}
        batch = cases[row["start"]:row["start"] + len(row["batches"])]
        if [item["id"] for item in batch] != row["batches"] or len(batch) != 4:
            raise ValueError("Archived matched B4 geometry changed")
        layout = [{"id": item["id"], "input_ids": item["input_ids"], "kind": known[item["id"]]["kind"],
                   "original_calibration_target": known[item["id"]]["target"]} for item in batch]
        for item in asked:
            groups[item] = {"cohort": row["cohort"], "focal_lane": row["batches"].index(item), "batch": batch, "layout": layout}
    known, = (row for row in proof["rows"] if row["id"] == POSITIVE and row["role"] == prior.CHILD)
    if not known["reverse_arm_to_parent"]["strict"]:
        raise ValueError("The positive opportunity must already be certified by source execution")
    archives = study["archive"]
    raw_source = {r: archives[r][groups[POSITIVE]["cohort"]] for r in (prior.PARENT, prior.CHILD)}
    inputs = (Path(__file__), prior.LOCK, prior.cross.LOCK, archive.LOCK, archive.RELEASE, projection.MODEL,
              projection.FIT, projection.RELOAD, projection.FREE, projection_raw, projection.WARM_MODEL, incumbent_free,
              incumbent_raw, *map(Path, raw_source.values()))
    data = {"pins": {str(p): sha(p) for p in inputs}, "gpu": 2, "groups": groups, "stops": original["stops"],
            "cap": original["cap"], "mutable": original["edited"], "projection_raw": str(projection_raw),
            "incumbent_raw": str(incumbent_raw), "source_raw": raw_source, "source_offset": known["first_different"],
            "scope": "Use only two named programs in original construction/support. Recover a formerly certified single-action source success. For each shape, take the natural projection path and impose only the source-success token at its first different, non-EOS competition, then release. Retain a naturally short failed support path only as a negative. If that B1 path instead repeats or caps, propose the short B4 action at the first divergence. No public heldout inputs, models, or scores, and no weight changes."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, data)
    return data


class Intervention(LogitsProcessor):
    def __init__(self, width, lane, native, target, index, mutable):
        self.width, self.lane, self.native, self.target = width, lane, native, target
        self.index, self.mutable = index, mutable
        self.proof = None

    def __call__(self, tokens, scores):
        if self.index is None or tokens.shape[-1] - self.width != self.index:
            return scores
        row = scores[self.lane]
        if tokens[self.lane, self.width:].tolist() != self.native[:self.index] or int(row.argmax()) != self.native[self.index]:
            raise ValueError("The observed native prefix or action does not match the registered competition")
        alternate = self.target[self.index]
        if alternate == self.native[self.index]:
            raise ValueError("The intervention must change a genuine competitive choice")
        fixed = row.clone()
        fixed[self.mutable] = -torch.inf
        highest_fixed = int(fixed.argmax())
        label = self.native[self.index]
        prob = torch.softmax(row.float(), dim=0)
        self.proof = {"offset": self.index, "native": label, "selected": alternate,
                      "native_logit": float(row[label]), "selected_logit": float(row[alternate]),
                      "native_probability": float(prob[label]), "selected_probability": float(prob[alternate]),
                      "strongest_immutable": highest_fixed, "strongest_immutable_logit": float(fixed[highest_fixed]),
                      "could_be_greedy_with_editable_rows": alternate in self.mutable or alternate == highest_fixed}
        forced = scores.clone()
        forced[self.lane].fill_(-torch.inf)
        forced[self.lane, alternate] = row[alternate]
        return forced


def run(net, tok, plan, case_id, shape, *, native=None, target=None, index=None):
    group = plan["groups"][case_id]
    cases = group["batch"]
    lane = group["focal_lane"]
    if shape == 1:
        cases, lane = [cases[lane]], 0
    inputs = [case["input_ids"] for case in cases]
    if any(tok.encode(case["prompt"], add_special_tokens=False).ids != ids for case, ids in zip(cases, inputs, strict=True)):
        raise ValueError("Native input IDs do not match the frozen prompt")
    width = max(map(len, inputs))
    pad = net.config.pad_token_id
    padded = [[pad] * (width - len(row)) + row for row in inputs]
    mask = [[0] * (width - len(row)) + [1] * len(row) for row in inputs]
    probe = Intervention(width, lane, native, target, index, plan["mutable"])
    stops = set(plan["stops"])
    if index is not None and (native[index] in stops or target[index] in stops):
        raise ValueError("Only a nonterminal action may be forced")
    settings = GenerationConfig(max_new_tokens=plan["cap"], do_sample=False, pad_token_id=pad,
                                eos_token_id=sorted(stops), use_cache=True)
    with olmo_layer_rope(net):
        result = net.generate(input_ids=torch.tensor(padded, device=net.device),
                              attention_mask=torch.tensor(mask, device=net.device),
                              generation_config=settings, logits_processor=[probe]).tolist()
    if any(row[:width] != pref for row, pref in zip(result, padded, strict=True)):
        raise ValueError("Padded native prompt changed")
    outcome = prior.OLD.score(cases[lane], tok, inputs[lane], result[lane][width:], stops)
    if index is not None and (probe.proof is None or outcome["tokens"][index] != target[index]):
        raise ValueError("The single-action release failed to apply exactly at the intended point")
    output = archive.words(outcome)
    layout = [{"id": case["id"], "input_ids": case["input_ids"]} for case in cases]
    return {"id": case_id, "shape": shape, "lane_zero_based": lane, "prefill_width": width, "ordered_lanes": layout,
            "input_ids": inputs[lane], "target_tokens_including_natural_eos": output, "native_terminal": outcome["terminal"],
            "completion": outcome["finish"], "strict": outcome["strict"], "correct": outcome["correct"], "score": outcome["score"],
            "intervention": probe.proof, "tokens": len(output)}


def first_fork(native, target, stops):
    index = next((i for i, (a, b) in enumerate(zip(native, target)) if a != b), None)
    if index is None or set((native[index], target[index])) & set(stops):
        return None
    return index


def focal(mapping, key):
    return next(row for row in mapping if row["id"] == key)


def alternate(role, previous, tok, plan, key, shape, target):
    own = previous["target_tokens_including_natural_eos"]
    index = first_fork(own, target, plan["stops"])
    if index is None:
        return None
    return run(role, tok, plan, key, shape, native=own, target=target, index=index)


def fitted_path(outcome, model, certification):
    action = outcome["intervention"]
    return {"id": outcome["id"], "shape": outcome["shape"], "input_ids": outcome["input_ids"],
            "tokens": outcome["target_tokens_including_natural_eos"], "strict": outcome["strict"],
            "native": action is None, "forced_steps": [action["offset"]] if action is not None else [],
            "forced_competition": action, "batch_ids": [lane["id"] for lane in outcome["ordered_lanes"]],
            "focal_lane": outcome["lane_zero_based"], "model": model, "certification": certification,
            "native_terminal": outcome["native_terminal"], "score": outcome["score"]}


@torch.inference_mode()
def check(plan):
    previous = prior.freeze()
    b4_expected = prior.READ(plan["projection_raw"])["B4"]
    old_anchor = prior.READ(plan["incumbent_raw"])["B4"]
    models = previous["models"] | {projection.ROLE: prior.READ(projection.MODEL), ANCHOR: prior.READ(projection.WARM_MODEL)}
    offset = plan["source_offset"]
    raw = {r: focal(prior.READ(path)["rows"], POSITIVE) for r, path in plan["source_raw"].items()}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        guarded, tok = prior.model({"models": models}, prior.CHILD, device)
        witness = run(guarded, tok, plan, POSITIVE, 4, native=archive.words(raw[prior.CHILD]),
                      target=archive.words(raw[prior.PARENT]), index=offset)
        if not witness["strict"] or witness["tokens"] != 85:
            raise ValueError("Failed to reproduce the formerly verified positive source witness")
        fallback = fitted_path(witness, prior.CHILD, "source_fallback_one_action_verified_strict")
        write_json(SOURCE, {"pins": {str(LOCK): sha(LOCK)}, "paths": [fallback],
                            "guarded_b4_verified_strict_witness": witness})
        print("source witness", SOURCE, witness["tokens"], witness["native_terminal"], flush=True)
        del guarded
        model, tokenizer = prior.model({"models": models}, projection.ROLE, device)
        natural, tested = {}, {}
        for key in (POSITIVE, NEGATIVE):
            natural[key], tested[key] = {}, {}
            b4 = run(model, tokenizer, plan, key, 4)
            if b4["target_tokens_including_natural_eos"] != archive.words(focal(b4_expected, key)):
                raise ValueError("Projection did not reproduce the previously qualified free B4 output")
            natural[key]["B4"] = b4
            print("projection natural", key, 4, b4["tokens"], b4["strict"], flush=True)
            b1 = run(model, tokenizer, plan, key, 1)
            natural[key]["B1"] = b1
            print("projection natural", key, 1, b1["tokens"], b1["strict"], flush=True)
            for shape in (4, 1):
                label = f"B{shape}"
                current = natural[key][label]
                if key == POSITIVE:
                    if current["strict"]:
                        tested[key][label] = {"label": "natural_strict_no_intervention", "trajectory": current}
                    else:
                        candidate = alternate(model, current, tokenizer, plan, key, shape, witness["target_tokens_including_natural_eos"])
                        tested[key][label] = {"label": "one_action_toward_verified_source", "trajectory": candidate}
                elif current["completion"] == "eos" and current["tokens"] <= 128 and not current["strict"]:
                    counter = alternate(model, current, tokenizer, plan, key, shape, archive.words(focal(old_anchor, key)))
                    tested[key][label] = {"label": "natural_short_negative", "trajectory": current, "opposite_long_branch_test": counter}
                else:
                    candidate = alternate(model, current, tokenizer, plan, key, shape, b4["target_tokens_including_natural_eos"])
                    tested[key][label] = {"label": "one_action_toward_short_archived_branch", "trajectory": candidate}
                outcome = tested[key][label]["trajectory"]
                print("projection target", key, label, tested[key][label]["label"],
                      None if outcome is None else (outcome["tokens"], outcome["strict"], outcome["intervention"]), flush=True)
        good, negative = [], []
        for key, shapes in tested.items():
            for result in shapes.values():
                outcome = result["trajectory"]
                if outcome is None or outcome["native_terminal"] not in plan["stops"]:
                    continue
                if key == POSITIVE and outcome["strict"]:
                    good.append(fitted_path(outcome, projection.ROLE, result["label"]))
                elif key == NEGATIVE and not outcome["strict"] and outcome["tokens"] <= 128:
                    negative.append(fitted_path(outcome, projection.ROLE, result["label"]))
        write_json(TARGETS, {"pins": {str(path): sha(path) for path in (LOCK, SOURCE)}, "paths": good,
                             "negative_paths": negative, "source_fallback_paths": [fallback],
                             "natural_projection": natural, "candidate_projection": tested})
    print(TARGETS, flush=True)


if __name__ == "__main__":
    check(freeze())
