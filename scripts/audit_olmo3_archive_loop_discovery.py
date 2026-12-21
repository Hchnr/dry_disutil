"""Screen archived construction cases and verify first-competition loop switches."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_native_margin as decode
from scripts import olmo3_native_margin_fit as exact
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = exact.REPORT / "cross_shape" / "archive_loop_discovery"
LOCK, SCREEN, RELEASE = (REPORT / f"{name}.json" for name in ("protocol", "screen", "release"))
ARMS = (prior.PARENT, prior.CHILD, exact.ROLE)


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    original = prior.pinned(prior.cross.LOCK)
    previous = prior.freeze()
    batches = []
    locked_kinds = {}
    for batch in previous["calibration"]:
        cohort = batch["cohort"]
        cases = original["old_repairs"] if cohort == "old_repairs" else original["sets"][cohort]
        order = [row["id"] for row in cases]
        labels = [row["id"] for row in batch["rows"]]
        start = order.index(labels[0])
        selected = order[start:start + len(labels)]
        if selected != labels:
            raise ValueError("Unexpected original batch composition")
        use = [row["id"] for row in batch["rows"] if cohort in ("support", "old_repairs") or row["kind"] != "filler"]
        batches.append({"cohort": cohort, "start": start, "batches": labels, "screen": use})
        locked_kinds.update((row["id"], row["kind"]) for row in batch["rows"] if row["id"] in use)
    archive = {}
    pins = [Path(__file__), prior.LOCK, prior.cross.LOCK, exact.REPORT / f"{exact.ROLE}.json", decode.FREE]
    for role in ARMS[:2]:
        archive[role] = {}
        for cohort in sorted({item["cohort"] for item in batches}):
            receipt = prior.radius.REPORT / f"{role}_{cohort}.json"
            raw = prior.radius.WORK / receipt.name
            verify(raw, prior.READ(receipt)["raw_sha256"])
            pins.extend((raw, receipt))
            archive[role][cohort] = str(raw)
    native_raw = exact.WORK / "archived_free_b4.json"
    verify(native_raw, prior.pinned(decode.FREE)["raw_sha256"])
    pins.append(native_raw)
    archive[exact.ROLE] = str(native_raw)
    data = {"pins": {str(path): sha(path) for path in pins}, "archive": archive, "gpu": 2, "batches": batches,
            "edited": previous["edited"], "cap": previous["cap"], "stops": previous["stops"], "prior_kinds": locked_kinds,
            "scope": "Only original support, old repaired guards, and former cross-prompt holdout rows already explicitly frozen as guard/construction trajectories in the consolidation protocol. Never screen ordinary unselected holdout siblings or newer public/fresh panels. Apply the same rule separately to guarded and exact against the archived parent.",
            "screening": {"new_cost": "Arm fails strict and either hits cap where parent naturally ended, or exceeds both 2x parent tokens and parent tokens plus 96.",
                          "new_repeat": "Arm fails strict and has an exact suffix motif of length 1-32 tokens occurring four times consecutively in the last 16 possible endpoints, with no such motif in parent.",
                          "cost_multiplier": 2, "cost_extra": 96, "motif_repeats": 4, "maximum_motif_tokens": 32, "endpoint_lookback": 16},
            "causality": "A single action at the first common-prefix competition then fully free decoding, both directions, same GPU and original siblings/left pad. Skip EOS forks and first competitions without an editable row. Verify the true native top and common prefix before applying any intervention. No EOS injection, no weight updates. Report full archived token-plus-terminal equality, comparable cost and repeat signatures separately."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, data)
    return data


def words(row):
    return row["tokens"] + ([row["terminal"]] if row["terminal"] is not None else [])


def motif(tokens, config):
    count = config["motif_repeats"]
    for end in range(len(tokens), max(0, len(tokens) - config["endpoint_lookback"]), -1):
        for size in range(1, min(config["maximum_motif_tokens"], end // count) + 1):
            pattern = tokens[end - size:end]
            if tokens[end - count * size:end] == pattern * count:
                return pattern
    return []


def screen(plan):
    if SCREEN.exists():
        return prior.pinned(SCREEN)
    sources = {role: {} for role in ARMS}
    for role in ARMS[:2]:
        for path in plan["archive"][role].values():
            sources[role].update((row["id"], row) for row in prior.READ(path)["rows"])
    sources[exact.ROLE] = {row["id"]: row for row in prior.READ(plan["archive"][exact.ROLE])["rows"]}
    results = []
    config = plan["screening"]
    for batch in plan["batches"]:
        for key in batch["screen"]:
            parent = sources[prior.PARENT][key]
            old = words(parent)
            old_motif = motif(parent["tokens"], config)
            for role in ARMS[1:]:
                after = sources[role][key]
                new = words(after)
                new_motif = motif(after["tokens"], config)
                bigger = len(new) >= max(config["cost_multiplier"] * len(old), len(old) + config["cost_extra"])
                cost = not after["strict"] and ((after["finish"] != "eos" and parent["finish"] == "eos") or bigger)
                repeat = not after["strict"] and bool(new_motif) and not old_motif
                step = next((i for i, pair in enumerate(zip(old, new)) if pair[0] != pair[1]), None)
                actions = [old[step], new[step]] if step is not None else []
                eligible = (cost or repeat) and bool(actions) and not set(actions) & set(plan["stops"]) and bool(
                    set(actions) & set(plan["edited"]))
                results.append({"id": key, "role": role, "cohort": batch["cohort"], "old_kind": plan["prior_kinds"][key],
                                "new_cost": bool(cost), "new_repeat": bool(repeat), "first_different": step,
                                "actions": actions, "eligible": bool(eligible), "old_tokens": len(old), "new_tokens": len(new),
                                "old_finish": parent["finish"], "new_finish": after["finish"], "old_strict": parent["strict"],
                                "new_strict": after["strict"], "old_motif": old_motif, "new_motif": new_motif})
    report = {"pins": {str(LOCK): sha(LOCK)}, "rows": results}
    write_json(SCREEN, report)
    return report


class Switch(LogitsProcessor):
    def __init__(self, width, lane, stem, native, alternate):
        self.width, self.lane, self.stem, self.native, self.alternate = width, lane, stem, native, alternate
        self.competition = None

    def __call__(self, ids, scores):
        if ids.shape[-1] - self.width != len(self.stem):
            return scores
        row = scores[self.lane]
        if ids[self.lane, self.width:].tolist() != self.stem or int(row.argmax()) != self.native:
            return scores
        norm = torch.logsumexp(row, 0)
        self.competition = {"native": self.native, "alternate": self.alternate,
                            "logits": [float(row[token]) for token in (self.native, self.alternate)],
                            "probabilities": [float(torch.exp(row[token] - norm)) for token in (self.native, self.alternate)]}
        forced = scores.clone()
        forced[self.lane].fill_(-torch.inf)
        forced[self.lane, self.alternate] = row[self.alternate]
        return forced


def release(net, tok, plan, cases, lane, old_words, new_words, step):
    prompt_ids = [case["input_ids"] for case in cases]
    width = max(map(len, prompt_ids))
    pad = net.config.pad_token_id
    padded = [[pad] * (width - len(r)) + r for r in prompt_ids]
    mask = [[0] * (width - len(r)) + [1] * len(r) for r in prompt_ids]
    processor = Switch(width, lane, old_words[:step], old_words[step], new_words[step])
    stops = set(plan["stops"])
    settings = GenerationConfig(max_new_tokens=plan["cap"], do_sample=False, pad_token_id=pad,
                                eos_token_id=sorted(stops), use_cache=True)
    with olmo_layer_rope(net):
        output = net.generate(input_ids=torch.tensor(padded, device=net.device),
                              attention_mask=torch.tensor(mask, device=net.device),
                              generation_config=settings, logits_processor=[processor]).tolist()
    if output[lane][:width] != padded[lane]:
        raise ValueError("The native fixed geometry changed prompt IDs")
    record = prior.OLD.score(cases[lane], tok, prompt_ids[lane], output[lane][width:], stops)
    produced = words(record)
    return {"applied": processor.competition is not None, "competition": processor.competition,
            "native_target_text": tok.decode([old_words[step]], skip_special_tokens=False),
            "alternate_target_text": tok.decode([new_words[step]], skip_special_tokens=False),
            "exact_other_archived_path": produced == new_words, "tokens": len(produced), "finish": record["finish"],
            "strict": record["strict"], "motif": motif(record["tokens"], plan["screening"])}


@torch.inference_mode()
def audit(plan, selected):
    results = [r for r in selected["rows"] if r["eligible"]]
    if not results:
        write_json(RELEASE, {"pins": {str(SCREEN): sha(SCREEN)}, "rows": [], "reason": "No eligible competition"})
        return
    previous = prior.freeze()
    models = decode.models(previous)
    inputs = prior.pinned(prior.cross.LOCK)
    batches = {key: item for item in plan["batches"] for key in item["screen"]}
    archives = {role: {} for role in ARMS}
    for role in ARMS[:2]:
        for name in plan["archive"][role].values():
            archives[role].update((r["id"], words(r)) for r in prior.READ(name)["rows"])
    archives[exact.ROLE] = {r["id"]: words(r) for r in prior.READ(plan["archive"][exact.ROLE])["rows"]}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        needed = {prior.PARENT, *(r["role"] for r in results)}
        nets = {role: prior.model({"models": models}, role, device) for role in ARMS if role in needed}
        for r in results:
            key, role = r["id"], r["role"]
            group = batches[key]
            source = inputs["old_repairs"] if group["cohort"] == "old_repairs" else inputs["sets"][group["cohort"]]
            cases = source[group["start"]:group["start"] + len(group["batches"])]
            lane = group["batches"].index(key)
            r["forward_parent_to_arm"] = release(*nets[prior.PARENT], plan, cases, lane, archives[prior.PARENT][key],
                                                archives[role][key], r["first_different"])
            r["reverse_arm_to_parent"] = release(*nets[role], plan, cases, lane, archives[role][key], archives[prior.PARENT][key],
                                                r["first_different"])
            print(key, role, r["forward_parent_to_arm"], r["reverse_arm_to_parent"], flush=True)
    write_json(RELEASE, {"pins": {str(SCREEN): sha(SCREEN)}, "rows": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "release"))
    cli = parser.parse_args()
    study = freeze()
    selected = screen(study)
    print("screen", Counter((r["role"], r["new_cost"], r["new_repeat"], r["eligible"]) for r in selected["rows"]),
          [{k: r[k] for k in ("id", "role", "old_kind", "actions", "old_tokens", "new_tokens")}
           for r in selected["rows"] if r["new_cost"] or r["new_repeat"]], flush=True)
    if cli.stage == "release":
        audit(study, selected)
