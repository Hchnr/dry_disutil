"""Test whether short teacher branches rescue the anchor under a shared token budget."""

import argparse
from collections import defaultdict

import torch

from scripts import math_counterfactual_protocol as protocol
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events

OUTCOME = REPORTS / "math_counterfactual_replay.json"
WIDTHS = (1, 8)
MAX_DIVERGENCE = 144


def read_discovery():
    traces = {}
    files = {}
    for role in protocol.FIT_NAMES:
        path = protocol.WORK / f"discovery_{role}.json"
        data = read_json(path)
        verify(protocol.LOCK, data["lock_sha256"])
        verify(protocol.receipt(role), data["checkpoint_sha256"])
        traces[role] = {row["id"]: row for row in data["rows"]}
        files[role] = sha(path)
    return traces, files


def first_split(a, b):
    for i, (left, right) in enumerate(zip(a, b, strict=False)):
        if left != right:
            return i
    return None


def picks(frozen, tok, traces):
    viable = []
    counts = defaultdict(int)
    for sample in frozen["discovery"]:
        row = sample["row"]
        code, math = (traces[role][row["id"]] for role in protocol.FIT_NAMES)
        counts["math_correct_nonstruncated"] += bool(math["correct"] and math["finish"] != "length")
        counts["code_correct_nonstruncated"] += bool(code["correct"] and code["finish"] != "length")
        if not math["correct"] or math["finish"] == "length" or code["correct"]:
            continue
        counts["natural_math_win_code_raw_failure"] += 1
        code_ids, math_ids = code["generated"], math["generated"]
        split = first_split(code_ids, math_ids)
        if split is None or split >= MAX_DIVERGENCE or split < 2:
            continue
        for width in WIDTHS:
            end = split + width
            if end >= min(len(math_ids), len(code_ids)):
                continue
            proposed = math_ids[:end]
            injected_text = tok.decode(proposed, skip_special_tokens=False)
            if events(injected_text, row["answer"]):
                counts["rejected_visible_answer"] += 1
                continue
            viable.append({"case": row["id"], "split": split, "width": width, "prompt": sample["input"],
                           "budget": sample["limit"], "target_donor": proposed, "target_anchor": code_ids[:end],
                           "answer": row["answer"], "row": row})
    return sorted(viable, key=lambda trial: (trial["width"], trial["split"], trial["case"])), dict(counts)


def freeze():
    locked, settings, tok = protocol.freeze()
    traces, trace_hashes = read_discovery()
    candidates, counts = picks(locked, tok, traces)
    discovery_cost = sum(
        len(item["input"]) + len(traces[role][item["row"]["id"]]["generated"])
        for role in protocol.FIT_NAMES for item in locked["discovery"]
    )
    budget = protocol.CONSTRUCTION_LIMIT - discovery_cost
    guards = locked["code_guard"]
    remaining = budget - sum(map(len, guards))
    chosen = []
    for trial in candidates:
        n = len(trial["prompt"])
        rollout = 2 * (n + trial["budget"])
        fit = 2 * (n + len(trial["target_donor"]))
        if remaining >= rollout + fit:
            chosen.append(trial | {"upper_bound_replay_tokens": rollout, "reserved_fit_tokens": fit})
            remaining -= rollout + fit
    result = {"protocol_sha256": sha(protocol.LOCK), "script_sha256": sha(__file__),
              "discovery_receipts": trace_hashes, "discovery_counts": counts,
              "natural_branch_options": len(candidates), "replicate_budget": protocol.CONSTRUCTION_LIMIT,
              "discovery_input_tokens": discovery_cost, "reserved_code_guard_tokens": sum(map(len, guards)),
              "unspent_upper_bound_tokens": remaining, "chosen": chosen}
    if protocol.BRANCHES.exists() and read_json(protocol.BRANCHES) != result:
        raise ValueError("Causal replay policy changed after freeze")
    if not protocol.BRANCHES.exists():
        write_json(protocol.BRANCHES, result)
    return result, settings, tok


def cases(trial):
    rows = []
    for role in ("donor", "anchor"):
        id_ = f"{trial['case']}/{trial['width']}/{role}"
        prefix = trial[f"target_{role}"]
        row = dict(trial["row"], id=id_)
        rows.append({"row": row, "input": trial["prompt"] + prefix,
                     "prefix": prefix, "limit": trial["budget"] - len(prefix)})
    return rows


@torch.inference_mode()
def replay(device):
    frozen, settings, tok = freeze()
    if OUTCOME.exists():
        raise FileExistsError(OUTCOME)
    items = [item for trial in frozen["chosen"] for item in cases(trial)]
    if not items:
        write_json(OUTCOME, {"lock_sha256": sha(protocol.BRANCHES), "rows": [], "pairs": [],
                             "preflight": None, "replay_input_tokens": 0,
                             "discovery_counts": frozen["discovery_counts"]})
        print("No eligible short branch inside the frozen construction budget", frozen["discovery_counts"], flush=True)
        return
    torch.cuda.set_device(device)
    model = protocol.load("code", device)
    rows, preflight = protocol.generate(model, items, tok, settings)
    by_id = {r["id"]: r for r in rows}
    pairs = []
    for trial in frozen["chosen"]:
        names = [item["row"]["id"] for item in cases(trial)]
        donor, control = (by_id[k] for k in names)
        repaired = bool(donor["correct"] and donor["finish"] != "length" and not control["correct"])
        verified = bool(events(donor["text"], trial["answer"]))
        pairs.append({"case": trial["case"], "width": trial["width"], "split": trial["split"],
                      "rescue": repaired and verified, "verified_gold_event": verified,
                      "donor_natural_completed": bool(donor["correct"] and donor["finish"] != "length"),
                      "anchor_replay_correct": bool(control["correct"]), "raw_ids": names})
    count = sum(len(item["input"]) + len(by_id[item["row"]["id"]]["generated"]) for item in items)
    write_json(OUTCOME, {"lock_sha256": sha(protocol.BRANCHES), "rows": rows, "pairs": pairs,
                         "preflight": preflight, "replay_input_tokens": count,
                         "discovery_counts": frozen["discovery_counts"]})
    print(pairs, "replay input tokens", count, sha(OUTCOME), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "replay"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "freeze":
        lock, _, _ = freeze()
        print(lock["discovery_counts"], lock["natural_branch_options"],
              [(r["case"], r["width"], r["split"]) for r in lock["chosen"]], flush=True)
    else:
        replay(args.device)
