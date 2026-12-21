"""Test every new prompt-family win with native single-action replay."""

import argparse
import fcntl
from pathlib import Path

import torch

from scripts import olmo31_prompt_invariant_channel_map as experiment

io, trial, reach, native = experiment.io, experiment.trial, experiment.reach, experiment.native
REPORT, WORK = experiment.REPORT, experiment.WORK
LOCK = REPORT / "fork_replay_protocol.json"
ARMS = ("anchor", "removal_control", "relocated", "prompt_invariant")
MAX_DEFICIT, MAX_CONTROL_DISTANCE = 4.0, 0.75


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        for path, digest in p["pins"].items():
            io.verify(path, digest)
        return p
    p = experiment.freeze()
    raws = [WORK / f"{k}_raw.json" for k in ARMS]
    rows = {}
    for arm, path in zip(ARMS, raws, strict=True):
        io.verify(path, trial.read(REPORT / f"{arm}_outcomes.json")["raw_sha256"])
        record = trial.read(path)
        io.verify(experiment.LOCK, record["protocol_sha256"])
        rows[arm] = record["rows"]
    targets = []
    for key, old in rows["anchor"].items():
        if old["primary"] or rows["removal_control"][key]["primary"]:
            continue
        for arm in ("relocated", "prompt_invariant"):
            good = rows[arm][key]
            if not good["primary"]:
                continue
            i = next((j for j, (a, b) in enumerate(zip(old["tokens"], good["tokens"])) if a != b), None)
            if i is None:
                raise ValueError("A real gain has no divergent emitted action")
            family_index = next(j for j, x in enumerate(p["positives"]) if x["id"] == good["family"])
            record = {"id": key, "domain": good["domain"], "family": good["family"], "index": i, "role": arm,
                      "base": old["tokens"][i], "choice": good["tokens"][i], "prefix": old["tokens"][:i],
                      "matching_gate_positive": [i, family_index] in good["all_gate_indices"]}
            existing = next((r for r in targets if all(r[k] == record[k] for k in ("id", "index", "base", "choice"))), None)
            if existing is None:
                targets.append(record | {"also_reproduced_by": []})
            else:
                existing["also_reproduced_by"].append(record["role"])
    p = {"pins": {str(f): io.sha(f) for f in (Path(__file__), experiment.LOCK, *raws)}, "targets": targets,
         "criterion": "Take all strict wins versus both anchor and removal. Test each unique first emitted divergence "
         "on the unmodified native model, after the identical natural history. Require the new action to be among "
         "the four highest full-vocabulary choices and at most 4 logits below the original winner. The control is "
         "the closest distinct top-four action within 0.75 logit of its deficit if one exists. Force one token, "
         "release all later decisions and score author plus boundary assertions/real EOS. No teacher or student "
         "weight or threshold changes; these are exposed same-family examples."}
    io.write_json(LOCK, p)
    return p


def passed(model, tok, domain, item, raw):
    return experiment.family.evaluate_text(domain, item, tok.decode(raw["tokens"], skip_special_tokens=False), raw["finish"])


@torch.inference_mode()
def run(plan, device):
    exp = experiment.freeze()
    model, tok = native.load_model(exp["anchor"], device)
    archive = trial.read(WORK / "anchor_raw.json")["rows"]
    outcomes = {}
    for domain, queue in exp["evaluation_variants"].items():
        lookup = {q["id"]: q for q in queue}
        selected = [r for r in plan["targets"] if r["domain"] == domain]
        if not selected:
            continue
        watches = {}
        for row in selected:
            watches.setdefault(row["id"], {})[row["index"]] = row["choice"]
        clean, choices = reach.trace(model, tok, exp, domain, queue, watches=watches)
        if any(not reach.equal_path(raw, archive[k]) for k, raw in clean.items()):
            raise ValueError("The no-intervention anchor changed the archived path")
        for n, row in enumerate(selected):
            k = row["id"]
            base, target = row["base"], row["choice"]
            state = choices[k][row["index"]]
            scores = dict(zip(state["ids"], state["scores"], strict=True))
            if state["ids"][0] != base:
                raise ValueError("The same natural prefix changed its original action")
            distance = scores[base] - state["proposal_score"]
            candidates = [w for w in state["ids"][:4] if w not in (base, target) and w not in exp["stops"]
                          and abs(scores[base] - scores[w] - distance) <= MAX_CONTROL_DISTANCE]
            comparator = min(candidates, key=lambda w: abs(scores[base] - scores[w] - distance)) if candidates else None
            outcome = row | {"teacher_action_text": tok.decode([target]), "anchor_action_text": tok.decode([base]),
                             "anchor_top4": state["ids"][:4], "anchor_deficit": distance,
                             "comparator": comparator, "runs": {}}
            if target in state["ids"][:4] and distance <= MAX_DEFICIT:
                for arm, word in (("same_action", base), ("one_action", target), ("matched", comparator)):
                    if word is None:
                        continue
                    observed, _ = reach.trace(model, tok, exp, domain, queue, forced={k: row["prefix"] + [word]})
                    untouched = set(observed) - ({k} if arm != "same_action" else set())
                    if any(not reach.equal_path(observed[q], clean[q]) for q in untouched):
                        raise ValueError("An untouched member of the native batch changed")
                    result = observed[k]
                    grade = passed(model, tok, domain, lookup[k], result)
                    outcome["runs"][arm] = {"action": word, "finish": result["finish"],
                                              "tokens": len(result["tokens"]), **grade}
            outcomes[f"{domain}/{n}/{k}"] = outcome
            io.write_json(REPORT / "fork_replay.json", {"protocol_sha256": io.sha(LOCK), "outcomes": outcomes})
            print("rediscovered fork", outcome, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    plan = freeze()
    with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        run(plan, device)
