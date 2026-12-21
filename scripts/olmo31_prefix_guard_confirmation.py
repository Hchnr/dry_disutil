"""Prospective two-prompt confirmation of the native-action guard."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import olmo31_causal_ffn_prefix_guard as guard
from scripts.ifeval_run import sha, verify, write_json

REPORT = guard.REPORT / "confirmation"
WORK = guard.WORK / "confirmation"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
OLD = guard.OLD
ROLES = ("anchor", "code31", "previous", "writeback")
TASKS = (
    ("last_nonempty", "groups",
     "Return a list containing the last item of each nonempty inner list, in the original order.",
     (([[], [4], [9, 1], []], [4, 1]), ([[0, -1], [8], [1, 4]], [-1, 8, 4]), ([], []))),
    ("count_again", "labels",
     "Return the labels that occur at least twice, each once and ordered by the position of its second occurrence.",
     ((['b', 'a', 'a', 'b', 'b'], ['a', 'b']), (['z', 'x', 'z', 'y', 'x', 'z'], ['z', 'x']), ([], []))),
    ("shelf_balance", "events",
     "Each event is a (label, change) pair. Add all changes for each label. Return sorted labels with a positive total.",
     (([('blue', 3), ('red', 2), ('blue', -4), ('red', 1)], ['red']), ([('g', -1), ('a', 2), ('g', 3)], ['a', 'g']), ([], []))),
    ("share_turns", "sizes",
     "Starting at 0, assign each integer index to a group in order, where sizes gives the number of indices per group. Return each group's indices whose index is even, retaining groups with no even indices.",
     (([1, 2, 0, 3], [[0], [2], [], [4]]), ([0, 2, 1], [[], [0], [2]]), ([], []))),
    ("brightest_patch", "grids",
     "For each nonempty inner list, compute maximum minus minimum. Return the zero-based index of the inner list with greatest difference. Break ties by earliest index. Ignore empty inner lists. Return -1 if all are empty.",
     (([[], [4, 8], [1, 5], [10]], 1), ([[2], [-1, 1], [9, 0]], 2), ([[], []], -1))),
    ("start_runs", "flags",
     "Return the zero-based start index of every maximal run of True values in the input list of booleans.",
     (([True, True, False, True, False], [0, 3]), ([False, True, True, False, True], [1, 4]), ([], []))),
    ("step_ladder", "heights",
     "Return the length of the longest consecutive segment whose adjacent values increase by exactly one. Return 0 for an empty list.",
     (([3, 4, 6, 7, 8, 8], 3), ([2, 1, 2, 3, 0, 1, 2, 3], 4), ([], 0))),
    ("open_catalog", "entries",
     "Each entry is a (name, tag) pair. Return a dictionary mapping each tag to the distinct names paired with it in first-appearance order.",
     (([('a', 'x'), ('b', 'x'), ('a', 'x'), ('b', 'y')], {'x': ['a', 'b'], 'y': ['b']}),
      ([('r', 'a'), ('r', 'b'), ('p', 'b')], {'a': ['r'], 'b': ['r', 'p']}), ([], {}))),
    ("crate_path", "moves",
     "Start at zero. Each move is an integer added to the current location. Return how many moves finish at a location visited before. Count zero as visited at the start.",
     (([1, -1, 2, -2, 2], 3), ([0, 0, 1, 1, -1], 3), ([], 0))),
    ("middle_mark", "lanes",
     "For each nonempty inner list return its value at index (length minus one) divided by two with floor rounding. Skip empty lists and preserve the order of the other lists.",
     (([[], [5, 2], [1, 8, 2], [9, 7, 2, 1]], [5, 8, 7]), ([[0], [-1, 9]], [0, -1]), ([], []))),
    ("reverse_until_zero", "numbers",
     "In a list of integers, reverse every maximal consecutive block of nonzero entries. Keep zeros at their original indexes.",
     (([1, -2, 0, 3, 4, 0, 0, 9], [-2, 1, 0, 4, 3, 0, 0, 9]),
      ([0, 1, 0, 5, -1, 3], [0, 1, 0, 3, -1, 5]), ([], []))),
    ("join_smallest", "scores",
     "Each item is a (group, value) pair. Return (group, minimum value) pairs sorted first by minimum value ascending and then by group name ascending.",
     (([('c', 3), ('a', 2), ('c', 1), ('b', 1)], [('b', 1), ('c', 1), ('a', 2)]),
      ([('z', 0), ('a', -1), ('z', -2)], [('z', -2), ('a', -1)]), ([], []))),
)


def freeze():
    previous = guard.freeze()
    old = OLD.freeze()
    if LOCK.exists():
        plan = guard.READ(LOCK)
        for source, digest in plan["pins"].items():
            verify(Path(source), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    seen = {q["id"] for g, rows in guard.READ(OLD.CASES).items() if g.startswith("math") for q in rows}
    texts = {OLD.stable_text(q["question"]) for rows in guard.READ(OLD.CASES).values() for q in rows}
    source = Path("data/diagnostics/gsm8k.jsonl")
    manifest = Path("data/diagnostics/manifest.json")
    verify(source, guard.READ(manifest)[source.name])
    math = sorted([q for q in OLD.inventory("gsm8k", texts) if q["id"] not in seen],
                  key=lambda q: OLD.order("native-prefix-guard-prospective-v1", q["id"]))[:40]
    if len(math) != 40:
        raise ValueError("Incomplete arithmetic panel")
    groups = {key: [] for key in OLD.LIMITS}
    for q in math:
        groups["math_canonical"].append(q | {"prompt": "Work through the arithmetic in this problem. Write the "
                                                        "exact result after Answer: on its own line.\n\n"
                                                        + q["question"] + "\n"})
        groups["math_reordered"].append(q | {"prompt": q["question"] + "\n\nShow your calculation. Finish with "
                                                        "Answer: and the exact number.\n"})
    for name, arg, task, unit in TASKS:
        q = {"id": f"native-prefix-guard/{name}", "task": "humaneval",
             "question": f'def {name}({arg}):\n    """{task}"""\n',
             "tests": [f"assert {name}({inp!r}) == {answer!r}" for inp, answer in unit]}
        groups["code_completion"].append(q | {"prompt": q["question"]})
        groups["code_closed"].append(q | {"prompt": f"Write the entire Python function {name}({arg}). "
                                                    f"{task} Return the completed function in a Python code "
                                                     "block.\n"})
    anchor = previous["recipient"]
    donor = old["sources"]["code"]
    old_model = guard.READ(guard.previous.BUILD)["checkpoints"]["writeback"]["model"]
    specs = {"anchor": anchor, "code31": donor, "previous": old_model}
    tokenizers = [Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json")) for spec in specs.values()]
    for rows in groups.values():
        for row in rows:
            values = [tok.encode(row["prompt"], add_special_tokens=False).ids for tok in tokenizers]
            if any(ids != values[0] for ids in values[1:]):
                raise ValueError("Confirmation prompts use different tokens")
            row["input_ids"] = values[0]
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    OLD.linear.controls.panel.probe.safety.reserved.write_private(CASES, groups)
    sources = (Path(__file__), guard.LOCK, OLD.LOCK, OLD.CASES, source, manifest, guard.previous.BUILD)
    plan = {"pins": {str(p): sha(p) for p in sources}, "cases_sha256": sha(CASES),
            "sources": specs, "parameters": previous["parameters"], "batch": old["batch"], "limits": old["limits"],
            "stops": old["stops"], "seed": previous["seed"],
            "scope": "40 official GSM8K questions drawn without overlap with the entire preceding 96-task archive, "
                     "12 newly authored ordinary list and dictionary functions. Freeze all inputs, tests, metrics "
                     "and weights eligible for comparison before viewing confirmation results. The public math items "
                     "may have been in upstream training or other project tasks. Use two prompts per case. "
                     "Only the guarded model passing development preflight is authorized; require positive 95% paired "
                     "lower bounds versus both the strongest intact teacher and the previous physical writeback."}
    write_json(LOCK, plan)
    print("prelocked", {g: len(r) for g, r in groups.items()}, sha(LOCK), flush=True)
    return plan


def model_spec(plan, role):
    if role in plan["sources"]:
        return plan["sources"][role]
    build = guard.READ(guard.BUILD)
    verify(guard.LOCK, build["protocol_sha256"])
    if build["checkpoints"] is None:
        raise ValueError("The guarded candidate did not meet the frozen development criteria")
    return build["checkpoints"][role]["model"]


@torch.inference_mode()
def run(plan, role, device):
    spec = model_spec(plan, role)
    root = Path(spec["path"])
    for file, digest in spec["shards"].items():
        verify(root / file, digest)
    model = OLD.BASE.common.load_model(root, device)
    if sum(w.numel() for w in model.parameters()) != plan["parameters"]:
        raise ValueError("Confirmation budget changed")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    for group, rows in guard.READ(CASES).items():
        prefix = f"{role}_{group}"
        proof, raw = REPORT / (prefix + ".json"), WORK / (prefix + ".json")
        if proof.exists():
            info = guard.READ(proof)
            verify(LOCK, info["protocol_sha256"])
            verify(raw, info["raw_sha256"])
            if info["checkpoint"] != spec:
                raise ValueError("Confirmation checkpoint changed")
            continue
        max_prompt = (max(len(q["input_ids"]) for q in rows) + 63) // 64 * 64
        context = (max_prompt + plan["limits"][group] + 127) // 128 * 128
        batch = plan["batch"]
        with decoder_layer_rope():
            native = SpliceDecoder(model, batch=batch, context=context, physical_batch=batch, max_prompt=max_prompt)
            trials = [{"case": row, "common": [], "native_first": None, "donor_suffix": [], "foil_suffix": []}
                      for row in rows]
            result = guard.REPLAY.release(native, tok, trials, group, plan)
        del native
        OLD.linear.controls.panel.probe.safety.reserved.write_private(raw, result)
        score = guard.REPLAY.score_field(group)
        write_json(proof, {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw), "checkpoint": spec,
                           "passes": sum(q[score] for q in result.values()), "total": len(rows)})
        print(role, group, len(rows), sum(q[score] for q in result.values()), flush=True)


def report(plan):
    archive = guard.READ(CASES)
    rng = np.random.default_rng(plan["seed"])
    details, receipts = {}, {}
    draws, points = {}, {}
    for pair in (("math_canonical", "math_reordered"), ("code_completion", "code_closed")):
        cohort = [q["id"] for q in archive[pair[0]]]
        if cohort != [q["id"] for q in archive[pair[1]]]:
            raise ValueError("Unpaired confirmation cohorts")
        indexes = rng.integers(0, len(cohort), (30000, len(cohort)))
        for role in ROLES:
            both = []
            for group in pair:
                path = REPORT / f"{role}_{group}.json"
                meta = guard.READ(path)
                verify(LOCK, meta["protocol_sha256"])
                verify(Path(meta["raw"]), meta["raw_sha256"])
                if meta["checkpoint"] != model_spec(plan, role):
                    raise ValueError("Confirmation receipt specifies another checkpoint")
                receipts[str(path)] = sha(path)
                data = guard.READ(meta["raw"])
                if set(data) != set(cohort):
                    raise ValueError("Confirmation questions changed")
                score = guard.REPLAY.score_field(group)
                guesses = np.array([data[q][score] for q in cohort], dtype=int)
                details.setdefault(group, {})[role] = int(guesses.sum())
                both.append(guesses)
            current = (both[0] + both[1]) * .5
            points[role] = points.get(role, 0.) + 50. * current.mean()
            draws[role] = draws.get(role, 0.) + 50. * current[indexes].mean(1)
    stronger = np.maximum(draws["anchor"], draws["code31"])
    comparisons = {
        "stronger": {"difference_pp": points["writeback"] - max(points["anchor"], points["code31"]),
                     "interval_pp": np.quantile(draws["writeback"] - stronger, [.025, .975]).tolist()},
        "previous": {"difference_pp": points["writeback"] - points["previous"],
                     "interval_pp": np.quantile(draws["writeback"] - draws["previous"], [.025, .975]).tolist()},
    }
    write_json(REPORT / "evaluation.json", {"protocol_sha256": sha(LOCK), "points": points,
                                           "details": details, "comparisons": comparisons, "evidence": receipts})
    print(points, comparisons, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", nargs="+", choices=("freeze", "report", *ROLES))
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    frozen = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        elif action == "report":
            report(frozen)
        else:
            with (OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                run(frozen, action, device)
