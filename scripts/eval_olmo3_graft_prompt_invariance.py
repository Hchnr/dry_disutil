"""Test prompt and identifier changes while keeping two archive programs' functions fixed."""

import argparse
from collections import Counter
from pathlib import Path
import re
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import eval_olmo3_archive_branch_graft as parent_panel
from scripts.ifeval_run import sha, verify, write_json


runner, graft, prior = parent_panel.runner, parent_panel.graft, parent_panel.prior
REPORT = graft.REPORT / "prompt_invariance"
WORK = graft.WORK / REPORT.name
LOCK, CASES, RESULT = REPORT / "protocol.json", WORK / "cases.json", REPORT / "paired.json"
ROLES = (graft.parent.ROLE, graft.ROLE)
SIZE, GPU, CAP, SEED = 16, 1, 768, 202612200652

SLICE = (
    "Given integers values, a positive period and any integer marker, how many pairs of endpoints delimit a nonempty "
    "contiguous segment with total congruent to marker? Count every pair of endpoints once, not every distinct sequence.",
    "For every inclusive index interval [i, j] of values with i <= j, consider the sum of the entries from i through j. "
    "Find the number of intervals for which the sum minus marker is divisible by positive period. Entries can be negative.",
    "Return an integer count of all contiguous runs whose remainder modulo period equals the remainder of marker. "
    "The period is positive, the runs may not be empty, and repeated runs at different positions count independently.",
    "Think of choosing a start and an end in the integer list values. Require start <= end and sum the intervening "
    "entries, including both endpoints. Count each choice when subtracting the signed marker gives a multiple of positive period.",
    "How many different nonempty substrings of the integer sequence, distinguished by their starting and ending indices, "
    "have totals in marker's congruence class modulo period? A modulus of one is allowed, and values and marker may be signed.",
    "Count the possible contiguous selections in values. Each selection has positive length and is counted exactly when "
    "its sum differs from the signed integer marker by an integer times period. The given period is at least one.",
    "Take every half-open interval [i, j) of array positions for which 0 <= i < j <= len(values). Return the number whose "
    "sum is congruent to marker under the positive modulus period, even when values or marker contain negative integers.",
    "From a list of arbitrary signed charges, return the number of nonempty consecutive blocks whose charge total "
    "has the same residue as marker for the positive divisor period. Identical totals from different blocks still count.",
)
INVENTORY = (
    "There are two integer sequences in groups. Count pairs of positions, one from the first sequence and one from "
    "the second, such that their labels sum to a value congruent to marker modulo the positive number period.",
    "Given two bags of labels stored as a tuple of lists, return the number of index pairs for which (first label + "
    "second label - marker) modulo the positive period is zero. Repeated labels are distinct by index.",
    "Form the Cartesian product of positions in the two lists inside groups. Count the choices whose signed labels "
    "sum to the residue of marker under positive period. Keep duplicates as separate choices.",
    "A pair draws exactly one entry from each of the two lists in groups. It qualifies if the sum of the two integers "
    "minus the signed marker can be evenly divided by period, which is positive. Return the total including duplicates.",
    "The two lists in groups hold integer inventory labels. Count how many ordered pairs, with first entry drawn "
    "from the first list and second from the second list, make their total minus marker divisible by positive period.",
    "Choose indices i and j in the first and second lists of groups. This pair is valid when the sum of the labels "
    "at i and j is congruent to marker modulo period. Return the number of pairs; the modulus is strictly positive.",
    "Return the number of ways to select a position from each list in groups so that their combined value balances "
    "marker in arithmetic modulo positive period. Formally their sum minus marker should have remainder zero.",
    "Consider a grid with one row per item of groups[0] and one column per item of groups[1]. The cell is marked "
    "when the sum of the row and column labels differs from marker by a multiple of positive period. Count the marked cells.",
)


def freeze():
    if LOCK.exists():
        frozen = prior.pinned(LOCK)
        verify(CASES, frozen["cases_sha256"])
        return frozen
    prior.pinned(graft.FREE)
    models = {graft.parent.ROLE: prior.READ(graft.parent.MODEL), graft.ROLE: prior.READ(graft.MODEL)}
    token_paths = [Path(entry["path"]) / "tokenizer.json" for entry in models.values()]
    if len({sha(path) for path in token_paths}) != 1:
        raise ValueError("Use precisely one shared tokenizer in the paraphrase comparison")
    tokenizer = Tokenizer.from_file(str(token_paths[0]))
    archive = prior.pinned(graft.archive.LOCK)["cases"]
    frozen = []
    known_inputs = {tuple(row["input_ids"]) for row in archive}
    specifications = ((graft.POSITIVE, SLICE, "slice", "count_periodic_blocks",
                       "count = 0\n    for i in range(len(values)):\n        for j in range(i+1,len(values)+1):\n"
                       "            if (sum(values[i:j])-marker) % period == 0:\n                count += 1\n    return count"),
                      (graft.SHORT, INVENTORY, "inventory", "count_balanced_inventory_positions",
                       "return sum((a+b-marker)%period == 0 for a in groups[0] for b in groups[1])"))
    for index in range(8):
        for key, prompts, family, alternate, reference in specifications:
            original, = (item for item in archive if item["id"] == key)
            rename = index >= 4
            new_name = alternate if rename else original["function"]
            heading = original["heading"].replace(f"def {original['function']}(", f"def {new_name}(", 1)
            tests = [re.sub(rf"\b{original['function']}\b", new_name, expr) for expr in original["tests"]]
            row = {"id": f"prompt-invariance-{family}-{index}", "archive_origin": key, "family": family,
                   "setting": "renamed" if rename else "same_name", "prompt_variant": index,
                   "function": new_name, "heading": heading, "tests": tests, "question": prompts[index]}
            prompt = prior.OLD.prior.code_prompt(row)
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            if tuple(ids) in known_inputs:
                raise ValueError("The prompt should be different from all archive prompts and other variants")
            known_inputs.add(tuple(ids))
            if not runner.source.panel.program_score(row, f"```python\n{heading}\n    {reference}\n```")[0]:
                raise ValueError("The checked problem semantics changed under rewriting")
            frozen.append(row | {"prompt": prompt, "input_ids": ids})
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    runner.source.fixed.reserved.write_private(CASES, frozen)
    files = (Path(__file__), Path(runner.__file__), graft.archive.LOCK, graft.FIT, graft.FREE, graft.MODEL,
             graft.parent.MODEL, *token_paths, Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"))
    result = {"pins": {str(path): sha(path) for path in files}, "cases_sha256": sha(CASES),
              "cases": [r["id"] for r in frozen], "assertions": sum(len(row["tests"]) for row in frozen),
              "gpu": GPU, "shapes": [4, 1], "models": models, "cap": CAP, "stops": prior.freeze()["stops"],
              "parameters": runner.PARAMETERS, "canonical_variants_per_task": 4, "renamed_variants_per_task": 4,
              "scope": "A frozen inference-only panel for prompt invariance. Use eight wordings of each of two known "
                       "archive functions and rename the interface in half of each. All 16 prompts are new, while test "
                       "semantics are shared within each group. Do not treat them as 16 independent algorithms or use any "
                       "generated outcome in fitting. Score isolated assertions and actual native EOS in both layouts."}
    write_json(LOCK, result)
    return result


def summarize(settings):
    runner.summarize(settings, True)
    output = prior.pinned(RESULT)
    cases = prior.READ(CASES)
    results = {}
    all_runs = {}
    for role in ROLES:
        b1, b4 = (prior.READ(runner.raw_paths(role, shape)[0])["rows"] for shape in (1, 4))
        all_runs[role] = {"B1": b1, "B4": b4}
        counts = Counter(f"{case['family']}_{case['setting']}" for case, first, second in zip(cases, b1, b4, strict=True)
                         if first["strict"] and second["strict"])
        results[role] = {key: counts.get(key, 0) for key in ("slice_same_name", "slice_renamed", "inventory_same_name", "inventory_renamed")}
    output["strict_both_by_design"] = results
    output["identical_token_and_eos_between_models"] = {
        shape: sum(a["tokens"] == b["tokens"] and a["terminal"] == b["terminal"]
                   for a, b in zip(all_runs[ROLES[0]][shape], all_runs[ROLES[1]][shape], strict=True))
        for shape in ("B1", "B4")}
    write_json(RESULT, output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score", "compare"))
    settings = freeze()
    with patch.multiple(runner, REPORT=REPORT, WORK=WORK, LOCK=LOCK, CASES=CASES, JOINT=REPORT / "no_new_model.json",
                        COUNTS=RESULT, CONTROLS=ROLES, SIZE=SIZE, GPU=GPU, SEED=SEED):
        stage = cli.parse_args().stage
        if stage == "score":
            runner.score(settings, settings["models"])
        elif stage == "compare":
            summarize(settings)
        else:
            print(f"Frozen {SIZE} wordings of two verified archive functions", flush=True)


if __name__ == "__main__":
    main()
