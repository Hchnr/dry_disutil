"""Freeze a fresh compact-model arithmetic bank using the native B8 evaluator."""

import fcntl
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import eval_olmo31_arithmetic_joint_holdout as third
from scripts import eval_olmo31_arithmetic_transfer_holdout as second
from scripts import eval_olmo31_native_math_holdout as native
from scripts import olmo31_compact_arithmetic_holdout_cases as author
from scripts.ifeval_run import sha, verify, write_json

REPORT = native.REPORT.with_name("olmo31_compact_arithmetic_holdout")
WORK = native.WORK.with_name("olmo31_compact_arithmetic_holdout")
LOCK, ROWS = REPORT / "protocol.json", WORK / "cases.json"
PRIMARY = "role_readout_fit_compact"
PROGRAM = "program_body_compact"
PROGRAM_RECEIPT = second.REPORT / PROGRAM / "model.json"
PROGRAM_ARTIFACT_SHA256 = "f2c9327542def7c77714c46000d8344dc90136bfd471bb0f4c468aaed1564fee"
OLDER_LOCKS = (
    *third.OLDER_LOCKS,
    (third.LOCK, "c8806772daeec18f573b608e55de18296f8979fdccf6190c73388d339d6952b6"),
)
STRATA = {
    "structured_rules": ("conditional_accumulation", "sequential_index_operations", "local_pattern_count"),
    "ordinary_arithmetic": ("composite_measurements", "percentage_composition", "whole_set_combinatorics"),
}
NATIVE_COMPARE = native.compare


def fresh_tasks():
    first = native.author.fixtures()
    later = (*second.author.fixtures(), *third.author.fixtures())
    older = (*first, *later)
    old_ids = {row[1] for row in older}
    old_text = {
        second.normalize(q)
        for q in (
            *(row[2].removesuffix(" State the final answer as an integer.") for row in first),
            *(q for row in later for q in row[2:4]),
        )
    }
    old_families = {r[0] for r in older}
    tasks = author.fixtures()
    families = Counter(task[0] for task in tasks)
    expected = {family: 6 for stratum in STRATA.values() for family in stratum}
    ids = {task[1] for task in tasks}
    wording = {second.normalize(q) for task in tasks for q in task[2:4]}
    if families != expected or len(tasks) != len(ids) or len(wording) != 2 * len(tasks):
        raise ValueError("Expected 36 distinct tasks in six balanced families with 72 distinct wordings")
    if old_ids & ids or old_text & wording or old_families & families.keys():
        raise ValueError("An authored ID, normalized wording or family overlaps an earlier bank")
    return second.ordered_tasks(tasks), families


def fixed_lineup(parent):
    models, pins = third.fixed_lineup(parent)
    receipt = native.read(PROGRAM_RECEIPT)
    verify(OLDER_LOCKS[1][0], receipt["protocol_sha256"])
    index = Path(receipt["external_receipt"])
    verify(index, PROGRAM_ARTIFACT_SHA256)
    expected = native.read(index)["models"][PROGRAM]
    program = native.model_record(expected)
    if (
        receipt["external_sha256"] != PROGRAM_ARTIFACT_SHA256
        or receipt["external_key"] != PROGRAM
        or program != receipt["model"]
        or program["parameters"] != models[PRIMARY]["parameters"]
        or program["metadata"]["tokenizer.json"] != models[PRIMARY]["metadata"]["tokenizer.json"]
    ):
        raise ValueError("The prospective program checkpoint drifted from its frozen compact identity")
    return models | {PROGRAM: program}, pins | {
        str(PROGRAM_RECEIPT): sha(PROGRAM_RECEIPT),
        str(index): sha(index),
    }


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            p = native.read(LOCK)
            for path, digest in p["pins"].items():
                verify(path, digest)
            verify(ROWS, p["rows_sha256"])
            return p

        for path, digest in OLDER_LOCKS:
            verify(path, digest)
        parent = native.read(OLDER_LOCKS[0][0])
        tasks, families = fresh_tasks()
        models, checkpoints = fixed_lineup(parent)
        source = Path(models[PRIMARY]["path"]) / "tokenizer.json"
        verify(source, models[PRIMARY]["metadata"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(source))
        banks, seen = {}, set()
        for view, (group, template) in enumerate(zip(native.GROUPS, native.TEMPLATES, strict=True)):
            items = []
            for family, slug, first, alternate, answer in tasks:
                question = (first, alternate)[view]
                prompt = template.format(question=question)
                ids = tok.encode(prompt, add_special_tokens=False).ids
                if not ids or len(ids) > parent["shape"][group]["prompt_width"] or tuple(ids) in seen:
                    raise ValueError(f"Prompt tokens are outside the original fixed shape for {slug}")
                seen.add(tuple(ids))
                row = {
                    "id": slug,
                    "family": family,
                    "question": question,
                    "answer": str(answer),
                    "prompt": prompt,
                    "input_ids": ids,
                }
                for value in (answer - 1, answer, answer + 1):
                    score = native.native.official.judge(group, row, f"Answer: {value}")
                    if score["correct"] != (value == answer):
                        raise ValueError(
                            f"Native exact-answer grader disagrees with an integer witness: {slug}"
                        )
                items.append(row)
            banks[group] = items

        inherited = ("batch", "stops", "shape", "groups", "draws", "noninferiority_lower_pp")
        files = (
            Path(__file__),
            Path(author.__file__),
            Path(native.__file__),
            Path(second.__file__),
            Path(third.__file__),
            Path(second.author.__file__),
            Path(third.author.__file__),
            *(path for path, _ in OLDER_LOCKS),
        )
        pins = parent["pins"] | {str(path): sha(path) for path in files} | checkpoints
        native.PRIVATE_WRITE(ROWS, banks)
        proof = {key: parent[key] for key in inherited} | {
            "pins": pins,
            "rows_sha256": sha(ROWS),
            "models": models,
            "primary_reference": PRIMARY,
            "prospective_fixed_arm": PROGRAM,
            "seed": 670173,
            "families": dict(families),
            "strata": {
                name: {"families": list(kinds), "n_tasks": sum(families[k] for k in kinds)}
                for name, kinds in STRATA.items()
            },
            "scope": "Prospective arithmetic holdout fixed before any evaluation. The two natural "
            "wordings of each of 36 underlying problems yield the same exact integer. "
            "Half are structured conditional, ordered, or local calculations and half "
            "are ordinary measurement, percentage, or counting computations. The strict "
            "metric is exact marked integer plus natural EOS on the unchanged physical B8 "
            "pipeline. The primary comparison fixes the original 0.466% two-row compact "
            "reference; the existing program-body compact arm shares that parameter "
            "budget. Bootstrap paired task IDs jointly across both wordings, using a "
            "95% lower endpoint of at least -5 percentage points for noninferiority. "
            "Additional physical models may be registered before any examination of "
            "this panel's outcomes. Keep task content, labels, and generation evidence "
            "out of fitting, model selection, and model-development communications.",
        }
        write_json(LOCK, proof)
        return proof


def compare(plan, roles):
    with patch.object(native, "BASE", plan["primary_reference"]):
        NATIVE_COMPARE(plan, roles)


if __name__ == "__main__":
    with patch.multiple(
        native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS, freeze=freeze, compare=compare
    ):
        native.main()
