"""Freeze the arithmetic half of the prospective joint compact evaluation."""

import fcntl
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import eval_olmo31_arithmetic_transfer_holdout as second
from scripts import eval_olmo31_native_math_holdout as native
from scripts import olmo31_arithmetic_joint_holdout_cases as author
from scripts.ifeval_run import sha, verify, write_json

REPORT = native.REPORT.with_name("olmo31_arithmetic_joint_holdout")
WORK = native.WORK.with_name("olmo31_arithmetic_joint_holdout")
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
OLDER_LOCKS = (
    (native.LOCK, "e515d96f39291cf5bf99c1c5d5af2148051e354a6420e716601bd27b20a8df58"),
    (second.LOCK, "c8c17056b314e1ecdd999ce67fb6d839c4cbea60089149dd75d9c504cadae913"),
)
FIXED_ROLES = {
    "role_readout_fit": (
        native.REPORT / "role_readout_fit" / "model.json",
        "4be1a2549dc956bd945ce29dd4af29724c323b8d3de5122968b74daf1c3f08fc",
    ),
    "role_readout_fit_compact": (
        native.REPORT / "role_readout_fit_compact" / "model.json",
        "1ec747c307ca057f31b66a75363155c262171aa36e6c38ff7e2e2f71f0e43060",
    ),
}
PENDING_ROLE = "larger_compact"
REGISTER = native.register


def fixed_lineup(parent):
    models = {native.BASE: parent["models"][native.BASE]}
    pins = {}
    for role, (path, digest) in FIXED_ROLES.items():
        registration = native.read(path)
        verify(OLDER_LOCKS[0][0], registration["protocol_sha256"])
        index = Path(registration["external_receipt"])
        verify(index, digest)
        expected = native.read(index)["models"][registration["external_key"]]
        if (
            registration["external_sha256"] != digest
            or native.model_record(expected) != registration["model"]
        ):
            raise ValueError(f"Frozen physical checkpoint changed: {role}")
        models[role] = registration["model"]
        pins[str(path)] = sha(path)
        pins[str(index)] = digest
    return models, pins


def new_tasks():
    first_rows = native.author.fixtures()
    second_rows = second.author.fixtures()
    earlier = (*first_rows, *second_rows)
    old_ids = {row[1] for row in earlier}
    first_text = [row[2].removesuffix(" State the final answer as an integer.") for row in first_rows]
    second_text = [text for row in second_rows for text in row[2:4]]
    old_wording = {second.normalize(text) for text in first_text + second_text}
    old_families = {row[0] for row in earlier}
    tasks = author.fixtures()
    family_counts = Counter(row[0] for row in tasks)
    new_ids = {row[1] for row in tasks}
    wording = {second.normalize(text) for row in tasks for text in row[2:4]}
    if (
        len(tasks) != 36
        or len(new_ids) != 36
        or len(wording) != 72
        or dict(Counter(family_counts.values())) != {6: 6}
    ):
        raise ValueError("Expected six distinct six-task families and 72 distinct wordings")
    if old_ids & new_ids or old_wording & wording or old_families & family_counts.keys():
        raise ValueError("The third bank overlaps an earlier ID, wording or question family")
    if any(type(answer) is not int for *_, answer in tasks):
        raise ValueError("A task did not have an exact integer reference")
    return second.ordered_tasks(tasks), dict(family_counts)


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            proof = native.read(LOCK)
            for path, digest in proof["pins"].items():
                verify(path, digest)
            verify(ROWS, proof["rows_sha256"])
            return proof

        for path, digest in OLDER_LOCKS:
            verify(path, digest)
        parent = native.read(OLDER_LOCKS[0][0])
        tasks, families = new_tasks()
        models, model_pins = fixed_lineup(parent)
        original = models[native.BASE]
        vocab = Path(original["path"]) / "tokenizer.json"
        verify(vocab, original["metadata"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(vocab))
        banks = {}
        seen = set()
        for view, (group, template) in enumerate(zip(native.GROUPS, native.TEMPLATES, strict=True)):
            items = []
            for family, key, first, alternate, answer in tasks:
                question = (first, alternate)[view]
                prompt = template.format(question=question)
                ids = tok.encode(prompt, add_special_tokens=False).ids
                if not ids or len(ids) > parent["shape"][group]["prompt_width"] or tuple(ids) in seen:
                    raise ValueError(f"Invalid frozen tokenizer input for {key}/{group}")
                seen.add(tuple(ids))
                item = {
                    "id": key,
                    "family": family,
                    "question": question,
                    "answer": str(answer),
                    "prompt": prompt,
                    "input_ids": ids,
                }
                for val in (answer - 1, answer, answer + 1):
                    judged = native.native.official.judge(group, item, f"Answer: {val}")
                    if judged["correct"] != (val == answer):
                        raise ValueError(f"The native grader disagreed with an integer witness: {key}")
                items.append(item)
            banks[group] = items

        inherited = ("batch", "stops", "shape", "groups", "draws", "noninferiority_lower_pp")
        files = (
            Path(__file__),
            Path(author.__file__),
            Path(native.__file__),
            Path(second.__file__),
            Path(second.author.__file__),
            *(f for f, _ in OLDER_LOCKS),
        )
        pins = parent["pins"] | {str(path): sha(path) for path in files} | model_pins
        native.PRIVATE_WRITE(ROWS, banks)
        proof = {key: parent[key] for key in inherited} | {
            "pins": pins,
            "rows_sha256": sha(ROWS),
            "models": models,
            "pending_role": PENDING_ROLE,
            "seed": 251379,
            "families": families,
            "scope": "Arithmetic half of the third fresh joint evaluation. The 36 underlying tasks "
            "represent six new mechanisms and have two independently worded views each. "
            "Keep the original native BF16 B8 generation, exact marked integer answer and natural EOS. "
            "The primary reference is the original dense Math-forward model. Draw 30,000 paired "
            "resamples over underlying tasks and require a 95% lower bound of at least -5 pp. "
            "Dense and 0.466% two-row checkpoints are fixed by prior physical receipts. The larger "
            "compact checkpoint is the sole pending role and must be selected independently of all "
            "results on this bank. Older panels are consulted only for question deduplication and "
            "reuse of the scorer and model identities. No question, model output or score from "
            "this panel may enter construction or candidate selection.",
        }
        write_json(LOCK, proof)
        return proof


def register(plan, role, receipt_path, receipt_sha, key, parameters=None):
    if role != plan["pending_role"]:
        raise ValueError("The only prospective external model slot is larger_compact")
    REGISTER(plan, role, receipt_path, receipt_sha, key, parameters)


if __name__ == "__main__":
    with patch.multiple(
        native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS, freeze=freeze, register=register
    ):
        native.main()
