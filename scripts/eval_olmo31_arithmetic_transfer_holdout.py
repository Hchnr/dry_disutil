"""Freeze a disjoint second arithmetic bank for the existing native B8 evaluator."""

import fcntl
import hashlib
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import eval_olmo31_native_math_holdout as original
from scripts import olmo31_arithmetic_transfer_holdout_cases as author
from scripts.ifeval_run import sha, verify, write_json

REPORT = original.REPORT.with_name("olmo31_arithmetic_transfer_holdout")
WORK = original.WORK.with_name("olmo31_arithmetic_transfer_holdout")
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
ORIGINAL_LOCK = original.LOCK
ORIGINAL_SHA256 = "e515d96f39291cf5bf99c1c5d5af2148051e354a6420e716601bd27b20a8df58"


def normalize(text):
    """Compare wording irrespective of whitespace, punctuation and case."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def ordered_tasks(tasks):
    def key(row):
        return hashlib.sha256(f"arithmetic-transfer-v1/{row[1]}".encode()).digest()

    families = {}
    for row in tasks:
        families.setdefault(row[0], []).append(row)
    strata = [sorted(families[label], key=key) for label in sorted(families)]
    return [row for block in zip(*strata, strict=True) for row in block]


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            proof = original.read(LOCK)
            for path, digest in proof["pins"].items():
                verify(path, digest)
            verify(ROWS, proof["rows_sha256"])
            return proof

        verify(ORIGINAL_LOCK, ORIGINAL_SHA256)
        parent = original.read(ORIGINAL_LOCK)
        dense = parent["models"][original.BASE]
        vocab = Path(dense["path"]) / "tokenizer.json"
        verify(vocab, dense["metadata"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(vocab))
        old = original.author.fixtures()
        old_ids = {row[1] for row in old}
        old_wordings = {
            normalize(row[2].removesuffix(" State the final answer as an integer.")) for row in old
        }
        tasks = author.fixtures()
        families = Counter(family for family, *_ in tasks)
        ids = {row[1] for row in tasks}
        wording = {normalize(q) for _, _, a, b, _ in tasks for q in (a, b)}
        if (
            len(families) != 6
            or set(families.values()) != {6}
            or len(tasks) != len(ids)
            or len(wording) != 72
        ):
            raise ValueError("Expected 36 unique tasks in six balanced families with distinct wordings")
        if ids & old_ids or wording & old_wordings or set(families) & {row[0] for row in old}:
            raise ValueError("An independently authored task overlaps the first bank")
        if any(type(answer) is not int for *_, answer in tasks):
            raise ValueError("Every answer must be an exact integer")
        tasks = ordered_tasks(tasks)

        token_sequences = set()
        banks = {}
        for view, (group, template) in enumerate(zip(original.GROUPS, original.TEMPLATES, strict=True)):
            banks[group] = []
            for family, slug, wording_a, wording_b, answer in tasks:
                question = (wording_a, wording_b)[view]
                prompt = template.format(question=question)
                ids = tok.encode(prompt, add_special_tokens=False).ids
                if (
                    not ids
                    or len(ids) > parent["shape"][group]["prompt_width"]
                    or tuple(ids) in token_sequences
                ):
                    raise ValueError(
                        f"A prompt violates the native fixed shape or duplicates another: {slug}"
                    )
                token_sequences.add(tuple(ids))
                item = {
                    "id": slug,
                    "family": family,
                    "question": question,
                    "answer": str(answer),
                    "prompt": prompt,
                    "input_ids": ids,
                }
                for value, expected in ((answer, True), (answer + 1, False), (answer - 1, False)):
                    scored = original.native.official.judge(group, item, f"Answer: {value}")
                    if scored["correct"] != expected:
                        raise ValueError(f"Native numeric judge disagrees with the integer oracle: {slug}")
                banks[group].append(item)

        inherited = ("batch", "stops", "shape", "groups", "draws", "noninferiority_lower_pp")
        source_paths = (Path(__file__), Path(author.__file__), Path(original.__file__), ORIGINAL_LOCK)
        pins = parent["pins"] | {str(path): sha(path) for path in source_paths}
        original.PRIVATE_WRITE(ROWS, banks)
        proof = {key: parent[key] for key in inherited} | {
            "pins": pins,
            "rows_sha256": sha(ROWS),
            "models": {original.BASE: dense},
            "families": dict(families),
            "seed": 942863,
            "scope": "Second independent arithmetic bank with 36 new task IDs in six new families. "
            "Two individually authored phrasings per task carry the same facts and exact answer. "
            "Use the first bank's physical B8, untouched Math-forward reference, marked exact numeric "
            "scorer, natural EOS, and decode budget. Resample unique task IDs jointly across both phrasings "
            "and require the paired 95% lower endpoint to reach -5 percentage points. "
            "Only prior authored IDs and questions are checked for overlap. Model outputs, scoring "
            "feedback and these new inputs remain outside any candidate construction or selection.",
        }
        write_json(LOCK, proof)
        return proof


if __name__ == "__main__":
    with patch.multiple(original, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS, freeze=freeze):
        original.main()
