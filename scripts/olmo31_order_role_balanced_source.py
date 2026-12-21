"""Freeze answer-order roles with identical word multisets in each contrast."""

import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from drydistill import generation
from scripts import olmo31_order_role_contrast_cases as old
from scripts.ifeval_run import sha, write_json

study = old.study
REPORT = old.REPORT / "balanced_contrast"
WORK = old.WORK / "balanced_contrast"
LOCK = REPORT / "source_protocol.json"
MODES = ("index", "scan")


def swapped(template, words):
    return tuple(template.format(a=a, b=b) for a, b in (words, words[::-1]))


WORDS = (
    swapped("For the deliverable, take {a} instead of {b}.", ("increasing index order", "selection order")),
    swapped("Keep {a} for the answer. The answer must ignore {b}.", ("input position order", "visit order")),
    swapped("Of {a} and {b}, the response follows the former and excludes the latter.",
            ("ascending offset order", "priority traversal order")),
    swapped("Use {a} order for the final sequence; {b} order is merely a distractor.",
            ("original index", "candidate encounter")),
    swapped("The governing order is {a}; the alternative {b} does not govern the returned values.",
            ("smallest offset first", "first examined first")),
    ("For accepted visits [7, 1, 4], use result [1, 4, 7] and reject result [7, 1, 4].",
     "For accepted visits [7, 1, 4], use result [7, 1, 4] and reject result [1, 4, 7]."),
)


def lexical_multiset(words):
    return Counter(re.findall(r"[A-Za-z0-9]+", words.casefold()))


def build(references, tokenizers):
    lookup = {(q["family"], q["mode"]): q for q in references if q["style"] == 0}
    cases = []
    for family_pos, (name, ranking, predicate) in enumerate(old.SOURCE):
        start = f"def {name}(rows, cut):\n"
        instructions = (f"rows is a list of integer pairs. Use index i with a zero origin. Inspect indices in stable "
                        f"increasing key order using {ranking}. Keep the index exactly when {predicate}.")
        order = f"sorted(range(len(rows)), key=lambda i: {ranking})"
        for style, pair in enumerate(WORDS):
            if lexical_multiset(pair[0]) != lexical_multiset(pair[1]):
                raise ValueError(f"The wording pair {style} changes its word multiset")
            name_out = ("accepted", "found", "answers")[(family_pos + 2 * style) % 3]
            loop = (family_pos + style) % 2 == 0
            body = (f"    {name_out} = []\n    for i in {order}:\n        if {predicate}:\n"
                    f"            {name_out}.append(i)\n    return" if loop else
                    f"    {name_out} = [i for i in {order} if {predicate}]\n    return")
            alternatives = (f" sorted({name_out})\n", f" {name_out}\n")
            for expected, (mode, spec) in enumerate(zip(MODES, pair, strict=True)):
                desc = f"{instructions} {spec}" if family_pos % 2 else f"{spec} {instructions}"
                free = f'{start}    """{desc}"""\n'
                question = free + body
                ids = old.native_ids(tokenizers, question)
                longer = [old.native_ids(tokenizers, question + action) for action in alternatives]
                if any(choice[:len(ids)] != ids for choice in longer):
                    raise ValueError(f"Return prefix did not isolate the action in {name}")
                choices = [choice[len(ids)] for choice in longer]
                case = lookup[name, mode] | {
                    "id": f"balanced-{name}-{style}-{mode}", "style": style, "question": question, "input_ids": ids,
                    "choice_ids": choices, "free_prompt": free, "free_ids": old.native_ids(tokenizers, free),
                    "prefix_syntax": "loop" if loop else "comprehension",
                }
                if choices[0] == choices[1] or not generation.score(case, alternatives[expected])["correct"] or (
                    generation.score(case, alternatives[1 - expected])["correct"]
                ):
                    raise ValueError(f"The source pair has indistinct executed actions in {case['id']}")
                cases.append(case)
    return cases


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    existing, plan = old.freeze(), study.freeze()
    paths = [Path(plan["models"][role]["path"]) / "tokenizer.json" for role in old.MODELS]
    tok = [Tokenizer.from_file(str(p)) for p in paths]
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    source = Path(existing["source"])
    data = REPORT / "source_cases.json"
    write_json(data, build(study.READ(source), tok))
    refs = (Path(__file__), old.LOCK, source, study.LOCK, *paths, data)
    spec = {"pins": {str(p): sha(p) for p in refs}, "source": str(data), "models": old.MODELS,
            "probe_batch": 4, "style_count": len(WORDS), "anchor_cap": 80,
            "scope": "The two answer roles have identical lexical multisets, filtering code, and return location. "
                     "Role literals, applying the former, and internal examples are varied across styles. "
                     "Each source family contains both loop and comprehension forms."}
    write_json(LOCK, spec)
    return spec


if __name__ == "__main__":
    print(freeze()["source"], flush=True)
