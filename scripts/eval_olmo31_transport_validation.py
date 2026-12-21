"""Prospective safe held-out functions scored by the unchanged native B8 contract."""

import argparse
import fcntl
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import eval_olmo31_independent_compact_code as previous
from scripts import olmo31_completion_phase_cases as completion
from scripts import olmo31_paired_body_blind_cases as paired
from scripts import olmo31_transport_validation_cases as author
from scripts.ifeval_run import sha, verify, write_json

REPORT = previous.REPORT.with_name("olmo31_transport_validation")
WORK = previous.WORK.with_name("olmo31_transport_validation")
LOCK, ROWS = REPORT / "protocol.json", WORK / "cases.json"
BASE, SMALL, DENSE = previous.ROLES
GROUPS = previous.GROUPS
ANCHOR = "c928e6f937ee3902e99125978f0459d6a1f7542805aaa51bd7db05dc56f87e44"
READ, SAVE = previous.READ, previous.SAVE
math = previous.math_held
native = previous.native


def verified(case):
    if len(case.examples) != 6 or len({repr(args) for args, _ in case.examples}) != 6:
        raise ValueError(f"Six distinct authored cases are required for {case.name}")
    if len({repr(want) for _, want in case.examples}) < 2:
        raise ValueError(f"A constant result can pass the authored examples for {case.name}")
    row = {
        "id": f"transport-validation/{case.family}/{case.name}",
        "family": case.family,
        "entry": case.name,
        "task": "humaneval",
        "question": case.stub,
        "tests": case.tests,
    }
    text = previous.FENCE + "python\n" + case.reference + previous.FENCE
    if not previous.fmt.matching_format("fenced", text) or check(case.reference, case.tests) != "pass":
        raise ValueError(f"Isolated reference failed for {case.name}")
    if check(case.stub + "    return None\n", case.tests) == "pass":
        raise ValueError(f"An intentionally wrong constant reference passed for {case.name}")
    if not native.official.judge("code_closed", row, text)["correct"]:
        raise ValueError(f"Native complete-function checker rejected {case.name}")
    return row


def exclusions(suite):
    old_compact = previous.author.fixtures()
    old = (*previous.previous.fixtures(), *completion.fixtures(), *paired.fixtures())
    registered = READ(previous.ROWS)
    diff = {
        "prior_compact_functions": len(old_compact),
        "prior_static_phase_blind_functions": len(old),
        **previous.dedupe(suite),
    }
    normalize = native.official.stable_text
    names = {q.name for q in old_compact} | {q[1] for q in old}
    descriptions = {normalize(q.description) for q in old_compact} | {normalize(q[3]) for q in old}
    if any(q.name in names or normalize(q.description) in descriptions for q in suite):
        raise ValueError("An authored operation collides with a previous function identity or description")
    return diff, {tuple(q["input_ids"]) for group in registered.values() for q in group}


def encode(tok, rows, shape, old_tokens):
    note = READ(previous.clause.LOCK)
    prefix = (note["original_sentence"], note["neutral_sentence"])
    same_suffix = "\nGive the finished definition as a single Markdown code block with language python."
    boundary = " \n\n"
    prepared = {}
    for group, sentence in zip(GROUPS, prefix, strict=True):
        encoded = []
        for row in rows:
            stem = sentence + "\n\n" + row["question"] + same_suffix
            before = tok.encode(stem, add_special_tokens=False).ids
            prompt = stem + boundary
            ids = tok.encode(prompt, add_special_tokens=False).ids
            if ids[: len(before)] != before or tok.decode(ids[len(before) :]) != boundary:
                raise ValueError("The known answer-boundary token suffix changed")
            if not 0 < len(ids) <= shape["prompt_width"] or tuple(ids) in old_tokens:
                raise ValueError("A prompt is too long, or overlaps another registered token stream")
            old_tokens.add(tuple(ids))
            encoded.append(row | {"prompt": prompt, "input_ids": ids})
        prepared[group] = encoded
    prefix_width = note["prefix_tokens"]
    for a, b in zip(*prepared.values(), strict=True):
        if a["input_ids"][prefix_width:] != b["input_ids"][prefix_width:] or a["id"] != b["id"]:
            raise ValueError("The two wordings should differ only in the fixed leading prose")
    return prepared


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            p = READ(LOCK)
            for file, digest in p["pins"].items():
                verify(file, digest)
            verify(ROWS, p["rows_sha256"])
            return p
        verify(previous.LOCK, ANCHOR)
        parent = READ(previous.LOCK)
        verify(previous.ROWS, parent["rows_sha256"])
        suite = author.fixtures()
        families = Counter(q.family for q in suite)
        if len(suite) != 24 or len(families) != 6 or set(families.values()) != {4}:
            raise ValueError("Expected six balanced families of four original pure functions")
        dedupe, old_tokens = exclusions(suite)
        safe = native.official.linear.controls.panel.probe.safety.outside_scope
        if any(safe(q.stub) for q in suite):
            raise ValueError("A specification is outside the pure offline function scope")
        with ThreadPoolExecutor(8) as workers:
            rows = list(workers.map(verified, suite))
        models = parent["models"]
        source = Path(models[BASE]["path"]) / "tokenizer.json"
        verify(source, models[BASE]["metadata"]["tokenizer.json"])
        tokenizer = Tokenizer.from_file(str(source))
        inputs = encode(tokenizer, rows, parent["shape"]["code_closed"], old_tokens)
        files = (
            Path(__file__),
            Path(author.__file__),
            Path(previous.__file__),
            Path(previous.author.__file__),
            Path(completion.__file__),
            Path(paired.__file__),
            previous.LOCK,
            previous.ROWS,
            previous.clause.LOCK,
        )
        pins = parent["pins"] | {str(f): sha(f) for f in files}
        SAVE(ROWS, inputs)
        p = {k: parent[k] for k in ("batch", "stops", "shape", "groups", "draws")} | {
            "pins": pins,
            "rows_sha256": sha(ROWS),
            "models": models,
            "n_tasks": len(rows),
            "seed": 343117,
            "families": dict(families),
            "examples": sum(len(q.examples) for q in suite),
            "dedupe": dedupe,
            "first_arm": SMALL,
            "scope": "Source-blind holdout for capability transfer, assessment only. The 24 original "
            "offline functions and hidden assertions were independently written, with the fixed "
            "prefix contrast, identical suffix and source specification within each function. "
            "Use native BF16 greedy B8, natural EOS, isolated deterministic assertions and "
            "the full-output single Python fence requirement. Bootstrap unique task IDs jointly "
            "across both wordings. No outcome, generation, prompt or test from this panel may "
            "inform fitting, transfer choices or the decision to register a checkpoint.",
        }
        write_json(LOCK, p)
        return p


def registered(plan, role):
    if not math.ROLE_NAME.fullmatch(role):
        raise ValueError("Invalid model role")
    with patch.multiple(math, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
        return math.model_for(plan, role)[0]


def run(plan, role, group, gpu):
    model = registered(plan, role)
    config = READ(Path(model["path"]) / "config.json")
    compact = any(
        k in config for k in ("compact_query", "compact_key", "compact_value", "intermediate_sizes")
    )
    fixed = plan | {"models": plan["models"] | {role: model}}
    lease_path = native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        lease_path.open("a") as lease,
        patch.multiple(
            previous,
            REPORT=REPORT,
            WORK=WORK,
            LOCK=LOCK,
            ROWS=ROWS,
            GROUPS=(group,),
            ROLES=(BASE, role if compact else None, DENSE),
        ),
    ):
        fcntl.flock(lease, fcntl.LOCK_EX)
        previous.run(fixed, role, gpu)


def compare(plan, roles):
    registry = READ(ROWS)
    ids = [q["id"] for q in registry[GROUPS[0]]]
    if len(ids) != 24 or any([q["id"] for q in registry[g]] != ids for g in GROUPS):
        raise ValueError("The two wordings are no longer paired over 24 tasks")
    if len(set(roles)) != len(roles):
        raise ValueError("Comparison roles must be distinct")
    fixed = plan | {"models": {role: registered(plan, role) for role in roles}}
    book, pins = {}, {}
    with patch.multiple(previous, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
        for role in roles:
            book[role] = {}
            for group in GROUPS:
                scores = {}
                for start in range(0, len(ids), plan["batch"]):
                    subset = ids[start : start + plan["batch"]]
                    scores.update(
                        (q["id"], q) for q in previous.read_packet(fixed, role, group, start, subset)
                    )
                    path, _ = previous.packet(role, group, start)
                    pins[str(path)] = sha(path)
                book[role][group] = scores
    outcomes = {
        r: np.array([[a[g][key]["joint"] for key in ids] for g in GROUPS], dtype=int) for r, a in book.items()
    }
    counts = {}
    for role, groups in book.items():
        counts[role] = {
            "strict": int(outcomes[role].sum()),
            "both": int(outcomes[role].all(axis=0).sum()),
            "by_wording": {
                g: {
                    "joint": sum(q["joint"] for q in rows.values()),
                    "execution": sum(q["correct"] for q in rows.values()),
                    "eos": sum(q["finish"] == "eos" for q in rows.values()),
                    "format": sum(q["single_python_block"] for q in rows.values()),
                }
                for g, rows in groups.items()
            },
        }
    idx = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    pairs = {}
    for left in roles:
        for right in (BASE, SMALL):
            if left == right or right not in outcomes or (left == BASE and right == SMALL):
                continue
            diffs = outcomes[left] - outcomes[right]
            point = 100 * diffs.mean(axis=0)
            pairs[f"{left}_vs_{right}"] = {
                "delta_pp": float(point.mean()),
                "ci95_pp": np.quantile(point[idx].mean(axis=1), [0.025, 0.975]).tolist(),
                "gains": int((diffs > 0).sum()),
                "losses": int((diffs < 0).sum()),
            }
    report = {
        "protocol_sha256": sha(LOCK),
        "n_tasks": len(ids),
        "counts": counts,
        "pairs": pairs,
        "packets": pins,
    }
    write_json(REPORT / f"comparison_{'_'.join(roles)}.json", report)
    print(json.dumps({"counts": counts, "pairs": pairs}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    score = sub.add_parser("run")
    score.add_argument("role")
    score.add_argument("group", choices=GROUPS)
    score.add_argument("--gpu", type=int, required=True)
    report = sub.add_parser("compare")
    report.add_argument("roles", nargs="+")
    add = sub.add_parser("register")
    add.add_argument("role")
    add.add_argument("receipt")
    add.add_argument("sha256")
    add.add_argument("key")
    add.add_argument("--parameters", type=int)
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), plan["n_tasks"], plan["examples"], plan["shape"], flush=True)
    elif args.stage == "run":
        run(plan, args.role, args.group, args.gpu)
    elif args.stage == "compare":
        compare(plan, args.roles)
    else:
        with patch.multiple(math, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
            math.register(plan, args.role, args.receipt, args.sha256, args.key, args.parameters)


if __name__ == "__main__":
    main()
