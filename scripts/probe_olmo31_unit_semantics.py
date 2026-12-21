"""Collect native source-only traces for repeated unit and proportion decisions."""

import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_fixed_fusion_train_math as original
from scripts.ifeval_run import sha, verify, write_json

REPORT = original.REPORT / "unit_semantic_transport"
WORK = original.WORK / "unit_semantic_transport"
LOCK = REPORT / "source_protocol.json"
ROLES = ("fixed_masked", "math31", "code31")
FAMILIES = {
    "recurring_period": r"\b(?:per|each|every|a)\s+(?:day|week|hour|month|minute|year)s?\b",
    "relative_percent": r"%|\bpercent(?:age)?\b",
    "multiple_binding": r"\b(?:twice|half|double|triples?|times|third|quarter)\b",
}
ATOM = re.compile(r"^(-?\d+(?:\.\d+)?)([+*/-])(-?\d+(?:\.\d+)?)$")
QUOTA, CAP = 14, 1024


def read(path):
    return json.loads(path.read_text())


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    parent = original.freeze()
    prior = read(original.OLDER)
    occupied, shapes, history = original.old_inventory(prior)
    inventory = [original.LOCK]
    # Earlier source-only unit-like comparisons may count as known. Record at input granularity.
    for path in sorted(original.FORMAL.rglob("protocol.json")):
        if path != LOCK:
            data = read(path)
            used = [row for row in data.get("cases", ())
                    if isinstance(row, dict) and isinstance(row.get("author_row_index"), int)]
            if used:
                inventory.append(path)
                occupied.update(row["author_row_index"] for row in used)
                shapes.update(original.template(row["question"]) for row in used if isinstance(row.get("question"), str))
    tokenizers = {name: Tokenizer.from_file(str(Path(item["path"]) / "tokenizer.json"))
                  for name, item in parent["models"].items() if name in ROLES}
    found = {x: [] for x in FAMILIES}
    rejected = Counter()
    universe = read_author()
    for i, row in enumerate(universe):
        q = row["question"]
        shape = original.template(q)
        if i in occupied or shape in shapes:
            continue
        family = next((f for f, pattern in FAMILIES.items() if re.search(pattern, q, re.IGNORECASE)), None)
        if family is None:
            continue
        solution, mark, answer = row["answer"].rpartition("####")
        verified = original.author.verified_steps(solution)
        try:
            gold = str(Fraction(answer.strip().replace(",", ""))) if mark else None
        except ValueError:
            continue
        steps = []
        for expr, result in verified.items():
            match = ATOM.fullmatch(expr)
            if match:
                a, op, b = match.groups()
                steps.append((str(Fraction(a)), op, str(Fraction(b)), result))
        if gold is None or len(steps) < 3 or not any(arc[1] in ("*", "/") for arc in steps):
            rejected["reference_unaligned"] += 1
            continue
        prompt = original.PREFIX + q.strip() + "\n\nSolution:\n"
        ids = tokenizers[ROLES[0]].encode(prompt, add_special_tokens=False).ids
        if len(ids) > 220 or any(t.encode(prompt, add_special_tokens=False).ids != ids for t in tokenizers.values()):
            rejected["prompt_or_tokenizer"] += 1
            continue
        found[family].append({"id": f"gsm8k-author-train-{i}", "author_row_index": i, "question": q,
                              "gold": gold, "family": family, "verified_author_steps": steps,
                              "input_ids": ids})
    cases, unique = [], set()
    for family, rows in found.items():
        rank = lambda q: sha256(f"unit-binding-v1/{q['id']}".encode()).digest()
        chosen = []
        for q in sorted(rows, key=rank):
            shape = original.template(q["question"])
            if shape not in unique:
                unique.add(shape)
                chosen.append(q)
            if len(chosen) == QUOTA:
                break
        if len(chosen) != QUOTA:
            raise ValueError(f"Too few disjoint {family} author training prompts")
        cases += chosen
    # Interleave families, retaining a fixed protocol batch shape for every role.
    cases = sorted(cases, key=lambda q: sha256(f"unit-binding-batching-v1/{q['id']}".encode()).digest())
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    paths = [Path(__file__), original.SOURCE, original.LOCK, original.PARENT, original.TEACHERS, *inventory, *history]
    plan = {"pins": {str(p): sha(p) for p in set(paths)}, "cases": cases,
            "models": {r: parent["models"][r] for r in ROLES}, "cap": CAP,
            "batch": original.BATCH, "stops": parent["stops"],
            "scope": "Disjoint official GSM8K author train only, fixed hash and three unit/proportion families. "
                     "Native same prompt for teacher and frozen fusion, no candidate or held scores.",
            "eligible": {k: len(v) for k, v in found.items()}, "rejected": rejected}
    write_json(LOCK, plan)
    print(len(cases), plan["eligible"], sha(LOCK), flush=True)
    return plan


def read_author():
    with original.SOURCE.open() as f:
        return [json.loads(line) for line in f]


@torch.inference_mode()
def generate(plan, role, gpu):
    output = REPORT / f"source_{role}.json"
    if output.exists():
        record = read(output)
        verify(LOCK, record["protocol_sha256"])
        return record
    rows = []
    with original.models.leases.gpu_lease(gpu) as device:
        network, tokenizer = original.models.open_role(plan, role, device)
        with olmo_layer_rope(network):
            for start in range(0, len(plan["cases"]), plan["batch"]):
                block = plan["cases"][start:start + plan["batch"]]
                rows.extend(original.prior.TRIAL.run_batch(network, tokenizer, block, plan))
                print(role, len(rows), flush=True)
    report = {"protocol_sha256": sha(LOCK), "role": role, "rows": rows}
    write_json(output, report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    plan = freeze()
    if args.role:
        generate(plan, args.role, args.gpu)
