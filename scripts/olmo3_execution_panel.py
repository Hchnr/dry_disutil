"""Freeze a new closed-program panel and discover causally writable execution forks."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_action_exchange_code_confirmation as canonical
from scripts import olmo3_compose_execution_suffix as previous
from scripts import olmo3_execution_prefix_oracle as oracle
from scripts.ifeval_run import sha, verify, write_json


REPORT = previous.REPORT.with_name("physical_compression_execution_panel")
WORK = previous.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
CORE, READ = previous.core, previous.core.panel.read
BASE = previous.ROLE
RELEASE = "released_readout"
READOUT = "lm_head.weight"
BATCH, CAP = 4, 768
SAMPLES, SAMPLE_CAP = 8, 320
TEMPS, DOSES = (0.35, 0.65), (1, 4, 12, 24, 48)
DONOR_LIMIT = 3
SEED = 719309


def code_prompt(item):
    return ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
            "the complete function and no discussion.\n\n" + item["question"] +
            "\n\nRequired function signature: `" + item["heading"] + "`\n\nWrite the complete implementation now.\n")


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    from scripts import olmo3_execution_panel_programs as fixture

    old = previous.freeze()
    base_path = previous.REPORT / f"{BASE}.json"
    base = READ(base_path)
    verify(previous.LOCK, base["protocol_sha256"])
    tok = Tokenizer.from_file(str(Path(base["path"]) / "tokenizer.json"))
    scopes = {}
    keys = set()
    for split, records in (("adapt", fixture.ADAPT), ("check", fixture.CHECK)):
        if len(records) != 12:
            raise ValueError("Expected 12 predeclared problems in each split")
        scopes[split] = []
        for q in records:
            if q["id"] in keys or len(q["tests"]) < 6:
                raise ValueError("Duplicate fixture ID or incomplete executable tests")
            expected = "The closed fixture reference did not pass the actual scorer"
            text = "```python\n" + q["reference"] + "\n```"
            if not CORE.panel.program_score(q, text)[0]:
                raise ValueError(f"{expected}: {q['id']}")
            prompt = code_prompt(q)
            case = {k: q[k] for k in ("id", "question", "function", "tests")}
            case |= {"prompt": prompt, "input_ids": tok.encode(prompt, add_special_tokens=False).ids}
            if split == "adapt":
                case["reference"] = text
            keys.add(q["id"])
            scopes[split].append(case)
    if keys.intersection(r["id"] for r in old["cases"]):
        raise ValueError("The new fixture repeated an old identifier")
    guard_receipt_path = previous.REPORT / "paired_old16.json"
    guard_receipt = READ(guard_receipt_path)
    verify(previous.LOCK, guard_receipt["protocol_sha256"])
    guard_raw = previous.WORK / f"{BASE}.json"
    verify(guard_raw, guard_receipt["source_raw"][BASE])
    guard_archive = READ(guard_raw)
    verify(previous.LOCK, guard_archive["protocol_sha256"])
    guards = []
    by_id = {r["id"]: r for r in guard_archive["rows"]}
    for q in old["cases"]:
        if q["id"] in (previous.FIRST, previous.SECOND):
            r = by_id[q["id"]]
            if not r["strict"] or not CORE.panel.program_score(q, tok.decode(r["tokens"], skip_special_tokens=False))[0]:
                raise ValueError("Expected the old genuinely successful protected programs")
            guards.append(q | {"archive": r})
    if len(guards) != 2:
        raise ValueError("Both old repaired programs must be protected")
    deps = [Path(__file__), Path(fixture.__file__), Path(previous.__file__), Path(oracle.__file__),
            Path(canonical.__file__), previous.LOCK, base_path, guard_receipt_path, guard_raw]
    plan = {"pins": {str(p): sha(p) for p in deps}, "baseline": base, "cases": scopes, "old_repaired": guards,
            "batch": BATCH, "cap": CAP, "pilot_cap": SAMPLE_CAP, "stops": old["stops"], "samples": SAMPLES,
            "temperatures": TEMPS, "doses": DOSES, "seed": SEED, "max_donors": DONOR_LIMIT,
            "primary_gpu": 0, "scope": "Authored fresh support and sequestered program panels locked together. "
                                    "Only support failures are explored. Compiled checkpoints undergo a same-device "
                                    "test on both splits; the old two repaired cases are separate regression guards."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def model_spec(plan, role):
    if role == BASE:
        return plan["baseline"]
    return READ(REPORT / f"{role}.json")


def output_path(role, split):
    return WORK / f"{role}_{split}.json"


def baseline_or_evaluate(plan, role, split, device):
    cases = plan["old_repaired"] if split == "old_repaired" else plan["cases"][split]
    receipt = REPORT / f"{role}_{split}.json"
    raw = output_path(role, split)
    if receipt.exists():
        previous_run = READ(receipt)
        verify(LOCK, previous_run["protocol_sha256"])
        verify(raw, previous_run["raw_sha256"])
        return READ(raw)["rows"]
    spec = model_spec(plan, role)
    settings = {k: plan[k] for k in ("batch", "cap", "stops")}
    with patch.object(canonical, "cases_for", lambda _: cases):
        rows = canonical.generate({"models": {role: spec}, "settings": settings}, role, device)
    if [q["id"] for q in cases] != [q["id"] for q in rows]:
        raise ValueError("Native output order changed")
    data = {"role": role, "split": split, "gpu": int(device.index), "protocol_sha256": sha(LOCK)}
    write_json(raw, data | {"rows": rows})
    recorded = {k: sum(row[k] for row in rows) for k in ("correct", "strict")}
    recorded["eos"] = sum(row["finish"] == "eos" for row in rows)
    write_json(receipt, data | {"n": len(rows), "raw_sha256": sha(raw), "scores": recorded})
    print(role, split, recorded, flush=True)
    return rows


@torch.inference_mode()
def discover(plan, device):
    raw = WORK / "native_oracles.json"
    if raw.exists():
        raise FileExistsError(f"Discovery already exists: {raw}")
    previous_run = baseline_or_evaluate(plan, BASE, "adapt", device)
    natural_outcomes = {row["id"]: row for row in previous_run}
    spec = plan["baseline"]
    net = oracle.parent.open_model(spec, device)
    tok = Tokenizer.from_file(str(Path(spec["path"])/"tokenizer.json"))
    outcomes = {}
    for i, case in enumerate(plan["cases"]["adapt"]):
        key = case["id"]
        if natural_outcomes[key]["strict"]:
            continue
        natural = oracle.generate(net, tok, case, plan)[0]
        record = {"native_single": natural, "samples": {}, "attempts": []}
        outcomes[key] = record
        if natural["strict"]:
            print(key, "strict on native B1 already", flush=True)
            continue
        options = []
        for j, temp in enumerate(plan["temperatures"]):
            trials = oracle.generate(net, tok, case, plan, temperature=temp, seed=plan["seed"]+100*i+j)
            record["samples"][str(temp)] = trials
            options += [(f"self:{temp}:{k}", row["tokens"]) for k, row in enumerate(trials) if row["strict"]]
        options.append(("author", tok.encode(case["reference"], add_special_tokens=False).ids))
        ranked = {}
        ordered = sorted(options, key=lambda r: (-oracle.common_prefix(natural["tokens"], r[1]), r[0]))
        for donor, tokens in ordered:
            pivot = oracle.common_prefix(natural["tokens"], tokens)
            if pivot < min(len(natural["tokens"]), len(tokens)):
                ranked.setdefault(tuple(tokens), (donor, pivot))
        donors = list(ranked.items())[:plan["max_donors"]]
        for dose in plan["doses"]:
            for tokens, (name, pivot) in donors:
                if pivot+dose > len(tokens):
                    continue
                branch = oracle.BranchPatch(case["input_ids"], natural["tokens"], list(tokens), pivot, dose)
                forced = oracle.generate(net, tok, case, plan, branch=branch)[0]
                attempt = {"donor": name, "first_different": pivot, "forced_count": dose,
                           "branch_words": list(tokens[:pivot+dose]), "competitive_steps": branch.steps,
                           "generated": forced}
                record["attempts"].append(attempt)
                if forced["strict"] and branch.steps:
                    record["winning"] = attempt
                    break
            if "winning" in record:
                break
        print(key, "strict sampled", len(options)-1, "attempts", len(record["attempts"]),
              "winning dose", record.get("winning", {}).get("forced_count"), flush=True)
    write_json(raw, {"protocol_sha256": sha(LOCK), "outcomes": outcomes})
    write_json(REPORT/"native_oracles.json", {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw),
                                             "gpu": device.index, "witnesses": {k: {"strict_native_single": r["native_single"]["strict"],
                                             "attempts": len(r["attempts"]),
                                             "dose": r.get("winning", {}).get("forced_count"),
                                             "competitive_steps": len(r.get("winning", {}).get("competitive_steps", []))}
                                             for k,r in outcomes.items()}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("freeze", "discover", "evaluate"))
    cli.add_argument("--role", choices=(BASE, RELEASE), default=BASE)
    cli.add_argument("--split", choices=("adapt", "check", "old_repaired"), default="adapt")
    args = cli.parse_args()
    plan = freeze()
    if args.operation != "freeze":
        gpu = plan["primary_gpu"]
        with (CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
            device = torch.device(f"cuda:{gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.operation == "discover":
                discover(plan, device)
            else:
                baseline_or_evaluate(plan, args.role, args.split, device)
