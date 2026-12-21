"""Rejudge each unique frozen effective APPS program three times, by case ID."""

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import eval_olmo31_two_row_apps_gate as gate
from scripts.ifeval_run import sha, verify, write_json

ROOT = gate.REPORT / "execution_recheck"
LOCK, OUT = ROOT / "protocol.json", ROOT / "scores.json"
ROUND_RECEIPT = ROOT / "three_round_raw.json"
ORIGINAL_ORDER = ROOT.with_name("execution_recheck_reporting_preflight") / "protocol.json"
SEED, TRIALS = 202612191934, 3


def effective_programs(plan, bound):
    programs = {}
    by_role = {}
    cached = {}
    all_raw = {r: gate.evidence(r, plan, bound) for r in gate.ROLES}
    provenance = gate.read(gate.RESULT)
    for r in gate.ROLES:
        verify(gate.WORK / f"{r}.json", provenance["artifact_sha256"][r])
        spec = bound["models"][r]
        if spec["tokenizer_sha256"] not in cached:
            cached[spec["tokenizer_sha256"]] = Tokenizer.from_file(f"{spec['path']}/tokenizer.json")
        tok = cached[spec["tokenizer_sha256"]]
        cases = {q["id"]: q for q in plan["cases"]}
        result = {}
        for row in all_raw[r]["rows"]:
            case = cases[row["id"]]
            text = tok.decode(row["tokens"], skip_special_tokens=False)
            program = case["prompt"] + gate.code.CODE_SUFFIX.split(text, maxsplit=1)[0]
            identifier = (row["id"], hashlib.sha256(program.encode()).hexdigest())
            if identifier in programs and programs[identifier] != (program, case["tests"]):
                raise ValueError("Inconsistent effective program for one content key")
            programs[identifier] = (program, case["tests"])
            result[row["id"]] = (identifier, row)
        by_role[r] = result
    return programs, by_role, provenance


def freeze(programs, source):
    keys = sorted(programs)
    orders = []
    for trial in range(TRIALS):
        order = [list(k) for k in keys]
        random.Random(SEED + trial).shuffle(order)
        orders.append(order)
    if gate.read(ORIGINAL_ORDER)["orders"] != orders:
        raise ValueError("Retry must reproduce the original randomized round order")
    expected = {"initial_order_lock_sha256": sha(ORIGINAL_ORDER), "sources": {str(p): sha(p) for p in (__file__, gate.LOCK, gate.REGISTRY, gate.RESULT)},
                "original_raw_sha256": source["artifact_sha256"], "orders": orders, "trials": TRIALS,
                "method": "Identical case and effective post-extraction Python program share one verdict per trial across "
                          "all roles. Execute every distinct program, randomized in each round, with the original "
                          "assertions and isolated sandbox. No GPU, inference, replacement samples or model changes. "
                          "Keep original program gate intact; summarize three-run agreement and stable pass counts."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and gate.read(LOCK) != expected:
        raise ValueError("The posthoc executor replication changed")
    if not LOCK.exists():
        write_json(LOCK, expected)
    return expected


def report(plan, bound):
    units, by_role, official = effective_programs(plan, bound)
    audit = freeze(units, official)
    if OUT.exists():
        raise FileExistsError(OUT)
    trials = {k: [] for k in units}
    receipt = {"protocol_sha256": sha(LOCK), "rounds": []}
    if ROUND_RECEIPT.exists():
        receipt = gate.read(ROUND_RECEIPT)
        verify(LOCK, receipt["protocol_sha256"])
        for i, grades in enumerate(receipt["rounds"]):
            for key, verdict in zip(audit["orders"][i], grades, strict=True):
                trials[tuple(key)].append(verdict)
    for i, order in enumerate(audit["orders"][len(receipt["rounds"]):], len(receipt["rounds"])):
        outcomes = []
        for key in order:
            unit = tuple(key)
            program, tests = units[unit]
            verdict = check(program, tests)
            trials[unit].append(verdict)
            outcomes.append(verdict)
        receipt["rounds"].append(outcomes)
        write_json(ROUND_RECEIPT, receipt)
        print("isolated replay", i + 1, "/", TRIALS, len(units), flush=True)
    ids = [q["id"] for q in plan["cases"]]
    stable = {r: np.array([all(x == "pass" for x in trials[by_role[r][i][0]]) for i in ids], dtype=np.int8)
              for r in gate.ROLES}
    samples = np.random.default_rng(plan["analysis"]["seed"]).integers(
        len(ids), size=(plan["analysis"]["paired_resamples"], len(ids))
    )
    candidate = stable["candidate"]
    result = {}
    original_counts = {}
    for role, vector in stable.items():
        actual = by_role[role]
        result[role] = {"stable_pass": int(vector.sum()),
                        "any_pass": sum("pass" in trials[actual[i][0]] for i in ids),
                        "same_token_ids_as_candidate": sum(actual[i][1]["tokens"] == by_role["candidate"][i][1]["tokens"] for i in ids),
                        "same_effective_program_as_candidate": sum(actual[i][0] == by_role["candidate"][i][0] for i in ids)}
        original_counts[role] = sum(actual[i][1]["verdict"] == "pass" for i in ids)
    delta = candidate - stable["fixed_masked"]
    best_boot = np.maximum(stable["code31"][samples].mean(1), stable["math31"][samples].mean(1))
    stable_comparison = {"fixed": {"pp": float(delta.mean() * 100),
                                   "paired95": np.quantile(100 * delta[samples].mean(1), [.025, .975]).tolist(),
                                   "gains": int((delta > 0).sum()), "losses": int((delta < 0).sum())},
                         "best_teacher": {"pp": float(100 * (candidate.mean() - max(stable["code31"].mean(), stable["math31"].mean()))),
                                          "paired95": np.quantile(100 * (candidate[samples].mean(1) - best_boot), [.025, .975]).tolist()}}
    row_ids = gate.read(Path(bound["models"]["candidate"]["receipt"]))["ordered_token_ids"]
    observed = {r: {str(t): sum(actual[i][1]["tokens"].count(t) for i in ids) for t in row_ids}
                for r, actual in by_role.items()}
    records = {}
    for r, actual in by_role.items():
        for i in ids:
            record = records.setdefault(actual[i][0], {})
            record[r] = actual[i][1]["verdict"]
    payload = {"protocol_sha256": sha(LOCK), "original_scores_sha256": sha(gate.RESULT),
               "round_by_round_raw_sha256": sha(ROUND_RECEIPT),
               "original_raw_sha256": official["artifact_sha256"], "units": len(units),
               "original_shared_source_disagreement": sum(len(set(v.values())) != 1 for v in records.values()),
               "three_run_nonunanimous": sum(len(set(v)) != 1 for v in trials.values()),
               "original_counts": original_counts, "stable_counts": result, "stable_comparison": stable_comparison,
               "edited_row_ids_in_outputs": observed, "units_with_any_timeout": sum("timeout" in v for v in trials.values()),
               "rows": [{"id": k[0], "effective_program_sha256": k[1], "rounds": v, "original_by_role": records[k]}
                        for k, v in sorted(trials.items())]}
    write_json(OUT, payload)
    print({k: payload[k] for k in ("units", "original_shared_source_disagreement", "three_run_nonunanimous",
                                   "original_counts", "stable_counts", "stable_comparison")}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run",))
    cli.parse_args()
    plan, model_registry = gate.register()
    report(plan, model_registry)
