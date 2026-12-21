"""Audit frozen native code scores by repeating exact executable outputs on CPU."""

import argparse
import fcntl
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo31_transport_validation as fresh
from scripts.ifeval_run import sha, verify, write_json

REPORT = fresh.REPORT.with_name("olmo31_transport_validation_score_audit")
WORK = fresh.WORK.with_name("olmo31_transport_validation_score_audit")
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "score_audit.json"
PANEL_SHA256 = "2d3aab52fc81231d9c7d428c6d4fb597de0593768818c23233c8a00d4296418d"
ROLES = (
    fresh.BASE,
    fresh.SMALL,
    fresh.DENSE,
    "program_body",
    "program_body_reverse",
    "program_body_compact",
)
PAIRS = (
    ("program_body", fresh.DENSE),
    ("program_body", "program_body_reverse"),
    ("program_body_compact", fresh.SMALL),
)
REPEATS = 8
READ, SAVE = fresh.READ, fresh.SAVE
previous = fresh.previous


def freeze():
    verify(fresh.LOCK, PANEL_SHA256)
    panel = fresh.freeze()
    pins = {
        str(path): sha(path)
        for path in (
            Path(__file__),
            fresh.LOCK,
            Path(fresh.__file__),
            Path(previous.__file__),
            Path(previous.native.official.__file__),
            Path(previous.fmt.__file__),
            Path("src/drydistill/code_test.py"),
            Path("src/drydistill/_isolated_python.py"),
        )
    }
    proof = {
        "panel_sha256": PANEL_SHA256,
        "pins": pins,
        "roles": list(ROLES),
        "paired_endpoints": [list(pair) for pair in PAIRS],
        "repeats": REPEATS,
        "n_tasks": panel["n_tasks"],
        "groups": panel["groups"],
        "draws": panel["draws"],
        "seed": panel["seed"],
        "scope": "Read frozen scores and exact generated token streams only. In each task and wording, "
        "include every distinct decoded output with an archived strict positive in any fixed role. "
        "Re-execute each unique output eight times via the original isolated code_closed judge. "
        "Keep all archived roles sharing the exact text, including different stops. "
        "Compare exact text, exact tokens and stop, and archived strict labels across roles. "
        "Compute paired estimates from the original labels over 24 underlying tasks, with both "
        "wordings locked together. Repeat scores are an audit and never replace archived labels.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != proof:
                raise ValueError("The score-only audit changed after freezing")
        else:
            write_json(LOCK, proof)
    return panel, proof


def readiness(panel, plan):
    expected = []
    for role in plan["roles"]:
        folder = fresh.REPORT / role
        if role not in panel["models"]:
            expected.append(folder / "model.json")
        expected.extend(
            folder / f"{group}_{start:02d}.json"
            for group in plan["groups"]
            for start in range(0, plan["n_tasks"], panel["batch"])
        )
    return [str(path) for path in expected if not path.is_file()]


def collect(panel, plan):
    source = Path(panel["models"][fresh.BASE]["path"]) / "tokenizer.json"
    verify(source, panel["models"][fresh.BASE]["metadata"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(source))
    registry = READ(fresh.ROWS)
    groups = plan["groups"]
    ids = [q["id"] for q in registry[groups[0]]]
    if (
        len(ids) != plan["n_tasks"]
        or len(ids) != len(set(ids))
        or any([q["id"] for q in registry[g]] != ids for g in groups)
    ):
        raise ValueError("The frozen score runs must pair 24 underlying tasks")
    cases = {(g, q["id"]): q for g in groups for q in registry[g]}
    fixed = panel | {"models": {role: fresh.registered(panel, role) for role in plan["roles"]}}
    readings, pins = {}, {}
    with patch.multiple(previous, REPORT=fresh.REPORT, WORK=fresh.WORK, LOCK=fresh.LOCK, ROWS=fresh.ROWS):
        for role in plan["roles"]:
            readings[role] = {}
            if role not in panel["models"]:
                receipt = fresh.REPORT / role / "model.json"
                pins[str(receipt)] = sha(receipt)
            if (
                fixed["models"][role]["metadata"]["tokenizer.json"]
                != panel["models"][fresh.BASE]["metadata"]["tokenizer.json"]
            ):
                raise ValueError("Recorded models do not share the frozen tokenizer")
            for group in groups:
                for start in range(0, len(ids), panel["batch"]):
                    chunk = ids[start : start + panel["batch"]]
                    rows = previous.read_packet(fixed, role, group, start, chunk)
                    path, _ = previous.packet(role, group, start)
                    pins[str(path)] = sha(path)
                    for row in rows:
                        text = tok.decode(row["tokens"], skip_special_tokens=False)
                        fenced = previous.fmt.matching_format("fenced", text)
                        if (
                            row["single_python_block"] != fenced
                            or row["strict"] != (row["correct"] and row["finish"] == "eos")
                            or row["joint"] != (row["strict"] and fenced)
                        ):
                            raise ValueError(
                                "Archived strict label does not match the unchanged output contract"
                            )
                        readings[role][group, row["id"]] = row | {"text": text}
    return ids, cases, readings, pins


def run_repeats(plan, cases, readings):
    occurrences = {}
    for role, rows in readings.items():
        for key, row in rows.items():
            group = occurrences.setdefault((*key, row["text"]), {})
            group[role] = {field: row[field] for field in ("joint", "correct", "finish", "verdict")}
    positive = {key: roles for key, roles in occurrences.items() if any(p["joint"] for p in roles.values())}

    def recheck(item):
        (wording, ident, text), roles = item
        program_sha = hashlib.sha256(text.encode()).hexdigest()
        key = hashlib.sha256(json.dumps([wording, ident, program_sha]).encode()).hexdigest()
        out = WORK / f"program_{key}.json"
        header = {
            "protocol_sha256": sha(LOCK),
            "wording": wording,
            "id": ident,
            "decoded_output_sha256": program_sha,
            "original": roles,
        }
        if out.exists():
            receipt = READ(out)
            if {k: receipt[k] for k in header} != header or len(receipt["repeated_judge"]) != plan["repeats"]:
                raise ValueError("A prior CPU score receipt belongs to another program or audit")
        else:
            q = cases[wording, ident]
            scores = [previous.native.official.judge("code_closed", q, text) for _ in range(plan["repeats"])]
            receipt = header | {"repeated_judge": scores}
            SAVE(out, receipt)
        return out, receipt

    with ThreadPoolExecutor(8) as executor:
        audited = list(executor.map(recheck, sorted(positive.items())))
    refs = {str(path): sha(path) for path, _ in audited}
    stable = varied = all_fail = 0
    disagreements = {r: 0 for r in plan["roles"]}
    for _, receipt in audited:
        repeated = [x["correct"] for x in receipt["repeated_judge"]]
        stable += all(repeated)
        varied += any(repeated) and not all(repeated)
        all_fail += not any(repeated)
        for role, record in receipt["original"].items():
            disagreements[role] += any(correct != record["correct"] for correct in repeated)
    return {
        "unique_strict_positive_outputs": len(audited),
        "checker_invocations": len(audited) * plan["repeats"],
        "all_eight_pass": stable,
        "mixed_check_results": varied,
        "all_eight_fail": all_fail,
        "role_occurrences_with_execution_disagreement": disagreements,
        "private_repeat_receipts": refs,
    }


def compare(plan, ids, readings):
    groups = plan["groups"]
    roles = plan["roles"]
    y = {
        role: np.array([[readings[role][group, key]["joint"] for key in ids] for group in groups], dtype=int)
        for role in roles
    }
    points = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    paired = {}
    for left, right in plan["paired_endpoints"]:
        delta = y[left] - y[right]
        change = 100 * delta.mean(axis=0)
        paired[f"{left}_vs_{right}"] = {
            "delta_pp": float(change.mean()),
            "ci95_pp": np.quantile(change[points].mean(axis=1), [0.025, 0.975]).tolist(),
            "gains": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    identical = {}
    for left, right in combinations(roles, 2):
        result = {}
        for group in groups:
            members = [(readings[left][group, key], readings[right][group, key]) for key in ids]
            raw = [(a, b) for a, b in members if a["text"] == b["text"]]
            same_stop = [(a, b) for a, b in raw if a["finish"] == b["finish"]]
            result[group] = {
                "exact_text": len(raw),
                "exact_text_and_stop": len(same_stop),
                "exact_tokens_and_stop": sum(a["tokens"] == b["tokens"] for a, b in same_stop),
                "strict_positive_on_both_with_identical_output": sum(
                    a["joint"] and b["joint"] for a, b in same_stop
                ),
                "strict_label_disagreements_with_identical_output": sum(
                    a["joint"] != b["joint"] for a, b in same_stop
                ),
            }
        identical[f"{left}_vs_{right}"] = result
    counts = {
        role: {
            "by_wording": {g: int(value[i].sum()) for i, g in enumerate(groups)},
            "strict_total": int(value.sum()),
            "both_wordings": int(value.all(axis=0).sum()),
        }
        for role, value in y.items()
    }
    return counts, paired, identical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "status", "audit"))
    command = parser.parse_args().mode
    panel, plan = freeze()
    missing = readiness(panel, plan)
    if command == "freeze":
        print(sha(LOCK), plan["repeats"], len(missing), flush=True)
    elif command == "status":
        print(json.dumps({"pending_receipts": len(missing), "missing": missing}), flush=True)
    elif missing:
        raise FileNotFoundError(f"Awaiting {len(missing)} final role and packet receipts")
    else:
        with (WORK / "audit.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            ids, cases, readings, pins = collect(panel, plan)
            repeated = run_repeats(plan, cases, readings)
            counts, paired, identical = compare(plan, ids, readings)
            report = {
                "protocol_sha256": sha(LOCK),
                "panel_sha256": plan["panel_sha256"],
                "n_tasks": len(ids),
                "counts": counts,
                "paired": paired,
                "score_repeats": repeated,
                "identical_outputs": identical,
                "source_receipts": pins,
            }
            write_json(RESULT, report)
            print(
                json.dumps(
                    {
                        "counts": counts,
                        "paired": paired,
                        "score_repeats": {
                            k: v for k, v in repeated.items() if k != "private_repeat_receipts"
                        },
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
