"""Cold-check two already-fitted program-body artifacts on a separate 36-function panel."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from scripts import audit_olmo31_independent_code_score_replay as isolated
from scripts import eval_olmo31_independent_compact_code as base
from scripts import eval_olmo31_static_body_holdout as old_source
from scripts import report_olmo31_independent_code_teachers as paired
from scripts.ifeval_run import sha, verify, write_json

REPORT = base.REPORT / "program_body_extension"
WORK = base.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
REPLAY_LOCK = REPORT / "execution_replay_protocol.json"
REPLAY = REPORT / "execution_replay.json"
FIT = Path("reports/delta_geometry/olmo31_verified_stub_branch/readout")
PROSPECTIVE = Path("reports/delta_geometry/olmo31_transport_validation")
ROLES = ("program_body", "program_body_reverse")
ALL = (*base.ROLES, *ROLES)
REPEATS = 8
PARAMETERS = 7_298_011_136


def freeze():
    prior = base.freeze()
    if LOCK.exists():
        own = base.READ(LOCK)
        for file, digest in own["pins"].items():
            verify(file, digest)
        return own
    fit_lock = FIT / "protocol.json"
    construction = FIT / "construction.json"
    physical = FIT / "checkpoints.json"
    build = base.READ(construction)
    record = base.READ(physical)
    verify(fit_lock, build["protocol_sha256"])
    verify(fit_lock, record["protocol_sha256"])
    verify(construction, record["construction_sha256"])
    if not build["admitted"] or set(record["models"]) != set(ROLES):
        raise ValueError("The previously fitted body and matched reverse must both be admitted")
    slots = base.READ(old_source.ROWS)
    all_source_ids = {q["id"] for rows in slots.values() for q in rows}
    names = {key.rsplit("/", 1)[-1] for key in all_source_ids}
    topics = base.READ(base.ROWS)[base.GROUPS[0]]
    if len(names) != 24 or len(topics) != 36 or names & {q["entry"] for q in topics}:
        raise ValueError("Secondary code cases overlap the released fit sources")
    citation = [Path(__file__).resolve(), base.LOCK, base.ROWS, old_source.LOCK,
                old_source.ROWS, fit_lock, construction, physical, PROSPECTIVE / "protocol.json"]
    specs = dict(prior["models"])
    for role in ROLES:
        registration = PROSPECTIVE / role / "model.json"
        old = base.READ(registration)
        verify(PROSPECTIVE / "protocol.json", old["protocol_sha256"])
        verify(physical, old["external_sha256"])
        physical_spec = record["models"][role]
        spec = base.math_held.model_record(physical_spec)
        if old["external_key"] != role or spec != old["model"] or spec["parameters"] != PARAMETERS:
            raise ValueError("The physical role differs from the prior prospectively scored checkpoint")
        if physical_spec["changed_keys"] != ["lm_head.weight"] or len(physical_spec["changed_rows"]) != 38:
            raise ValueError("Unexpected physical edit key or row count")
        specs[role] = spec
        citation.append(registration)
    for r in base.ROLES:
        for v in base.GROUPS:
            for i in range(0, len(topics), prior["batch"]):
                ids = [q["id"] for q in topics[i:i+prior["batch"]]]
                base.read_packet(prior, r, v, i, ids)
                path, _ = base.packet(r, v, i)
                citation.append(path)
    p = {
        "pins": {str(p): sha(p) for p in citation}, "models": specs, "batch": prior["batch"],
        "shape": prior["shape"], "stops": prior["stops"], "roles": list(ROLES), "references": list(base.ROLES),
        "functions": len(topics), "old_fit_functions": len(names), "repeat_execution": REPEATS,
        "dose_ratio": build["reversed_BF16_squared_dose"]/build["actual_BF16_squared_dose"],
        "scope": "Fixed secondary diagnostic of the already fitted physical dense body and reverse. "
                 "All code prompts, order, hidden tests, native B8, stop criteria, and execution grader "
                 "are from the existing 36-function panel. The panel did not supply fit cases.",
        "analysis": "Report execution, strict conjunction with natural EOS and a single code fence, "
                    "and 8 fixed isolated repetitions by exact program and test payload. Continue to require "
                    "no prior failure on coincident scorer inputs for a robust pass. Preserve all original "
                    "reports and compare paired underlying IDs. No tuning or model selection.",
    }
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    write_json(LOCK, p)
    return p


def run(plan, role, gpu):
    lease = base.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with patch.multiple(base, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            base.run(plan, role, gpu)


def complete_book(plan):
    prior = base.freeze()
    cases = base.READ(base.ROWS)
    ids = [q["id"] for q in cases[base.GROUPS[0]]]
    if len(ids) != 36 or any(ids != [q["id"] for q in cases[group]] for group in base.GROUPS):
        raise ValueError("The old code inputs are not fully paired")
    pins, book = {}, {}
    tok = Tokenizer.from_file(str(Path(plan["models"]["math_forward"]["path"]) / "tokenizer.json"))
    for role in ALL:
        book[role] = {}
        overrides = ({"REPORT": REPORT, "WORK": WORK, "LOCK": LOCK} if role in ROLES else {})
        with patch.multiple(base, **overrides) if overrides else patch.object(base, "LOCK", base.LOCK):
            for group in base.GROUPS:
                data = {}
                for i in range(0, len(ids), plan["batch"]):
                    expected = ids[i:i+plan["batch"]]
                    raw = base.read_packet(plan if role in ROLES else prior, role, group, i, expected)
                    data.update((r["id"], r) for r in raw)
                    receipt, _ = base.packet(role, group, i)
                    pins[str(receipt)] = sha(receipt)
                for key, q in zip(ids, cases[group], strict=True):
                    curr = data[key]
                    text = tok.decode(curr["tokens"], skip_special_tokens=False)
                    if (curr["single_python_block"] != base.fmt.matching_format("fenced", text) or
                        curr["joint"] != (curr["correct"] and curr["single_python_block"] and curr["finish"] == "eos")):
                        raise ValueError("A historical strict result does not follow its declared contract")
                    data[key] = curr | {"text": text, "checker_input":
                                  isolated.digest_bytes(isolated.scorer_input(q, text))}
                book[role][group] = data
    if len(pins) != 50:
        raise ValueError("Five roles and both wordings must all have completed")
    return ids, book, cases, pins


def compare(plan):
    ids, book, cases, pins = complete_book(plan)
    with patch.multiple(paired, ROLES=ALL, LOCK=REPLAY_LOCK, REPLAY=REPLAY, study=SimpleNamespace(LOCK=LOCK)):
        rule, inputs = paired.freeze_replay(plan, book, cases, pins)
        audited = paired.replay(rule, inputs)
    stable = {(q["id"], q["checker_input"]) for q in audited["outcomes"] if q["robust"]}
    summary = {}
    for role, values in book.items():
        outcomes = {}
        for view, rows in values.items():
            for key, q in rows.items():
                q["robust_execution"] = (key, q["checker_input"]) in stable
                q["robust_joint"] = q["robust_execution"] and q["finish"] == "eos" and q["single_python_block"]
            lists = list(rows.values())
            outcomes[view] = {m: sum(item[m] for item in lists) for m in
                ("correct", "joint", "robust_execution", "robust_joint", "single_python_block")}
            outcomes[view] |= {"eos": sum(x["finish"] == "eos" for x in lists),
                               "cap": sum(x["finish"] == "length" for x in lists)}
        summary[role] = outcomes
    prior = base.freeze()
    draws = np.random.default_rng(prior["seed"]).integers(len(ids), size=(prior["draws"], len(ids)))
    pairs = [(role, ref) for role in ROLES for ref in base.ROLES] + [(ROLES[0], ROLES[1])]
    comparisons = {f"{role}_vs_{ref}": {k: paired.pair(book, ids, role, ref, draws, k)
                    for k in ("joint", "robust_joint", "robust_execution")} for role, ref in pairs}
    write_json(REPORT / "comparison.json", {"protocol_sha256": sha(LOCK), "execution_replay_sha256": sha(REPLAY),
                                           "n_functions": len(ids), "summary": summary,
                                           "paired": comparisons, "packets": pins})
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("freeze", "compare", *ROLES))
    p.add_argument("--gpu", type=int, default=2)
    args = p.parse_args()
    plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK), plan["functions"], plan["dose_ratio"], flush=True)
    elif args.role == "compare":
        compare(plan)
    else:
        run(plan, args.role, args.gpu)
