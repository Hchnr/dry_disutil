"""Pair the raw teachers and frozen code artifacts, with fixed isolated score replay."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import audit_olmo31_independent_code_score_replay as checker
from scripts import eval_olmo31_independent_code_teachers as study
from scripts.ifeval_run import sha, write_json

source = study.source
LOCK = study.REPORT / "execution_replay_protocol.json"
REPLAY = study.REPORT / "execution_replay.json"
RESULT = study.REPORT / "comparison.json"
ROLES = study.OLD + study.ROLES
BASE, COMPACT, DENSE, CODE, MATH = ROLES
VIEWS = source.GROUPS


def read_book(plan):
    base = source.freeze()
    rows = source.READ(source.ROWS)
    ids = [q["id"] for q in rows[VIEWS[0]]]
    if len(ids) != 36 or any(ids != [q["id"] for q in rows[v]] for v in VIEWS):
        raise ValueError("Unpaired teacher diagnostic inventory")
    book, pins = {}, {}
    for role in ROLES:
        raw = role in study.ROLES
        spec = plan["models"][role] if raw else base["models"][role]
        tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        book[role] = {}
        for view in VIEWS:
            group = {}
            for begin in range(0, len(ids), plan["batch"]):
                required = ids[begin:begin+plan["batch"]]
                if raw:
                    packet = study.read_packet(plan, role, view, begin, required)
                    receipt, _ = study.paths(role, view, begin)
                else:
                    packet = source.read_packet(base, role, view, begin, required)
                    receipt, _ = source.packet(role, view, begin)
                pins[str(receipt)] = sha(receipt)
                group.update({q["id"]: q for q in packet})
            for key, case in zip(ids, rows[view], strict=True):
                record = group[key]
                text = tok.decode(record["tokens"], skip_special_tokens=False)
                if (source.fmt.matching_format("fenced", text) != record["single_python_block"] or
                    record["joint"] != (record["correct"] and record["finish"] == "eos" and
                                        record["single_python_block"])):
                    raise ValueError("Native decoded format disagrees with archived score")
                group[key] = record | {"text": text, "family": case["family"],
                    "checker_input": checker.digest_bytes(checker.scorer_input(case, text))}
            book[role][view] = group
    if len(pins) != 50:
        raise ValueError("The five-arm diagnostic packet inventory is incomplete")
    return ids, book, rows, pins


def freeze_replay(plan, book, cases, pins):
    same, fixture = {}, {}
    for role in ROLES:
        for view in VIEWS:
            for case in cases[view]:
                key = case["id"]
                row = book[role][view][key]
                digest = row["checker_input"]
                identity = key, digest
                bucket = same.setdefault(identity, [])
                bucket.append({"role": role, "view": view, "correct": row["correct"], "verdict": row["verdict"]})
                fixture[identity] = (case, row["text"])
    queue = [{"id": key[0], "checker_input": key[1], "observations": outcomes}
             for key, outcomes in same.items() if any(t["correct"] for t in outcomes)]
    record = {"protocol_sha256": sha(study.LOCK), "original_packets": pins,
              "analysis_sha256": sha(Path(__file__)), "repeats": plan["repeat_execution"], "programs": queue,
              "scope": "Freeze all distinct programs with at least one native execution pass by actual isolated "
                       "payload digest and task ID. Use the same isolated runner with no source changes. "
                       "Original scores remain historical observations."}
    if LOCK.exists():
        if source.READ(LOCK) != record:
            raise ValueError("The repeat-execution registry changed")
    else:
        write_json(LOCK, record)
    return record, fixture


def replay(p, hold):
    def grade(item):
        case, text = hold[item["id"], item["checker_input"]]
        if checker.digest_bytes(checker.scorer_input(case, text)) != item["checker_input"]:
            raise ValueError("The native judge's replay input changed")
        seq = [source.native.official.judge("code_closed", case, text)["verdict"] for _ in range(p["repeats"])]
        counts = dict(Counter(seq))
        all_original = all(q["correct"] for q in item["observations"])
        return item | {"repeat_verdicts": counts, "repeat_sequence": seq,
                        "robust": all_original and counts.get("pass") == p["repeats"]}
    with ThreadPoolExecutor(8) as jobs:
        result = list(jobs.map(grade, p["programs"]))
    data = {"protocol_sha256": sha(LOCK), "outcomes": result,
            "unique_passing_programs_seen": len(result), "robust_programs": sum(r["robust"] for r in result)}
    write_json(REPLAY, data)
    print("stable execution", data["robust_programs"], "/", len(result), flush=True)
    return data


def divergence(old, new):
    before, after = old["tokens"], new["tokens"]
    i = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
    return {"at": i, "reference_token": before[i] if i < len(before) else None,
            "candidate_token": after[i] if i < len(after) else None,
            "reference_finish": old["finish"], "candidate_finish": new["finish"]}


def pair(books, ids, left, right, draws, metric):
    arrays = []
    wordings = {}
    for view in VIEWS:
        a, b = books[left][view], books[right][view]
        d = np.array([int(a[k][metric]) - int(b[k][metric]) for k in ids])
        arrays.append(d)
        changed = [k for k in ids if a[k][metric] != b[k][metric]]
        wordings[view] = {
            "wins": [k for k in changed if a[k][metric]],
            "losses": [k for k in changed if b[k][metric]],
            "case_details": {k: {"teacher": {"verdict": a[k]["verdict"], "format": a[k]["single_python_block"],
                                             "finish": a[k]["finish"], "tokens": len(a[k]["tokens"])},
                                 "reference": {"verdict": b[k]["verdict"], "format": b[k]["single_python_block"],
                                               "finish": b[k]["finish"], "tokens": len(b[k]["tokens"])},
                                 "first_comparison": divergence(b[k], a[k])}
                             for k in changed},
            "same_token_and_stop": sum((x["tokens"], x["finish"]) == (b[k]["tokens"], b[k]["finish"])
                                       for k, x in a.items()),
            "same_native_text_and_stop": sum((x["text"], x["finish"]) == (b[k]["text"], b[k]["finish"])
                                             for k, x in a.items()),
        }
    delta = 100*np.asarray(arrays).mean(0)
    ci = np.quantile(delta[draws].mean(1), [.025, .975]).tolist()
    return {"delta_pp": float(delta.mean()), "ci95_pp": ci, "wordings": wordings}


def oracle(books, ids, metric):
    entries = {}
    for view in VIEWS:
        teachers = {k: [role for role in study.ROLES if books[role][view][k][metric]] for k in ids}
        extra = {k: roles for k, roles in teachers.items() if roles and not books[COMPACT][view][k][metric]}
        only_model = [k for k, roles in teachers.items() if not roles and books[COMPACT][view][k][metric]]
        entries[view] = {"teacher_union": sum(bool(r) for r in teachers.values()),
                         "teacher_extra_vs_compact": extra, "compact_without_teacher": only_model}
    return entries


def structure(book, ids):
    out = {}
    for view in VIEWS:
        src, mix = book[MATH][view], book[BASE][view]
        diffs = {}
        for key in ids:
            if (src[key]["tokens"], src[key]["finish"]) == (mix[key]["tokens"], mix[key]["finish"]):
                continue
            change = divergence(src[key], mix[key])
            diffs[key] = change | {"involves_physical_row": 74694 in (change["reference_token"],
                                                                    change["candidate_token"])}
        out[view] = {"changed": len(diffs), "all_activating_one_row": all(q["involves_physical_row"]
                                                                      for q in diffs.values()), "cases": diffs}
    return out


def compare(plan, ids, book, pins, replayed):
    robust = {(q["id"], q["checker_input"]) for q in replayed["outcomes"] if q["robust"]}
    counts = {}
    for role in ROLES:
        split = {}
        for view in VIEWS:
            for key, r in book[role][view].items():
                r["robust_execution"] = (key, r["checker_input"]) in robust
                r["robust_joint"] = r["robust_execution"] and r["single_python_block"] and r["finish"] == "eos"
            samples = book[role][view].values()
            split[view] = {k: sum(q[k] for q in samples)
                               for k in ("correct", "single_python_block", "joint", "robust_execution", "robust_joint")}
            split[view] |= {"eos": sum(q["finish"] == "eos" for q in samples),
                            "cap": sum(q["finish"] == "length" for q in samples),
                            "any_renamed_marker": sum(bool(q.get("teacher_only_marker_counts")) for q in samples),
                            "after_think_only_single": sum(q.get("post_think_single_block", False) and
                                                           not q["single_python_block"] for q in samples)}
        counts[role] = split
    base = source.freeze()
    draws = np.random.default_rng(base["seed"]).integers(len(ids), size=(base["draws"], len(ids)))
    deltas = {f"{r}_vs_{b}": {metric: pair(book, ids, r, b, draws, metric)
                             for metric in ("joint", "robust_joint", "robust_execution")}
              for r in study.ROLES for b in study.OLD}
    write_json(RESULT, {"protocol_sha256": sha(study.LOCK), "replay_sha256": sha(REPLAY), "packets": pins,
              "cases": len(ids), "counts": counts, "paired": deltas,
              "teacher_oracle": {metric: oracle(book, ids, metric)
                                 for metric in ("joint", "robust_joint", "robust_execution")},
              "raw_math_vs_one_row": structure(book, ids)})
    print(counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze_replay", "compare"))
    args = cli.parse_args()
    plan = study.freeze()
    ids, book, cases, pins = read_book(plan)
    registry, inputs = freeze_replay(plan, book, cases, pins)
    if args.mode == "freeze_replay":
        print(sha(LOCK), len(registry["programs"]), flush=True)
    else:
        compared = replay(registry, inputs)
        compare(plan, ids, book, pins, compared)
