"""Freeze archived program cases and collect their isolated single-row paths."""

import argparse
from pathlib import Path

from scripts import olmo3_native_margin_fit as native
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = native.REPORT / "cross_shape"
WORK = native.WORK / "cross_shape"
LOCK = REPORT / "archive_protocol.json"
RESULT = REPORT / "archive_b1.json"
CURRENT, DONOR = native.ROLE, prior.PARENT


def existing_models(previous):
    return previous["models"] | {CURRENT: prior.READ(native.REPORT / f"{CURRENT}.json"),
                                  prior.FITTED: prior.READ(prior.REPORT / f"{prior.FITTED}.json")}


def freeze(gpu):
    previous = prior.freeze()
    if LOCK.exists():
        data = prior.pinned(LOCK)
        if data["gpu"] != gpu:
            raise ValueError("Archive and fit use the same registered H100")
        return data, previous
    files = [Path(__file__), Path(prior.__file__), prior.LOCK, native.FIT, native.VERIFIED,
             native.REPORT / f"{CURRENT}.json", native.REPORT / "archived_free_b4.json"]
    native_free = prior.pinned(files[-1])
    if not native_free["all_successes_retained"] or not prior.pinned(native.VERIFIED)["reload_b4_pass"]:
        raise ValueError("The B4 starting model lacks a completed physical proof")
    source = prior.cross.freeze()
    all_cases = {row["id"]: row for cohort in prior.COHORTS for row in
                 (source["old_repairs"] if cohort == "old_repairs" else source["sets"][cohort])}
    obligations = {row["id"]: row["kind"] for batch in previous["calibration"] for row in batch["rows"]
                   if row["kind"] != "filler"}
    if len(obligations) != 20 or list(obligations.values()).count("preserve") != 17:
        raise ValueError("The prior B4 path cohort changed")
    # Supplement only from the earliest support split, never from either fresh program suite.
    cases = [all_cases[case_id] | {"archive_kind": kind} for case_id, kind in obligations.items()]
    cases += [row | {"archive_kind": "earliest_support"} for row in source["sets"]["support"]
              if row["id"] not in obligations]
    data = {"pins": {str(path): sha(path) for path in files}, "gpu": gpu, "cases": cases,
            "max_new_tokens": previous["cap"], "current": CURRENT, "donor": DONOR,
            "selection": "Use all twenty existing calibration cases and missing entries of the old support split. "
                         "First run the exact B4 checkpoint naturally in B1. Keep its strict successes. "
                         "Run the two-row parent in B1 on strict failures only. Parent-only strict completions are "
                         "candidate functional paths; neither previous fresh program suite can influence the fit.",
            "unsupported": "A B4 correct target can also be screened for B1 transport when both B1 arms fail. "
                           "Immutable-rival conflict rules out only a prefix path, not function correctness."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, data)
    return data, previous


def generate_one_role(previous, data, device, role, cases):
    path = WORK / f"b1_{role}.json"
    receipt = REPORT / f"b1_{role}.json"
    ids = [case["id"] for case in cases]
    if receipt.exists():
        meta = prior.pinned(receipt)
        verify(path, meta["raw_sha256"])
        if meta["ids"] != ids or meta["gpu"] != device.index:
            raise ValueError("B1 archive completion receipt has different prompts or device")
        raw = prior.READ(path)
        if meta["model"] != role or [row["id"] for row in raw["rows"]] != ids:
            raise ValueError("Cached completion identity is inconsistent")
        return raw["rows"]
    rows = []
    if cases:
        net, tokenizer = prior.model(previous | {"models": existing_models(previous)}, role, device)
        rows = prior.OLD.generate(net, tokenizer, cases, previous | {"batch": 1})
    if [row["id"] for row in rows] != ids:
        raise ValueError("B1 generation returned a different item order")
    write_json(path, {"gpu": device.index, "role": role, "rows": rows})
    write_json(receipt, {"pins": {str(LOCK): sha(LOCK)}, "model": role, "gpu": device.index, "ids": ids,
                         "raw_sha256": sha(path), "strict": sum(row["strict"] for row in rows)})
    return rows


def collect(data, previous, device):
    if RESULT.exists():
        return prior.pinned(RESULT)
    cases = data["cases"]
    current = generate_one_role(previous, data, device, CURRENT, cases)
    missed = [case for case, row in zip(cases, current, strict=True) if not row["strict"]]
    donor = generate_one_role(previous, data, device, DONOR, missed)
    by_id = {row["id"]: row for row in donor}
    b4 = {row["id"]: row for batch in previous["calibration"] for row in batch["rows"] if row["kind"] != "filler"}
    candidates = []
    for case, observed in zip(cases, current, strict=True):
        case_id = case["id"]
        protected = b4.get(case_id)
        alternate = by_id.get(case_id)
        if observed["strict"]:
            tokens = observed["tokens"] + [observed["terminal"]]
            source = "guard_b1"
        elif alternate is not None and alternate["strict"]:
            tokens = alternate["tokens"] + [alternate["terminal"]]
            source = "parent_b1"
        elif protected is not None and protected["kind"] == "preserve":
            tokens = protected["target"]
            source = "screen_b4_to_b1"
        else:
            continue
        if not tokens or tokens[-1] not in previous["stops"]:
            raise ValueError("Candidate target must terminate with its recorded native EOS")
        candidates.append({"id": case_id, "key": f"{case_id}::B1", "source": source, "tokens": tokens,
                           "input_ids": case["input_ids"]})
    result = {"pins": {str(path): sha(path) for path in (LOCK, REPORT / f"b1_{CURRENT}.json", REPORT / f"b1_{DONOR}.json")},
              "gpu": device.index, "candidates": candidates, "current_strict": sum(row["strict"] for row in current),
              "parent_search_count": len(donor), "parent_only_strict": sum(row["strict"] for row in donor),
              "archived_b4_correct_transport_screens": sum(row["source"] == "screen_b4_to_b1" for row in candidates)}
    write_json(RESULT, result)
    print("B1 archive", {key: value for key, value in result.items() if key not in ("pins", "candidates")}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    data, previous = freeze(args.gpu)
    with prior.gpu_lease(args.gpu) as device:
        collect(data, previous, device)


if __name__ == "__main__":
    main()
