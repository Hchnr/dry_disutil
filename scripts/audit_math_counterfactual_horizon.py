"""Measure how much real Math continuation is needed to rescue Code on fresh ASDiv."""

import argparse
from fractions import Fraction

import torch

from drydistill.generation import NUM
from scripts import math_counterfactual_protocol as protocol
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_counterfactual_replay import first_split

AUDIT_LOCK = REPORTS / "math_counterfactual_horizon_lock.json"
AUDIT = REPORTS / "math_counterfactual_horizon.json"
WIDTHS = (1, 8, 32)


def gold_visible(text, answer):
    """Conservatively exclude any injected prefix that already displays the answer."""
    value = Fraction(answer)
    for match in NUM.finditer(text):
        try:
            if Fraction(match[0].replace(",", "")) == value:
                return True
        except ValueError:
            continue
    return False


def protocol_rows():
    fixed, settings, tok = protocol.freeze()
    sources = {}
    matched = {}
    for name in protocol.FIT_NAMES:
        path = protocol.WORK / f"screen_{name}.json"
        record = read_json(path)
        verify(protocol.LOCK, record["lock_sha256"])
        verify(protocol.receipt(name), record["checkpoint_sha256"])
        sources[name] = sha(path)
        matched[name] = {r["id"]: r for r in record["rows"]}
    rows = []
    cohorts = {"raw_failure": 0, "right_but_truncated": 0}
    excluded = []
    for case in fixed["screen"]:
        row = case["row"]
        if row["task"] != "gsm_diag":
            continue
        code, donor = (matched[n][row["id"]] for n in protocol.FIT_NAMES)
        if not donor["correct"] or donor["finish"] == "length":
            continue
        if code["correct"] and code["finish"] != "length":
            continue
        group = "right_but_truncated" if code["correct"] else "raw_failure"
        cohorts[group] += 1
        start = first_split(code["generated"], donor["generated"])
        for width in WIDTHS:
            end = None if start is None else start + width
            if end is None or end >= min(len(code["generated"]), len(donor["generated"])):
                excluded.append([row["id"], width, "no shared room for intervention"])
                continue
            labels = code["generated"][:end], donor["generated"][:end]
            if any(gold_visible(tok.decode(p, skip_special_tokens=False), row["answer"]) for p in labels):
                excluded.append([row["id"], width, "answer numeral in forced prefix"])
                continue
            options = []
            for name, prefix in zip(("anchor", "donor"), labels, strict=True):
                item = dict(row, id=f"{row['id']}/{width}/{name}")
                options.append({"row": item, "input": case["input"] + prefix, "prefix": prefix,
                                "limit": case["limit"] - len(prefix)})
            rows.append({"case": row["id"], "width": width, "start": start, "group": group,
                         "branches": options})
    audit = {"script_sha256": sha(__file__), "cohort_sha256": sha(protocol.LOCK), "screen_sources": sources,
             "baseline_disagreements": cohorts, "eligible": rows, "exclusions": excluded,
             "used_for_weight_construction": False}
    if AUDIT_LOCK.exists() and read_json(AUDIT_LOCK) != audit:
        raise ValueError("The causal audit changed after freeze")
    if not AUDIT_LOCK.exists():
        write_json(AUDIT_LOCK, audit)
    return audit, settings, tok


@torch.inference_mode()
def run(device):
    audit, settings, tok = protocol_rows()
    if AUDIT.exists():
        raise FileExistsError(AUDIT)
    pairs = audit["eligible"]
    runs, preflight = [], None
    consumed = 0
    if pairs:
        torch.cuda.set_device(device)
        model = protocol.load("code", device)
        cases = [branch for case in pairs for branch in case["branches"]]
        runs, preflight = protocol.generate(model, cases, tok, settings)
        by_id = {r["id"]: r for r in runs}
        consumed = sum(len(r["input"]) + len(by_id[r["row"]["id"]]["generated"]) for r in cases)
    outcomes = {}
    for width in WIDTHS:
        data = [p for p in pairs if p["width"] == width]
        counts = {"pairs": len(data), "both_completed_correct": 0, "donor_only": 0, "anchor_only": 0,
                  "neither_completed_correct": 0}
        for item in data:
            verdicts = tuple(bool(by_id[x["row"]["id"]]["correct"] and by_id[x["row"]["id"]]["finish"] != "length")
                             for x in item["branches"])
            key = {(False, False): "neither_completed_correct", (False, True): "donor_only",
                   (True, False): "anchor_only", (True, True): "both_completed_correct"}[verdicts]
            counts[key] += 1
        outcomes[width] = counts
    protocol.WORK.mkdir(parents=True, exist_ok=True)
    trace = protocol.WORK / "horizon_audit.json"
    write_json(trace, {"lock_sha256": sha(AUDIT_LOCK), "rows": runs})
    write_json(AUDIT, {"lock_sha256": sha(AUDIT_LOCK), "trace_sha256": sha(trace),
                       "baseline_disagreements": audit["baseline_disagreements"], "cost_tokens": consumed,
                       "preflight": preflight, "outcomes": outcomes, "used_for_weight_construction": False})
    print(audit["baseline_disagreements"], outcomes, "tokens", consumed, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:7")
    run(cli.parse_args().device)
