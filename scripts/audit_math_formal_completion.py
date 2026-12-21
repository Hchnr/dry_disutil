"""Describe completion and repetition in archived formal mathematics generations."""

import argparse
import json
import zlib
from collections import Counter
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from drydistill.generation import load_rows, score
from scripts import eval_math_delta_formal as directional
from scripts import eval_math_dpo_formal as dpo
from scripts import math_code_channel_formal as formal
from scripts.audit_math_code_channel_formal import findings
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json


def repetition(text, tokens):
    tail = tokens[-128:]
    spans = [tuple(tail[i:i + 16]) for i in range(len(tail) - 15)]
    repeated = sum(v - 1 for v in Counter(spans).values())
    cycle = any(len(tail) >= 4 * width and tail[-4 * width:] == tail[-width:] * 4 for width in range(1, 25))
    suffix = text.encode("utf-8")[-2048:]
    ratio = len(zlib.compress(suffix)) / len(suffix) if len(suffix) >= 256 else None
    return {"tail_repeated_16gram": repeated / len(spans) if spans else 0.0,
            "four_exact_tail_cycles": cycle, "tail_deflate_ratio": ratio}


def rows_for(scope, cfg, previous):
    paths = {"code": (Path(cfg["code_layered_formal_cache"]), "olmo-code"),
             "math31": (formal.OUTPUTS / "olmo-math31", "olmo-math31")}
    validated = {}
    for role, (folder, name) in paths.items():
        rows, receipt = formal.validate_rows(folder, cfg, name, previous["expected_ids"], previous["common_settings"])
        validated[role] = rows, receipt["sha256"]
    if scope == "anchors":
        return validated
    for role, root, lock_file, report in (("directional", directional.ROOT, directional.LOCK, directional.SCORES),
                                         ("dpo", dpo.ROOT, dpo.LOCK, dpo.SCORES)):
        lock = read_json(lock_file)
        verify(lock_file, read_json(report)["formal_lock_sha256"])
        alias = lock["candidate"]
        folder = root / "results/generation" / alias
        expected = dict(previous["common_settings"], name=alias, model_hash=lock["candidate_manifest_sha256"])
        if read_json(folder / "formal.config.json") != expected:
            raise ValueError("The candidate uses a different scoring or generation protocol")
        end = read_json(folder / "formal.done.json")
        raw = folder / "formal.jsonl"
        verify(raw, end["sha256"])
        if (end["count"], end["resumed"], end["parameters"]) != (1483, 0, 7_298_011_136):
            raise ValueError("The frozen formal run did not complete from zero")
        validated[role] = [json.loads(line) for line in raw.read_text().splitlines()], end["sha256"]
    return validated


def counts(records):
    ratio = [r["tail_deflate_ratio"] for r in records if r["tail_deflate_ratio"] is not None]
    return {"questions": len(records), "raw_correct": sum(r["correct"] for r in records),
            "nontruncated_correct": sum(r["correct"] and r["finish"] != "length" for r in records),
            "supported_correct_evidence": sum(r["supported_correct_evidence"] for r in records),
            "explicit_correct_final_line": sum(r["explicit_correct_final"] for r in records),
            "four_exact_tail_cycles": sum(r["four_exact_tail_cycles"] for r in records),
            "repeated_tail_16grams_median_pct": 100 * median(r["tail_repeated_16gram"] for r in records),
            "deflate_median_pct": 100 * median(ratio) if ratio else None}


def completion_gains(before, after):
    recovered = [r for key, r in before.items()
                 if not (r["correct"] and r["finish"] != "length")
                 and after[key]["correct"] and after[key]["finish"] != "length"]
    return {"newly_completed_correct": len(recovered),
            "previously_capped_with_correct_evidence": sum(
                r["finish"] == "length" and r["supported_correct_evidence"] for r in recovered)}


def run(scope):
    cfg = read_json(formal.PLAN)
    previous = formal.freeze(cfg)
    targets = {x["id"]: x for x in load_rows("gsm8k")}
    tk = Tokenizer.from_file(previous["common_settings"]["config"]["tokenizer"])
    observed = {}
    for name, (rows, digest) in rows_for(scope, cfg, previous).items():
        raw = {}
        for row in rows:
            if row["task"] != "gsm8k":
                continue
            target = targets[row["id"]]
            if score(target, row["text"])["correct"] != row["correct"]:
                raise ValueError(f"Primary number scoring changed for {name}/{row['id']}")
            tokens = tk.encode(row["text"], add_special_tokens=False).ids
            raw[row["id"]] = findings(row, target["answer"], tk) | repetition(row["text"], tokens)
        if set(raw) != set(targets):
            raise ValueError(f"Formal mathematics item IDs differ: {name}")
        cap = [r for r in raw.values() if r["finish"] == "length"]
        normal = [r for r in raw.values() if r["finish"] != "length"]
        observed[name] = {"raw_sha256": digest, "complete_set": counts(list(raw.values())),
                          "length_cap": counts(cap), "natural_stop": counts(normal), "rows": raw}
        print(name, {k: observed[name][k] for k in ("complete_set", "length_cap")}, flush=True)
    out = REPORTS / f"math_formal_completion_{scope}.json"
    result = {"official_protocol_sha256": sha(formal.LOCK), "posthoc_text_analysis": True,
              "recurrence_computed_from_archived_text_reencoded": True, "observed": observed}
    if scope == "all":
        result["paired_completion"] = {
            candidate: {
                teacher: {"gains": completion_gains(observed[teacher]["rows"], observed[candidate]["rows"]),
                          "losses": completion_gains(observed[candidate]["rows"], observed[teacher]["rows"])}
                for teacher in ("code", "math31")}
            for candidate in ("directional", "dpo")}
    write_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("anchors", "all"))
    run(parser.parse_args().scope)
