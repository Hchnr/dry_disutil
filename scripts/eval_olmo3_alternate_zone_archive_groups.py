"""Check unforced native generation in the exact registered archive groups."""

from pathlib import Path

import torch

from scripts import olmo3_compile_alternate_zone_archive as candidate
from scripts.ifeval_run import sha, verify, write_json


FREE = candidate.REPORT / "free_exact_groups.json"
RAW = candidate.WORK / "free_exact_groups.raw.json"


def summarize(rows, expected, strict):
    observed = {row["id"]: row for row in rows}
    if len(observed) != len(rows):
        raise ValueError("A case was duplicated in one native layout")
    matches = {key for key, target in expected.items()
               if observed[key]["terminal"] is not None and candidate.first.tokens_of(observed[key]) == target}
    misses = sorted(key for key in strict if not observed[key]["strict"])
    return {"strict": sum(row["strict"] for row in rows), "required_strict": len(strict),
            "missed_required": misses, "registered_paths": len(expected), "exact_registered_paths": len(matches),
            "mismatching_ids": sorted(set(expected) - matches)}


@torch.inference_mode()
def run():
    prior, first = candidate.prior, candidate.first
    if FREE.exists():
        return prior.pinned(FREE)
    plan = prior.pinned(candidate.LOCK)
    fit, reloaded = (prior.pinned(path) for path in (candidate.FIT, candidate.RELOAD))
    if not fit["published"] or not reloaded["reload_pass"]:
        raise ValueError("The physical candidate must pass independent replay before free generation")
    verify(candidate.MODEL, fit["pins"][str(candidate.MODEL)])
    b4, b1, _, cases = candidate.layouts()
    layouts = {"B1": b1, "B4": b4["calibration"]}
    originals = prior.cross.freeze()
    lookup = {row["id"]: row for cohort in prior.COHORTS for row in
              (originals["old_repairs"] if cohort == "old_repairs" else originals["sets"][cohort])}
    lookup.update(cases)
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tokenizer = prior.model({"models": {candidate.ROLE: prior.READ(candidate.MODEL)}}, candidate.ROLE, device)
        records, report, costs, groups = {}, {}, {}, {}
        for shape, batches in layouts.items():
            records[shape], groups[shape] = [], []
            expected, strict = {}, set()
            for batch in batches:
                rows = batch["rows"]
                ids = [r["id"].removesuffix("::B1") for r in rows]
                cases = [lookup[key] for key in ids]
                if [r["input_ids"] for r in rows] != [c["input_ids"] for c in cases]:
                    raise ValueError("A native generation group changed prompt geometry")
                result = prior.OLD.generate(net, tokenizer, cases, b4 | {"batch": len(rows)})
                if [r["id"] for r in result] != ids:
                    raise ValueError("A native generation group changed runtime lane order")
                records[shape].extend(result)
                groups[shape].append(ids)
                expected.update({key: row["target"] for key, row in zip(ids, rows, strict=True)
                                 if row["kind"] != "filler"})
                strict.update(key for key, row in zip(ids, rows, strict=True)
                              if row["kind"] in {"preserve", "restore_correct"})
            report[shape] = summarize(records[shape], expected, strict)
            focal = next(row for row in records[shape] if row["id"] == candidate.CASE)
            costs[shape] = len(first.tokens_of(focal))
            print(shape, report[shape], "new program tokens", costs[shape], flush=True)
    negative = next(row for row in records["B1"] if row["id"] == first.SHORT)
    limit = prior.pinned(first.FREE)["short_negative_b1"]["limit"]
    negative_count = len(first.tokens_of(negative))
    negative_pass = negative["terminal"] in b4["stops"] and negative_count <= limit
    accepted = negative_pass and max(costs.values()) <= plan["cap"] and all(
        not row["missed_required"] and not row["mismatching_ids"] for row in report.values())
    write_json(RAW, {"gpu": plan["gpu"], "groups": groups, **records})
    pins = (Path(__file__), candidate.LOCK, candidate.FIT, candidate.RELOAD, candidate.REQUIREMENTS, candidate.MODEL)
    result = {"pins": {str(file): sha(file) for file in pins}, **report, "raw_sha256": sha(RAW),
              "ready_for_public": accepted, "case": candidate.CASE, "strict_donor_tokens": costs,
              "short_negative_b1": {"kept_budget": negative_pass, "limit": limit, "tokens": negative_count,
                                    "strict": negative["strict"]},
              "generation_groups": groups}
    write_json(FREE, result)
    return result


if __name__ == "__main__":
    result = run()
    print(FREE, result["ready_for_public"], flush=True)
    if not result["ready_for_public"]:
        raise SystemExit(2)
