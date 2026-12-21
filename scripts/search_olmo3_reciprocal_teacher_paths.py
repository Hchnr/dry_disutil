"""Confirm short successful teacher releases in the student's native cached policy."""

import argparse
import fcntl
from pathlib import Path
import re

import torch

from scripts import olmo3_execution_panel_search as prefill
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts.ifeval_run import sha, verify, write_json


LOCK = panel.REPORT / "search_protocol.json"
RECEIPT = panel.REPORT / "native_oracles.json"
ORACLE = panel.WORK / "native_oracles.json"
KNOWN_PREVIOUS = panel.prior.REPORT / "native_unforced_witnesses.json"
ORACLE_GPUS = (0, 4)
STUDENT_ALIAS_LIMIT = 100256


def freeze(plan):
    if LOCK.exists():
        search = panel.prior.READ(LOCK)
        for p, digest in search["pins"].items():
            verify(Path(p), digest)
        return search
    trajectories = {}
    receipts = [Path(__file__), panel.LOCK, Path(prefill.__file__), KNOWN_PREVIOUS]
    cases = plan["cases"]["adapt"]
    for role in panel.ROLES:
        raw = panel.output_path(role, "adapt")
        receipt = panel.REPORT / raw.name
        verify(raw, panel.prior.READ(receipt)["raw_sha256"])
        full = panel.prior.READ(raw)
        verify(panel.LOCK, full["protocol_sha256"])
        rows = full["rows"]
        if full["role"] != role or [r["id"] for r in rows] != [q["id"] for q in cases]:
            raise ValueError(f"Input program trajectories are inconsistent for {role}")
        trajectories[role] = rows
        receipts.extend((raw, receipt))
    eligible, counts = {}, {}
    for q, student in zip(cases, trajectories[panel.BASE], strict=True):
        key = q["id"]
        passing = []
        for role in panel.DONORS:
            row = next(r for r in trajectories[role] if r["id"] == key)
            if row["strict"]:
                passing.append(role)
        counts[key] = {"student_strict": student["strict"], "successful_donors": passing}
        if passing and not student["strict"]:
            eligible[key] = passing
    shards = {str(gpu): list(eligible)[i::len(ORACLE_GPUS)] for i, gpu in enumerate(ORACLE_GPUS)}
    search = {"pins": {str(p): sha(p) for p in receipts}, "eligible": eligible, "source_counts": counts,
              "shards": shards, "screen_cap": 256, "max_screened": 6, "max_competitive_steps_per_case": 8,
              "scope": "A teacher's successful concrete completion is the sole action source. Test a raw shared "
                       "prefix and a function-body rebase that preserves the student's framing, prioritizing "
                       "the function-body proposals at equal dose. Exclude student B4 and B1 successes. Batched "
                       "prefills prioritize native checks, and cached free rollout certifies each release."}
    write_json(LOCK, search)
    print("donor-covered student failures", {p: ds for p, ds in eligible.items()}, flush=True)
    return search


def body_rebase(case, tokenizer, natural, teacher):
    definition = re.compile(rf"(?m)^def\s+{re.escape(case['function'])}\s*\(")
    student_text, teacher_text = (tokenizer.decode(words, skip_special_tokens=False) for words in (natural, teacher))
    student_def, teacher_def = (list(definition.finditer(text)) for text in (student_text, teacher_text))
    if len(student_def) != 1 or len(teacher_def) != 1:
        return None
    student_header = student_text[:student_def[0].start()]
    new_text = student_header + teacher_text[teacher_def[0].start():]
    stitched = tokenizer.encode(new_text, add_special_tokens=False).ids
    pivot = panel.oracle.common_prefix(natural, stitched)
    if not tokenizer.decode(natural[:pivot], skip_special_tokens=False).startswith(student_header):
        return None
    return stitched


@torch.inference_mode()
def screen_and_confirm(plan, search, gpu):
    net, tok = panel.open_role(plan, panel.BASE, torch.device(f"cuda:{gpu}"))
    cases = {q["id"]: q for q in plan["cases"]["adapt"]}
    sources = {role: {r["id"]: r for r in panel.prior.READ(panel.output_path(role, "adapt"))["rows"]}
               for role in panel.DONORS}
    result = {}
    path = panel.WORK / f"oracle_gpu{gpu}.json"
    if path.exists():
        archived = panel.prior.READ(path)
        verify(LOCK, archived["search_protocol_sha256"])
        result = archived["outcomes"]
    for identifier in search["shards"][str(gpu)]:
        if identifier in result:
            continue
        case = cases[identifier]
        natural = panel.oracle.generate(net, tok, case, plan)[0]
        row = {"native_single": natural, "gpu": gpu, "attempts": [], "screened": 0}
        candidates = {}
        if not natural["strict"]:
            alternatives = []
            for donor in search["eligible"][identifier]:
                teacher = sources[donor][identifier]["tokens"]
                rebound = body_rebase(case, tok, natural["tokens"], teacher)
                if rebound is not None:
                    alternatives.append(("function_body", donor, rebound))
                alternatives.append(("shared_prefix", donor, teacher))
            for dose in plan["doses"]:
                for mode, donor, teacher in sorted(alternatives, key=lambda r: r[0]):
                    pivot = panel.oracle.common_prefix(natural["tokens"], teacher)
                    if pivot >= len(natural["tokens"]) or pivot+dose > len(teacher):
                        continue
                    proposed = tuple(teacher[:pivot+dose])
                    if any(i >= STUDENT_ALIAS_LIMIT for i in proposed[pivot:]):
                        continue
                    candidate = candidates.setdefault(proposed, {"branch_words": list(proposed),
                                                                   "first_different": pivot, "forced_count": dose,
                                                                   "mode": mode, "donors": []})
                    if donor not in candidate["donors"]:
                        candidate["donors"].append(donor)
        options = list(candidates.values())
        if options:
            passing = prefill.screen(net, tok, case, options, plan, search)
            row["screened"] = len(passing)
            # Recheck single-token interventions even when batching ranks them differently.
            prioritized = [p for p in options if p["forced_count"] == 1 or p in passing]
            for candidate in prioritized:
                patcher = panel.oracle.BranchPatch(case["input_ids"], natural["tokens"], candidate["branch_words"],
                                                   candidate["first_different"], candidate["forced_count"])
                generated = panel.oracle.generate(net, tok, case, plan, branch=patcher)[0]
                found = candidate | {"competitive_steps": patcher.steps, "generated": generated}
                row["attempts"].append(found)
                if (generated["strict"] and patcher.steps and
                    len(patcher.steps) <= search["max_competitive_steps_per_case"]):
                    row["winning"] = found
                    break
        result[identifier] = row
        print(identifier, "native winner", row.get("winning", {}).get("forced_count"),
              "source", row.get("winning", {}).get("donors"), flush=True)
        write_json(path, {"search_protocol_sha256": sha(LOCK), "outcomes": result})


def collect(search):
    sources = [panel.WORK / f"oracle_gpu{gpu}.json" for gpu in ORACLE_GPUS if search["shards"][str(gpu)]]
    runs = {}
    for p in sources:
        raw = panel.prior.READ(p)
        verify(LOCK, raw["search_protocol_sha256"])
        for key, row in raw["outcomes"].items():
            if key not in search["shards"][str(row["gpu"])] or key in runs:
                raise ValueError(f"Wrong source shard for {key}")
            runs[key] = row
    if runs.keys() != search["eligible"].keys():
        raise ValueError("Native search has not finished")
    write_json(ORACLE, {"search_protocol_sha256": sha(LOCK), "shards": {str(p): sha(p) for p in sources},
                        "outcomes": runs})
    summary = {}
    for case, entry in runs.items():
        winner = entry.get("winning")
        summary[case] = {"single_row_already_passed": entry["native_single"]["strict"],
                         "screened": entry["screened"], "exact_attempts": len(entry["attempts"])}
        if winner:
            summary[case] |= {"source": winner["donors"], "all_successful_sources": search["eligible"][case],
                              "dose": winner["forced_count"], "first_different": winner["first_different"],
                              "mode": winner["mode"],
                              "competitive_steps": winner["competitive_steps"]}
    write_json(RECEIPT, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(ORACLE), "summary": summary})
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("freeze", "screen", "collect"))
    cli.add_argument("--gpu", type=int, choices=ORACLE_GPUS, default=0)
    args = cli.parse_args()
    plan = panel.freeze()
    search = freeze(plan)
    if args.operation == "collect":
        collect(search)
    elif args.operation == "screen" and search["shards"][str(args.gpu)]:
        with (panel.prior.CORE.panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(args.gpu)
            torch.set_float32_matmul_precision("highest")
            screen_and_confirm(plan, search, args.gpu)
