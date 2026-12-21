"""Rebind archived teacher bodies to four equivalent support interfaces."""

import ast
from copy import deepcopy
from difflib import SequenceMatcher
import fcntl
from pathlib import Path
import re

import torch

from scripts import olmo3_cross_prompt_action_transfer as panel
from scripts import olmo3_conditioned_teacher_body_transfer as conditioned
from scripts.ifeval_run import sha, verify, write_json


RECEIPT = panel.REPORT / "api_reuse.json"
LOCK = panel.REPORT / "api_reuse_protocol.json"
MERGED = panel.WORK / "verified_with_api_reuse.json"
INTERFACES = {
    "register_overflows": ("carry", "left, right, base = first, second, radix", None),
    "carry_flags_for_entries": ("carry", None,
                               "return [repeated_carry_count(first, second, radix) for radix, first, second in entries]"),
    "compatible_schedule_pair_count": ("residue", "modulus, target = period, marker", None),
    "cross_inventory_class_matches": ("residue", "left, right = groups\nmodulus, target = period, marker", None),
}
ROLE = {"carry": "math31", "residue": "think"}
FENCE = re.compile(r"```(?:python)?[ \t]*\n(.*?)\n[ \t]*```", re.DOTALL)


def adapt_source(case, source, binding, wrapper):
    block = FENCE.search(source)
    if block is None:
        raise ValueError("The archived teacher answer did not contain a closed Python body")
    definition, = ast.parse(block.group(1)).body
    if not isinstance(definition, ast.FunctionDef):
        raise ValueError("The archived answer must have one top-level function")
    adapted, = ast.parse(case["heading"] + "\n    pass").body
    if not isinstance(adapted, ast.FunctionDef) or adapted.name != case["function"]:
        raise ValueError("Support signature changed")
    statements = ast.parse(binding).body + deepcopy(definition.body) if binding else [definition] + ast.parse(wrapper).body
    adapted.body = statements
    return f"```python\n{ast.unparse(adapted)}\n```"


def freeze(plan, tok):
    if LOCK.exists():
        result = panel.READ(LOCK)
        for file, digest in result["pins"].items():
            verify(Path(file), digest)
        return result
    witness = panel.REPORT / "native_releases.json"
    verify(panel.RELEASES, panel.READ(witness)["raw_sha256"])
    paths = [panel.LOCK, witness, panel.RELEASES, Path(__file__)]
    sources = {}
    for family, role in ROLE.items():
        data = panel.old.WORK / f"{role}_closed_body.json"
        stored = panel.old.REPORT / data.name
        verify(data, panel.READ(stored)["raw_sha256"])
        key = panel.OLD_CASES[family]
        source = next(r for r in panel.READ(data)["rows"] if r["id"] == key and r["strict"])
        sources[family] = tok.decode(source["tokens"], skip_special_tokens=False)
        paths.extend((data, stored))
    support = [q for q in plan["sets"]["support"] if q["function"] in INTERFACES]
    if not all(q["stratum"] == "paraphrase" for q in support) or len(support) != len(INTERFACES):
        raise ValueError("The interface correspondence must be confined to the four frozen paraphrase supports")
    programs = {}
    for case in support:
        family, binding, wrapper = INTERFACES[case["function"]]
        text = adapt_source(case, sources[family], binding, wrapper)
        passed, result = panel.old.prior.CORE.panel.program_score(case, text)
        if not passed:
            raise ValueError(f"The explicitly declared interface correspondence did not preserve {case['id']}: {result}")
        programs[case["id"]] = {"text": text, "family": family, "original_source": panel.OLD_CASES[family]}
    rule = {"max_pivots": 4, "dose_grid": [1, 2, 4, 8, 16], "screen_cap": 256, "max_screened": 4}
    out = {"pins": {str(p): sha(p) for p in paths}, "programs": programs, "rule": rule,
           "scope": "Secondary support-only experiment after literal action reuse and greedy teachers. "
                    "Rebind a previously successful teacher algorithm to explicitly declared equivalent API. "
                    "No new teacher inference or reference implementation is used."}
    write_json(LOCK, out)
    return out


def proposals(case, tok, natural, donor, rule):
    teacher = tok.encode(donor, add_special_tokens=False).ids
    target = conditioned.rebase_body(case, tok, natural, teacher)
    if target is None:
        return []
    hunks = [x for x in SequenceMatcher(None, natural, target, autojunk=False).get_opcodes() if x[0] != "equal"]
    alignment = []
    for _, i, _, j, _ in hunks:
        if i < len(natural) and j < len(target) and natural[i] != target[j]:
            alignment.append((i, j))
        if len(alignment) == rule["max_pivots"]:
            break
    options = {}
    for dose in rule["dose_grid"]:
        for i,j in alignment:
            fragment = target[j:j+dose]
            if len(fragment) != dose or any(t >= panel.previous_search.STUDENT_ALIAS_LIMIT for t in fragment):
                continue
            words = tuple(natural[:i] + fragment)
            options.setdefault(words, {"branch_words": list(words), "pivot": i, "dose": dose})
    return list(options.values())


@torch.inference_mode()
def run(plan, device):
    if RECEIPT.exists():
        raise FileExistsError("The secondary API reuse run is already frozen")
    model, tok = panel.open_model(plan, panel.PRIOR, device)
    config = freeze(plan, tok)
    base = panel.READ(panel.RELEASES)
    outcomes = base["outcomes"]
    summary = {}
    for case in plan["sets"]["support"]:
        key = case["id"]
        if key not in config["programs"]:
            continue
        record = outcomes[key]
        if record["winning"] or record["native_single"]["strict"]:
            summary[key] = {"already_supported": True}
            continue
        donor = config["programs"][key]
        natural = record["native_single"]
        options = proposals(case,tok,natural["tokens"],donor["text"],config["rule"])
        passing = panel.previous_search.prefill.screen(model,tok,case,options,plan,config["rule"])
        attempts, winner = [], None
        for candidate in [p for p in options if p in passing or p["dose"] == 1]:
            trial = panel.certify(model,tok,plan,case,natural,candidate["branch_words"],candidate["pivot"],
                                  candidate["dose"],ROLE[donor["family"]],"archived_teacher_api")
            if trial is not None:
                attempts.append(trial)
            if panel.eligible(trial,plan):
                winner = trial
                break
        record["api_attempts"] = attempts
        if winner:
            record["winning"] = winner
        summary[key] = {"archived_source": donor["original_source"], "proposals": len(options),
                        "passing_prefills": len(passing), "native_trials": len(attempts),
                        "winner": None if winner is None else {x: winner[x] for x in
                            ("source","mode","first_different","forced_count","competitive_steps")}}
        print(key, summary[key], flush=True)
    write_json(MERGED, base | {"api_protocol_sha256": sha(LOCK), "primary_releases_sha256": sha(panel.RELEASES)})
    write_json(RECEIPT, {"api_protocol_sha256": sha(LOCK), "raw_sha256": sha(MERGED), "outcomes": summary})


if __name__ == "__main__":
    plan = panel.freeze()
    gpu = 0
    with (panel.old.prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        run(plan, torch.device(f"cuda:{gpu}"))
