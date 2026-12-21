"""Freeze and score sign-sequence transfer from a physical one-row candidate."""

import argparse
from collections import Counter
from hashlib import sha256
from math import comb
from pathlib import Path
import re
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import eval_olmo3_alternate_zone_archive_groups as gate
from scripts import eval_olmo3_cross_shape_public_mbpp as runner
from scripts import olmo3_alternate_zone_transfer_programs as author
from scripts.ifeval_run import sha, verify, write_json


candidate = gate.candidate
prior, incumbent = candidate.prior, candidate.first
REPORT = candidate.REPORT / "fresh_transfer"
WORK = candidate.WORK / REPORT.name
LOCK, OUT, JOINT = (REPORT / name for name in ("protocol.json", "paired.json", "unused_registration.json"))
CASES = WORK / "cases.json"
MODELS = (incumbent.ROLE, candidate.ROLE)
SIZE, GPU, SEED, CAP = 28, 4, 202612201797, 768
SHAPES = (4, 1)
ROW = 1797


def normal(text):
    return " ".join(re.findall("[a-z0-9]+", text.casefold()))


def freeze():
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(CASES, plan["cases_sha256"])
        return plan
    previous = prior.freeze()
    inputs = (incumbent.MODEL, candidate.MODEL)
    models = {role: prior.READ(path) for role, path in zip(MODELS, inputs, strict=True)}
    old_fit, fit = (prior.pinned(path) for path in (incumbent.FIT, candidate.FIT))
    original_free, new_free, reloaded = (prior.pinned(path) for path in (incumbent.FREE, gate.FREE, candidate.RELOAD))
    for path, record in zip(inputs, (old_fit, fit), strict=True):
        verify(path, record["pins"][str(path)])
    if (not original_free["ready_for_public"] or not new_free["ready_for_public"] or not reloaded["reload_pass"]
            or reloaded["positions"] != 4975 or set(fit["audit"]["changed_coordinates_by_row"]) != {str(ROW)}
            or any(model["parameters"] != runner.PARAMETERS for model in models.values())):
        raise ValueError("The frozen exact incumbent and one-row physical candidate must pass the archive gates")
    tokenizers = [Path(model["path"]) / "tokenizer.json" for model in models.values()]
    for model, path in zip(models.values(), tokenizers, strict=True):
        verify(path, model["files"]["tokenizer.json"])
    if sha(tokenizers[0]) != sha(tokenizers[1]):
        raise ValueError("Both checkpoints need the exact same tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizers[0]))
    archive_sources = (candidate.REGISTRY, prior.cross.LOCK, runner.source.fixed.held.CASES)
    roster = list(prior.pinned(candidate.REGISTRY)["cases"])
    base_cases = prior.pinned(prior.cross.LOCK)
    roster.extend(base_cases["old_repairs"])
    roster.extend(case for cases in base_cases["sets"].values() for case in cases)
    previous_held = runner.source.fixed.held.CASES
    if previous_held.is_file():
        old = prior.READ(previous_held)
        if isinstance(old, list):
            roster.extend(row for row in old if isinstance(row, dict))
    ids = {row["id"] for row in roster if "id" in row}
    names = {row["function"] for row in roster if "function" in row}
    prompts = {normal(row["question"]) for row in roster if "question" in row}
    tokens = {tuple(row["input_ids"]) for row in roster if "input_ids" in row}
    released, oracles = [], {}
    fence = chr(96)*3
    for row in author.panel():
        test = {k:v for k,v in row.items() if k!="oracle"}
        prompt = prior.OLD.prior.code_prompt(test)
        input_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        text = normal(test["question"])
        if test["id"] in ids or test["function"] in names or text in prompts or tuple(input_ids) in tokens:
            raise ValueError(f"Panel duplicates a registered item: {test['id']}")
        if not runner.source.panel.program_score(test, "\n".join((fence+"python", row["oracle"], fence)))[0]:
            raise ValueError(f"Isolated production scorer rejected a fixed oracle: {test['id']}")
        ids.add(test["id"])
        names.add(test["function"])
        prompts.add(text)
        tokens.add(tuple(input_ids))
        released.append(test | {"prompt": prompt, "input_ids": input_ids})
        oracles[test["id"]] = sha256(row["oracle"].encode()).hexdigest()
    strata = Counter(row["stratum"] for row in released)
    if len(released) != SIZE or strata != {"sign_sequence":12, "structural":16}:
        raise ValueError("The frozen panel needs exactly 12 sign tasks and 16 controls")
    groups = [released[i:i+4] for i in range(0, SIZE, 4)]
    if any(len({row["stratum"] for row in group}) != 2 for group in groups):
        raise ValueError("Each true B4 group needs both fixed strata")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    runner.source.fixed.reserved.write_private(CASES, released)
    deps = (Path(__file__), Path(author.__file__), Path(runner.__file__), Path(prior.OLD.__file__),
            Path(prior.__file__), Path(gate.__file__), prior.LOCK, incumbent.FIT, incumbent.FREE,
            candidate.FIT, candidate.RELOAD, gate.FREE, *inputs, *tokenizers,
            Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
            *(path for path in archive_sources if path.is_file()))
    plan = {"pins": {str(path):sha(path) for path in deps}, "cases_sha256": sha(CASES),
            "cases": [row["id"] for row in released], "models": models, "parameters": runner.PARAMETERS,
            "gpu": GPU, "shapes": list(SHAPES), "cap": CAP, "stops": previous["stops"],
            "strata": dict(strata), "assertions": sum(len(row["tests"]) for row in released),
            "oracles": oracles, "b4_groups": [[row["id"] for row in group] for group in groups],
            "edited_row": ROW, "bootstrap_seed": SEED,
            "scope": "Original authored sign-sequence relatives and structural retention controls. Fixed physical arms, "
                     "matched native BF16 cached greedy B1/B4 on one GPU. Primary outcome is paired strict isolated "
                     "correctness and natural EOS in both shapes. Also report token cost and first divergent token. "
                     "No fresh panel item or model output was used to fit or select the physical candidate."}
    write_json(LOCK, plan)
    return plan


def summarize(plan):
    runner.summarize(plan, True)
    base = prior.pinned(OUT)
    cases = prior.READ(CASES)
    all_rows = {role: {shape:prior.READ(runner.raw_paths(role,shape)[0])["rows"] for shape in SHAPES}
                for role in MODELS}
    records, shape_diffs = [], Counter()
    for i,case in enumerate(cases):
        row = {"id":case["id"], "stratum":case["stratum"], "family":case["family"], "shapes":{}}
        for shape in SHAPES:
            before, after = (all_rows[role][shape][i] for role in MODELS)
            tokens = [r["tokens"] + ([] if r["terminal"] is None else [r["terminal"]]) for r in (before,after)]
            divergence = next(((j,a,b) for j,(a,b) in enumerate(zip(*tokens)) if a!=b), None)
            exact = tokens[0] == tokens[1]
            if not exact and divergence is None:
                raise ValueError("A generated path is a strict prefix despite matching its stop or fixed cap")
            row["shapes"][str(shape)] = {"same_tokens":exact, "strict":[before["strict"],after["strict"]],
                                         "eos":[before["terminal"],after["terminal"]],
                                         "delivered_tokens":list(map(len,tokens)), "first_divergence":divergence}
            if divergence:
                shape_diffs[f"B{shape}"] += 1
                shape_diffs[f"B{shape}_edited_row_at_first_divergence"] += int(ROW in divergence[1:])
        row["strict_both"] = [all(row["shapes"][str(s)]["strict"][j] for s in SHAPES) for j in range(2)]
        records.append(row)
    strata = {}
    for split in ("sign_sequence","structural"):
        selected = [row for row in records if row["stratum"]==split]
        strata[split] = {"n":len(selected),"strict_both":[sum(r["strict_both"][j] for r in selected) for j in range(2)],
                         "wins":sum(r["strict_both"]==[False,True] for r in selected),
                         "losses":sum(r["strict_both"]==[True,False] for r in selected)}
    pair, = base["paired"].values()
    wins, losses = pair["wins"], pair["losses"]
    discordant = wins+losses
    pair["exact_two_sided_sign_test_p"] = min(1., 2*sum(comb(discordant,j) for j in range(min(wins,losses)+1))/2**discordant)
    base.update(strata=strata, first_divergences=dict(shape_diffs), items=records)
    write_json(OUT, base)
    print({key:base[key] for key in ("results","paired","strata","first_divergences")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","score","compare"))
    args = parser.parse_args()
    plan = freeze()
    with patch.multiple(runner, REPORT=REPORT, WORK=WORK, LOCK=LOCK, CASES=CASES, JOINT=JOINT, COUNTS=OUT,
                        CONTROLS=MODELS, SIZE=SIZE, GPU=GPU, SEED=SEED, SHAPES=SHAPES):
        if args.stage == "score":
            runner.score(plan, plan["models"])
        elif args.stage == "compare":
            summarize(plan)
        else:
            print(f"Frozen {len(plan['cases'])} authored programs and {plan['assertions']} isolated assertions",flush=True)


if __name__ == "__main__":
    main()
