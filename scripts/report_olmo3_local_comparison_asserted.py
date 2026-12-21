"""Re-score the sealed fresh outputs using executable assertions instead of expressions."""

import ast
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo3_local_comparison_transfer as panel
from scripts.ifeval_run import sha, verify, write_json


prior, source = panel.prior, panel.runner.source
RESULT = panel.REPORT / "asserted_paired.json"
INVALIDATION = panel.REPORT / "superseded_expression_score.json"
CORRECTED = panel.WORK / "asserted_cases.json"


def audited_cases(plan):
    originals = prior.READ(panel.CASES)
    references = {case["id"]: case for case in panel.author.inventory()}
    tok = Tokenizer.from_file(str(Path(plan["models"][panel.BASE]["path"]) / "tokenizer.json"))
    cases = []
    fence = chr(96) * 3
    for original in originals:
        reference = references[original["id"]]
        if reference["tests"] != original["tests"]:
            raise ValueError("The old fixture must reproduce the original test expressions")
        assertions = [f"assert {value}" for value in original["tests"]]
        statements = [ast.parse(test).body for test in assertions]
        if not all(len(nodes) == 1 and isinstance(nodes[0], ast.Assert) for nodes in statements):
            raise ValueError("Every evaluated check must be an actual Python assertion")
        amended = original | {"tests": assertions}
        prompt = prior.OLD.prior.code_prompt(amended)
        if original["prompt"] != prompt or tok.encode(prompt, add_special_tokens=False).ids != original["input_ids"]:
            raise ValueError("Amended tests changed the prompt or token IDs; rescore alone would be invalid")
        correct = f"{fence}python\n{reference['oracle']}\n{fence}"
        broken = f"{fence}python\n{reference['heading']}\n    return None\n{fence}"
        if source.panel.program_score(amended, correct) != (True, "pass"):
            raise ValueError(f"The corrected tests reject the verified reference {amended['id']}")
        if source.panel.program_score(amended, broken) != (False, "wrong"):
            raise ValueError(f"The corrected tests did not actively reject a wrong reference {amended['id']}")
        cases.append(amended)
    panel.runner.source.fixed.reserved.write_private(CORRECTED, cases)
    return cases, tok


def score_role(cases, tok, role, plan, pins):
    masks, summary, per_case = {}, {}, {}
    for shape in plan["shapes"]:
        name = f"{role}_b{shape}.json"
        raw, receipt = panel.WORK / name, panel.REPORT / name
        seal = prior.READ(receipt)
        verify(raw, seal["raw_sha256"])
        verify(panel.LOCK if role == panel.BASE else panel.JOIN, seal["registration_sha256"])
        pins[str(receipt)] = sha(receipt)
        outputs = prior.READ(raw)["rows"]
        if [row["id"] for row in outputs] != plan["cases"]:
            raise ValueError("The original generated outputs do not match the corrected panel")
        rescored = []
        for case, row in zip(cases, outputs, strict=True):
            tokens = panel.incumbent.tokens_of(row)
            result = prior.OLD.score(case, tok, case["input_ids"], tokens, set(plan["stops"]))
            if result["tokens"] != row["tokens"] or result["terminal"] != row["terminal"]:
                raise ValueError("Rescoring changed the generated tokens or natural stop")
            rescored.append({"id": row["id"], "strict": result["strict"], "correct": result["correct"],
                              "terminal": result["terminal"], "score": result["score"]})
        key = f"B{shape}"
        per_case[key] = rescored
        masks[shape] = np.array([row["strict"] for row in rescored], dtype=bool)
        lengths = [len(panel.incumbent.tokens_of(row)) for row in outputs]
        summary[key] = {"strict": int(masks[shape].sum()), "eos": sum(row["terminal"] is not None for row in rescored),
                        "delivered_tokens": sum(lengths),
                        "batch_rounds": sum(max(lengths[i:i + shape]) for i in range(0, len(lengths), shape))}
    both = masks[1] & masks[4]
    summary["both_strict"] = int(both.sum())
    summary["both_strict_by_stratum"] = {tag: sum(bool(ok) and case["stratum"] == tag for case, ok in zip(cases, both, strict=True))
                                           for tag in plan["strata"]}
    matched = {case["pair"] for case in cases if case["pair"] is not None}
    summary["matched_semantic_pairs_both_strict"] = sum(
        all(bool(ok) for case, ok in zip(cases, both, strict=True) if case["pair"] == key) for key in matched)
    return both, summary, per_case


def run():
    if RESULT.exists():
        return prior.pinned(RESULT)
    plan = panel.freeze()
    old = prior.pinned(panel.RESULT)
    cases, tok = audited_cases(plan)
    pins = {str(path): sha(path) for path in (Path(__file__), panel.LOCK, panel.JOIN, panel.RESULT, CORRECTED,
                                             Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"))}
    models = (panel.BASE, panel.candidate.ROLE)
    scored = [score_role(cases, tok, role, plan, pins) for role in models]
    counts = {role: item[1] for role, item in zip(models, scored, strict=True)}
    ids = plan["cases"]
    difference = scored[1][0].astype(int) - scored[0][0].astype(int)
    sampled = np.random.default_rng(panel.SEED).integers(0, len(ids), size=(20_000, len(ids)))
    confidence = (100 * np.percentile(difference[sampled].mean(1), (2.5, 97.5))).tolist()
    novel_actions = {shape: [{key: value for key, value in row.items() if key != "strict"} | {"asserted_strict": [
        next(item["strict"] for item in slot[2][shape] if item["id"] == row["id"]) for slot in scored]}
                             for row in records] for shape, records in old["first_changed_actions"].items()}
    result = {"pins": pins, "n": len(ids), "assertions": sum(len(case["tests"]) for case in cases),
              "known_wrong_reference_rejected": len(ids), "results": counts,
              "paired": {"strict_both_delta_points": float(100 * difference.mean()), "ci95_points": confidence,
                         "wins": [key for key, change in zip(ids, difference, strict=True) if change > 0],
                         "losses": [key for key, change in zip(ids, difference, strict=True) if change < 0]},
              "first_changed_actions": novel_actions, "rescored_from_sealed_tokens": True,
              "per_case": {role: item[2] for role, item in zip(models, scored, strict=True)}}
    write_json(RESULT, result)
    write_json(INVALIDATION, {"pins": {str(panel.RESULT): sha(panel.RESULT), str(RESULT): sha(RESULT)},
                              "invalid_fields": "All old correctness/strict/counts derived from missing assert statements.",
                              "still_valid": "Prompt and model hashes, tokens, EOS, runtime and pair first-divergence records."})
    print(counts, result["paired"], novel_actions, flush=True)
    return result


if __name__ == "__main__":
    run()
