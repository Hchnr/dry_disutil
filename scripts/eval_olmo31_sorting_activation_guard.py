"""Cold-load activation-metric candidates and score paired code panels."""

import argparse
import ast
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill import generation
from scripts import eval_olmo31_sorting_onset_guard as onset_eval
from scripts import fit_olmo31_sorting_activation_guard as fit
from scripts.ifeval_run import sha, write_json

prior, source = onset_eval.prior, onset_eval.source
study, suite, guard = onset_eval.study, onset_eval.suite, onset_eval.guard
REPORT, WORK = fit.REPORT, fit.WORK
LOCK = REPORT / "evaluation_protocol.json"
CONTROLS = ("fixed_masked", "code31", "math31", onset_eval.fit.ROLE, prior.fitted.previous.ROLE)
PANELS = ("fresh", "human", "sort")


def instruction(text):
    try:
        body = ast.parse(text).body
        if body and isinstance(body[0], ast.FunctionDef):
            text = ast.get_docstring(body[0]) or text
    except SyntaxError:
        pass
    words = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return re.sub(r"^(write|create|define|implement) (a|the) (python )?function (to )?", "", words)


def overlaps(candidate, prior_words, prior_ngrams):
    if candidate in prior_words:
        return True
    grams = guard.shingles(candidate)
    return any(len(grams & other) >= max(2, .5 * min(len(grams), len(other))) for other in prior_ngrams)


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    fit.freeze()
    earlier, prior_guard = prior.evaluation_protocol(), source.freeze()
    control = study.leases.pinned(guard.LOCK)
    previous = [Path(earlier["broad"]), *(Path(q["path"]) for q in prior_guard["partitions"].values())]
    refs = [Path(__file__), fit.LOCK, prior.LOCK, source.LOCK, guard.CORPUS, guard.PUBLIC, guard.LOCK, *previous]
    pref = [guard.cases(control, "fit"), guard.cases(control, "canary"),
            *(study.READ(path) for path in previous)]
    excluded = [case for group in pref for case in group]
    public = guard.load_rows(guard.PUBLIC)
    older_suite = Path("data/diagnostics/mbpp_diag.jsonl")
    refs.append(older_suite)
    previous_mbpp = guard.load_rows(older_suite)
    names = {q["function"] for q in excluded} | {q["entry"] for q in public}
    instructions = {instruction(q["question"]) for q in excluded + public + previous_mbpp}
    instruction_grams = [guard.shingles(text) for text in instructions]
    blocked = {"names": names, "shingles": set()}
    ids = {int(case["id"].rsplit("-", 1)[1]) for case in excluded + previous_mbpp}
    plan = study.freeze()
    tokenizers = [Tokenizer.from_file(str(Path(plan["models"][role]["path"]) / "tokenizer.json"))
                  for role in study.ROLES]
    eligible = (r for r in guard.load_rows(guard.CORPUS) if 11 <= r["task_id"] <= 510 and r["task_id"] not in ids)
    order = sorted(eligible, key=lambda r: sha256(f"drydistill-mbpp-activation-20261220/{r['task_id']}".encode()).digest())
    cases = []
    for row in order:
        text = instruction(row["text"])
        if overlaps(text, instructions, instruction_grams):
            continue
        case = guard.fixture(row, blocked, tokenizers[0])
        if case is None or any(t.encode(case["question"], add_special_tokens=False).ids != case["input_ids"]
                               for t in tokenizers[1:]):
            continue
        cases.append(case)
        blocked["names"].add(case["function"])
        instructions.add(text)
        instruction_grams.append(guard.shingles(text))
        if len(cases) == 72:
            break
    if len(cases) != 72:
        raise ValueError("The author-test remainder after exclusions is smaller than 72 eligible tasks")
    path = REPORT / "fresh_mbpp_cases.json"
    write_json(path, cases)
    refs.append(path)
    settings = {"pins": {str(p): sha(p) for p in refs}, "fresh": str(path), "fresh_batch": 12, "fresh_cap": 384,
                "sort": earlier["sort"], "human": earlier["human"], "bootstrap_seed": 202612201245,
                "scope": "72 author-test cases excluded by IDs and name/instruction overlap from training, prior "
                         "MBPP guard/held panels, archived MBPP diagnostic and HumanEval. Both fitted arms use the "
                         "same prospective program cases. Sorting and complete HumanEval are prior regression "
                         "panels. No held generation or test execution enters model selection. Compare functional "
                         "and strict pass, reselecting the stronger complete code teacher in each paired draw."}
    write_json(LOCK, settings)
    return settings


def plans(role):
    base = onset_eval.plans()
    if role not in fit.ARMS:
        return base
    candidate = study.leases.pinned(REPORT / f"{role}.json")
    if not candidate["admitted"]:
        raise ValueError(f"{role} failed the native cached source and protect gate")
    return base | {"models": base["models"] | {role: candidate["model"]}}


@torch.inference_mode()
def cold(role, gpu):
    lock = freeze()
    output = REPORT / f"{role}_cold.json"
    if output.exists():
        return study.leases.pinned(output)
    plan = plans(role)
    captured, archive = study.leases.pinned(source.OUT), suite.freeze()
    prefix_cases = study.READ(Path(source.freeze()["partitions"]["fit"]["path"]))
    source_cases = study.READ(Path(archive["source"]))
    path = prior.control.COLD
    old_targets = study.leases.pinned(path)["source"]
    prefix_settings = source.freeze()
    source_rows = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, role, device)
        prefix, _, _ = guard.generate(model, tok, prefix_cases, prefix_settings, plan["stops"])
        for shape in archive["batch"]:
            key = str(shape)
            source_rows[key], _, _ = guard.generate(model, tok, source_cases, archive | {"batch": shape}, plan["stops"])
    exact = prior.equal(prefix, [q | {"natural_eos": bool(q["tokens"][-1] in plan["stops"])}
                                  for q in captured["tracks"]])
    retained = {}
    for shape, rows in source_rows.items():
        goals = old_targets[shape]["source_targets"]
        actual = {row["id"]: row["strict"] for row in rows}
        retained[shape] = [case for case, was in goals.items() if was["strict"] and actual[case]]
    required = {shape: sum(q["strict"] for q in value["source_targets"].values()) for shape, value in old_targets.items()}
    refs = (LOCK, source.OUT, suite.LOCK, path, REPORT / f"{role}.json")
    result = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu, "prefix_exact": exact,
              "prefix_total": len(prefix), "prefix": prefix, "source": source_rows, "source_actions_retained": retained,
              "source_actions_required": required, "admitted": all(len(retained[k]) == n for k, n in required.items())}
    write_json(output, result)
    print(role, "cold", exact, "prefixes;", {k: len(v) for k, v in retained.items()}, flush=True)
    return result


@torch.inference_mode()
def evaluate(role, panel, gpu):
    setup = freeze()
    path = REPORT / f"{role}_{panel}.json"
    if path.exists():
        return study.leases.pinned(path)
    refs = [LOCK]
    if role in fit.ARMS:
        cold_file = REPORT / f"{role}_cold.json"
        if not study.leases.pinned(cold_file)["admitted"]:
            raise ValueError(f"{role} did not retain every successful source branch after cold loading")
        refs.append(cold_file)
    plan = plans(role)
    if panel == "fresh":
        cases = study.READ(Path(setup["fresh"]))
        settings, shapes = {"cap": setup["fresh_cap"]}, [setup["fresh_batch"]]
    elif panel == "sort":
        settings = suite.freeze()
        cases, shapes = study.READ(Path(setup["sort"])), settings["batch"]
    else:
        settings, cases = setup["human"], generation.load_rows("humaneval")
        if [q["id"] for q in cases] != settings["ids"]:
            raise ValueError("The frozen HumanEval regression identity changed")
        shapes = [settings["batch"]]
    results = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, role, device)
        if panel == "human":
            cases = [q | {"category": "code", "input_ids": tok.encode(q["question"], add_special_tokens=False).ids}
                     for q in cases]
        for batch in shapes:
            rows, _, _ = guard.generate(model, tok, cases, settings | {"batch": batch}, plan["stops"])
            results[str(batch) if panel == "sort" else "whole"] = rows
            print(role, panel, batch, sum(r["correct"] for r in rows), sum(r["strict"] for r in rows), flush=True)
    record = {"pins": {str(p): sha(p) for p in refs}, "role": role, "panel": panel, "rows": results, "gpu": gpu}
    write_json(path, record)
    return record


def archived(role, panel):
    if panel == "fresh":
        return REPORT / f"{role}_{panel}.json"
    if role == prior.fitted.previous.ROLE:
        return prior.control.REPORT / f"{role}_{panel}.json"
    if role == onset_eval.fit.ROLE:
        return onset_eval.report / f"{role}_{panel}.json"
    if panel == "human" and role == "fixed_masked":
        return study.REPORT / "fixed_masked_humaneval_guard.json"
    return prior.REPORT / f"{role}_{panel}.json"


def summarize():
    locked = freeze()
    rng = np.random.default_rng(locked["bootstrap_seed"])
    refs, evidence = [LOCK], {}
    for panel in PANELS:
        records = {}
        for role in (*fit.ARMS, *CONTROLS):
            path = REPORT / f"{role}_{panel}.json" if role in fit.ARMS else archived(role, panel)
            if not path.exists():
                continue
            raw = study.READ(path)
            refs.append(path)
            data = raw["rows"]
            if panel == "sort":
                rows = [{"id": x["id"], "correct": x["correct"] and y["correct"], "strict": x["strict"] and y["strict"]}
                        for x, y in zip(data["1"], data["4"], strict=True)]
            elif isinstance(data, list):
                rows = data
            else:
                rows = data["whole"]
            records[role] = rows
        if "fixed_masked" not in records:
            continue
        ids = [r["id"] for r in records["fixed_masked"]]
        if any([r["id"] for r in rows] != ids for rows in records.values()):
            raise ValueError(f"Mismatched task identity in {panel}")
        if panel == "sort":
            tasks = study.READ(Path(locked["sort"]))
            if [q["id"] for q in tasks] != ids:
                raise ValueError("Unknown sorting family order")
            group = [q["family"] for q in tasks]
        else:
            group = ids
        unique = sorted(set(group))
        samples = rng.integers(len(unique), size=(20000, len(unique)))
        table = {}
        for metric in ("correct", "strict"):
            if metric == "strict" and panel == "human":
                continue
            total = {r: sum(q[metric] for q in rows) for r, rows in records.items()}
            scores = {r: np.array([np.mean([q[metric] for label, q in zip(group, rows, strict=True) if label == g])
                                   for g in unique]) for r, rows in records.items()}
            controls = [(r, [r]) for r in records if r not in fit.ARMS]
            if "code31" in records and "math31" in records:
                controls.append(("best_teacher", ["code31", "math31"]))
            pairs = {}
            for arm in fit.ARMS:
                if arm not in records:
                    continue
                pairs[arm] = {}
                for label, roles in controls:
                    draws = scores[arm][samples].mean(1) - np.maximum.reduce([scores[r][samples].mean(1) for r in roles])
                    statistic = {"delta_pp": 100 * (scores[arm].mean() - max(scores[r].mean() for r in roles)),
                                 "ci95_pp": (100 * np.quantile(draws, [.025, .975])).tolist()}
                    if len(roles) == 1:
                        strength = roles[0]
                        for name, a, b in (("gains", True, False), ("losses", False, True)):
                            statistic[name] = [l["id"] for l, r in zip(records[arm], records[strength], strict=True)
                                               if l[metric] == a and r[metric] == b]
                    pairs[arm][label] = statistic
            table[metric] = {"counts": total, "pairs": pairs}
        evidence[panel] = {"n": len(ids), **table}
    write_json(REPORT / "paired.json", {"pins": {str(p): sha(p) for p in refs}, "panels": evidence})
    print({panel: {k: v["counts"] for k, v in sets.items() if k != "n"} for panel, sets in evidence.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("freeze", "cold", "summarize", *PANELS))
    parser.add_argument("--role", choices=(*fit.ARMS, *CONTROLS), default=fit.ARMS[0])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.panel == "freeze":
        print(len(study.READ(Path(freeze()["fresh"]))), flush=True)
    elif args.panel == "cold":
        cold(args.role, args.gpu)
    elif args.panel == "summarize":
        summarize()
    else:
        evaluate(args.role, args.panel, args.gpu)
