"""Freeze an independent closed-program efficiency check for the readout projection."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from scripts import eval_olmo3_cross_shape_public_mbpp as public
from scripts import eval_olmo31_teacher_skew_independent as official_apps
from scripts import olmo31_apps_stdio_cases as stdio
from scripts import olmo3_parent_projection as projection
from scripts.ifeval_run import sha, verify, write_json


prior, source = public.prior, public.source
REPORT = projection.REPORT / "unused_author_programs"
WORK = projection.WORK / REPORT.name
LOCK, CASES, REGISTRY, RESULT = REPORT / "protocol.json", WORK / "cases.json", REPORT / "checkpoint.json", REPORT / "paired.json"
GPU, SIZE, CAP, SEED = 1, 17, 768, 202612200601
MBPP_COUNT = 8
CONTROLS = (prior.PARENT, projection.WARM)


def history(corpus):
    blocked, known, pins = public.previous_texts_and_ids(corpus)
    # The earlier helper excludes its own report subtree. Include all of its already seen protocols here.
    paths = {path for pattern in ("*protocol.json", "*plan.json", "*registration.json")
             for path in public.CROSS.rglob(pattern) if REPORT not in path.parents}
    for path in sorted(paths):
        raw = path.read_text()
        ids = {int(value) for value in source.ITEM.findall(raw)}
        aliases = {alias for text in source.apps.query_strings(prior.READ(path)) for alias in source.aliases(text)}
        if ids or aliases:
            pins[str(path)] = sha(path)
            blocked.update(ids)
            known.update(aliases)
    for row in corpus:
        if row["task_id"] in blocked:
            known.update(source.aliases(row["text"]))
    return blocked, known, pins


def append_apps(picked, tokenizer, known, shapes, grams, rejects):
    verify(official_apps.UPSTREAM_CODE, official_apps.APPS_SHA256)
    items = pq.read_table(official_apps.UPSTREAM_CODE).to_pylist()
    if len(items) != 1000 or len({row["problem_id"] for row in items}) != len(items):
        raise ValueError("Unexpected APPS official introductory test snapshot")
    aliases_by_file, ids_by_file = official_apps.code_history()
    related_files = {path for path in aliases_by_file if path.is_file() and path.is_relative_to(Path("reports"))}
    registered = set().union(*ids_by_file.values())
    registered.update(int(number) for path in related_files for number in re.findall(
        r'\bapps[-_/ ](?:author[-_/ ])?test[-_/ ](\d{1,5})\b', path.read_text(), re.I))
    for path in related_files:
        known.update(alias for prompt in aliases_by_file[path] for alias in source.aliases(prompt))
    shapes.update(source.apps.shape(alias) for alias in known)
    for alias in known:
        grams.update(source.apps.grams(alias))
    url_key = official_apps.code.selection.url_key
    blocked_urls = {url_key(q["url"]) for q in items if q["problem_id"] in registered}
    salt = f"parent-projection-stdio/{SEED}"
    items.sort(key=lambda row: sha256(f"{salt}/{row['problem_id']}".encode()).digest())
    # The reused reference preparer owns a 280-token pure running-interface limit. Keep that limit intact.
    for item in items:
        problem_id = item["problem_id"]
        aliases = source.aliases(item["question"])
        url = url_key(item["url"])
        if (item["difficulty"] != "introductory" or problem_id in registered or url in blocked_urls or
                source.apps.SECURITY.search(item["question"]) or
                any(source.apps.equivalent_known(a, known, shapes, grams) for a in aliases)):
            rejects["apps_project_overlap_or_scope"] += 1
            continue
        task = stdio.case_from(item | {"id": problem_id}, tokenizer, source.apps, salt)
        if task is None:
            rejects["apps_reference_or_length"] += 1
            continue
        question = task["question"] + ("\n\nReturn the complete standard output as a string. The `data` argument "
                                       "contains the complete standard input. Do not read or print in the function.")
        row = task | {"id": f"apps-author-test-{problem_id}", "author_split": "APPS introductory test",
                      "question": question, "function": "solve", "heading": "def solve(data):", "tests_n": len(task["tests"])}
        prompt = prior.OLD.prior.code_prompt(row)
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(ids) > 384:
            rejects["apps_closed_prompt_length"] += 1
            continue
        picked.append(row | {"prompt": prompt, "input_ids": ids})
        known.update(aliases)
        shapes.update(source.apps.shape(a) for a in aliases)
        for alias in aliases:
            grams.update(source.apps.grams(alias))
        blocked_urls.add(url)
        if len(picked) == SIZE:
            break


def freeze():
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(CASES, plan["cases_sha256"])
        return plan
    verify(source.mbpp.CORPUS, source.mbpp.DATA_SHA256)
    previous = prior.freeze()
    controls = {prior.PARENT: previous["models"][prior.PARENT], projection.WARM: prior.READ(projection.WARM_MODEL)}
    tokenizers = [Path(model["path"]) / "tokenizer.json" for model in controls.values()]
    if len({sha(path) for path in tokenizers}) != 1:
        raise ValueError("The two physical controls must use the same tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizers[0]))
    corpus = source.apps.jsonl(source.mbpp.CORPUS)
    pool = [row for row in corpus if 511 <= row["task_id"] <= 974]
    if len({row["task_id"] for row in pool}) != 464 or len(pool) != 464:
        raise ValueError("Unexpected original MBPP validation and train source")
    blocked, known, historical_pins = history(corpus)
    shapes = {source.apps.shape(alias) for alias in known}
    grams = set().union(*(source.apps.grams(alias) for alias in known))
    picked, rejects = [], Counter()
    pool.sort(key=lambda row: (row["task_id"] > 600,
                              sha256(f"parent-projection-closed-mbpp/{SEED}/{row['task_id']}".encode()).digest()))
    for item in pool:
        aliases = source.aliases(item["text"])
        if item["task_id"] in blocked or any(source.apps.equivalent_known(a, known, shapes, grams) for a in aliases):
            rejects["project_overlap"] += 1
            continue
        row, reason = source.author_case(item)
        if row is None:
            rejects[reason] += 1
            continue
        inputs = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        if len(inputs) > 192:
            rejects["prompt_length"] += 1
            continue
        split = "validation" if item["task_id"] <= 600 else "train"
        picked.append(row | {"id": f"mbpp-author-{split}-{item['task_id']}", "author_split": split, "input_ids": inputs})
        known.update(aliases)
        shapes.update(source.apps.shape(a) for a in aliases)
        for a in aliases:
            grams.update(source.apps.grams(a))
        if len(picked) == MBPP_COUNT:
            break
    if len(picked) != MBPP_COUNT:
        raise ValueError(f"Only {len(picked)} unused MBPP cases met the project exclusion and author-reference rules")
    append_apps(picked, tokenizer, known, shapes, grams, rejects)
    if len(picked) != SIZE:
        raise ValueError(f"Only {len(picked)} mixed author cases met the project exclusion and author-reference rules")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    source.fixed.reserved.write_private(CASES, picked)
    inputs = (Path(__file__), Path(projection.__file__), Path(public.__file__), Path(source.__file__),
              projection.LOCK, projection.WARM_MODEL, prior.LOCK, source.mbpp.CORPUS, official_apps.UPSTREAM_CODE,
              Path(official_apps.__file__), Path(stdio.__file__), *tokenizers,
              Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"))
    fillers = []
    for i in range((-SIZE) % 4):
        name = f"return_layout_constant_{i}"
        row = {"id": f"filler-{i}", "question": f"Return the integer {i} without arguments.",
               "function": name, "heading": f"def {name}():", "tests": [f"assert {name}() == {i}"]}
        prompt = prior.OLD.prior.code_prompt(row)
        fillers.append(row | {"prompt": prompt, "input_ids": tokenizer.encode(prompt, add_special_tokens=False).ids})
    protocol = {"pins": {str(path): sha(path) for path in inputs}, "exclusion_source_pins": historical_pins,
                "cases_sha256": sha(CASES), "cases": [q["id"] for q in picked], "gpu": GPU, "shapes": [4, 1],
                "models": controls, "cap": CAP, "stops": previous["stops"], "parameters": public.PARAMETERS,
                "rejected_before_panel_full": dict(rejects), "seed": SEED,
                "source_revision": {"MBPP": source.mbpp.REVISION, "APPS": official_apps.APPS_REVISION},
                "mbpp_author_split_ids": [511, 974],
                "source_cases_by_split": dict(Counter(q["author_split"] for q in picked)),
                "source_assertions": sum(q["tests_n"] for q in picked), "filler_rows": fillers,
                "scope": "Unused MBPP validation/train plus APPS introductory test using a string-in/string-out wrapper. "
                         "The mixed source inventory was exhausted before model scoring. Exclude B4 filler rows from "
                         "correctness and delivered output scoring. Deduplicate exact prompt, "
                         "numeric template and two 8-word phrases. Validate author assertions with reference code. The "
                         "sole candidate was chosen on the sealed archive and eligible before opening these scores."}
    write_json(LOCK, protocol)
    return protocol


def register(plan):
    pins = (projection.FIT, projection.RELOAD, projection.FREE)
    fit, loaded, generated = map(prior.pinned, pins)
    if (not fit["published"] or not loaded["reload_pass"] or loaded["positions"] != 4187 or
            not generated["ready_for_public"] or any(generated[b]["missed_required"] for b in ("B1", "B4"))):
        raise ValueError("The independent archive gate has not passed")
    verify(projection.MODEL, fit["pins"][str(projection.MODEL)])
    result = public.register_joint(plan, projection.MODEL)
    extra = {str(path): sha(path) for path in pins}
    if not extra.items() <= result["pins"].items():
        if any(public.raw_paths(public.JOINT_ROLE, batch)[1].exists() for batch in plan["shapes"]):
            raise ValueError("Candidate admission changed after scoring began")
        result["pins"].update(extra)
        write_json(REGISTRY, result)
    return result["model"]


def summarize(plan, no_candidate):
    public.summarize(plan, no_candidate)
    result = prior.pinned(RESULT)
    comparisons = {}
    groups = np.random.default_rng(SEED).integers(0, SIZE, size=(20_000, SIZE))
    roles = tuple(result["results"])
    for shape in plan["shapes"]:
        rows = {role: prior.READ(public.raw_paths(role, shape)[0])["rows"] for role in roles}
        lengths = {r: np.asarray([len(q["tokens"]) + (q["terminal"] is not None) for q in tasks])
                   for r, tasks in rows.items()}
        for index, after in enumerate(roles):
            for before in roles[:index]:
                delta = lengths[after] - lengths[before]
                relative = delta[groups].sum(axis=1) / lengths[before][groups].sum(axis=1)
                comparisons[f"{after}_vs_{before}_B{shape}"] = {
                    "relative_token_delta_pct": float(100 * delta.sum() / lengths[before].sum()),
                    "relative_ci95_pct": (100 * np.quantile(relative, (.025, .975))).tolist(),
                    "shorter_same_strict": sum(m["strict"] == n["strict"] and d < 0
                                               for m, n, d in zip(rows[after], rows[before], delta, strict=True)),
                    "full_trajectory_matches": sum(m["tokens"] == n["tokens"] and m["terminal"] == n["terminal"]
                                                   for m, n in zip(rows[after], rows[before], strict=True))}
    result["paired_delivery"] = comparisons
    write_json(RESULT, result)


def score(plan, roles):
    original = prior.OLD.generate

    def padded(net, tokenizer, prompts, settings):
        if settings["batch"] != 4 or not plan["filler_rows"]:
            return original(net, tokenizer, prompts, settings)
        all_prompts = prompts + plan["filler_rows"]
        if len(all_prompts) % 4:
            raise ValueError("The final B4 call must have four physical lanes")
        rows = original(net, tokenizer, all_prompts, settings)
        return rows[:len(prompts)]

    with patch.object(prior.OLD, "generate", padded):
        public.score(plan, roles)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "controls", "candidate", "compare"))
    cli.add_argument("--no-candidate", action="store_true")
    args = cli.parse_args()
    plan = freeze()
    with patch.multiple(public, REPORT=REPORT, WORK=WORK, LOCK=LOCK, CASES=CASES, JOINT=REGISTRY, COUNTS=RESULT,
                        SIZE=SIZE, GPU=GPU, SEED=SEED, CONTROLS=CONTROLS):
        if args.stage == "controls":
            score(plan, plan["models"])
        elif args.stage == "candidate":
            score(plan, {public.JOINT_ROLE: register(plan)})
        elif args.stage == "compare":
            summarize(plan, args.no_candidate)
        else:
            print(f"Frozen {SIZE} disjoint cases with {plan['source_assertions']} original assertions", flush=True)


if __name__ == "__main__":
    main()
