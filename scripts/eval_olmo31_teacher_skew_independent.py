"""Freeze and evaluate the two teacher-skew weight maps on fresh math and code."""

import argparse
import ast
import fcntl
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import eval_code_channel_mbpp as mbpp
from scripts import eval_olmo31_gsm_train_blind128 as math
from scripts import eval_olmo31_two_row_apps_gate as code
from scripts import olmo31_teacher_skew_reciprocal as merge
from scripts.ifeval_run import sha, verify, write_json

REPORT = merge.REPORT / "independent"
LOCK = REPORT / "evaluation_protocol.json"
OUT = REPORT / "scores.json"
READ = merge.read
MODELS = (*merge.ROLES, *math.REQUIRED_BASELINES)
PRIOR_CODE = code.LOCK
UPSTREAM_CODE = Path("/tmp/dry_disutil_20261218/apps_intro_test_cb34737.parquet")
APPS_REVISION = "cb34737fdeb05ab0db1c6cc390e505e3c002cce1"
APPS_SHA256 = "ed8310e0eebdeb0f85e3152396110a90884d584dec03cf60e96741cb50602d63"
MATH_DIR, CODE_DIR = REPORT / "math", REPORT / "code"
MATH_RAW, CODE_RAW = merge.WORK / "independent_math", merge.WORK / "independent_code"


def code_history():
    references, ids = PRIOR_SOURCES()
    previous = READ(PRIOR_CODE)["cases"]
    references[PRIOR_CODE] = [row["question"] for row in previous]
    ids[PRIOR_CODE] = {int(row["source"]["source_id"]) for row in previous}
    return references, ids


PRIOR_SOURCES = code.selection.prior_sources


def available_apps_test():
    """Inventory the independently retrieved split without doing model inference."""
    verify(UPSTREAM_CODE, APPS_SHA256)
    snapshot = pq.read_table(UPSTREAM_CODE, columns=["input_output"])
    import json

    support = sum(isinstance(json.loads(r["input_output"]).get("fn_name"), str) for r in snapshot.to_pylist()
                  if r["input_output"])
    if support >= code.SIZE:
        raise ValueError("Publisher APPS callable test inventory no longer requires the MBPP alternative")
    return snapshot.num_rows, support


def mbpp_case(row, tokenizer, cap, context):
    author = code.selection.original
    if row["test_setup_code"].strip() or author.SECURITY.search(row["text"]):
        return None
    tests = list(dict.fromkeys(row["test_list"] + row["challenge_test_list"]))
    if not 3 <= len(tests) <= 6:
        return None
    try:
        tree = ast.parse(row["code"])
        assertions = [ast.parse(t) for t in tests]
    except (ValueError, SyntaxError):
        return None
    declared = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    calls = [{n.func.id for n in ast.walk(a) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
             for a in assertions]
    target = declared.intersection(*calls)
    if len(target) != 1:
        return None
    wrapped = author.reference_wrapper(row["code"], target.pop())
    if wrapped is None:
        return None
    header, completion = wrapped
    question = row["text"].strip()
    prompt = "\n".join("# " + line for line in question.splitlines()) + "\n\n" + header + "\n"
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    reference = prompt + completion
    if not 16 <= len(ids) <= 240 or len(ids) + cap > context or check(reference, tests) != "pass":
        return None
    number = int(row["task_id"])
    split = "test" if number <= 510 else "validation" if number <= 600 else "train"
    return {"id": f"mbpp-author-{split}-{number}", "question": question, "tests": tests,
            "prompt": prompt, "reference_sha256": author.digest(reference), "tests_sha256": author.serial_hash(tests),
            "input_ids": ids, "cap": cap, "source": {"dataset": "mbpp", "revision": mbpp.REVISION,
                                                   "split": split, "source_id": number}}


def test_cases():
    """Select unused MBPP author problems while preserving historical exclusions."""
    author = code.selection.original
    apps_rows, apps_callable = available_apps_test()
    verify(mbpp.CORPUS, mbpp.DATA_SHA256)
    subjects, ids = code_history()
    subjects.pop(author.MBPP, None)
    for path in (code.selection.PRIOR, code.selection.REPORT / "cohorts.json", code.history.LOCK):
        payload = READ(path)
        groups = payload["test"] if path == code.history.LOCK else payload
        rows = [r for group in groups.values() if isinstance(group, list) for r in group if "source" in r]
        ids[path] = {int(r["source"]["source_id"]) for r in rows}
        subjects[path] = [r["question"] for r in rows]
    old_ids = set().union(*ids.values())
    old_mbpp = set()
    mbpp_refs = set()
    id_format = re.compile(r'"mbpp-(?:author-(?:train|test|validation)-|test-|diag-)?(\d+)"', re.IGNORECASE)
    for directory in (Path("configs"), Path("reports/delta_geometry")):
        for path in sorted(directory.rglob("*.json")):
            if REPORT in path.parents or not any(word in path.stem for word in math.TAGS):
                continue
            text = path.read_text()
            recorded = set(map(int, id_format.findall(text)))
            if recorded:
                old_mbpp.update(recorded)
                mbpp_refs.add(path)
    records = author.jsonl(mbpp.CORPUS)
    old_prompts = [q for texts in subjects.values() for q in texts]
    old_prompts.extend(r["text"] for r in records if int(r["task_id"]) in old_mbpp)
    words = {a for q in old_prompts for a in author.aliases(q) if len(a) >= 5}
    shapes = {author.shape(w) for w in words}
    grams = set().union(*(author.grams(w) for w in words))
    pool = [r for r in records if 11 <= int(r["task_id"]) <= 974]
    if len(pool) != 964 or len({int(r["task_id"]) for r in pool}) != 964:
        raise ValueError("Unexpected official MBPP source IDs")
    selected = []
    def rank(row):
        return int(row["task_id"]) > 510, sha256(f"{code.SALT}/{row['task_id']}".encode()).digest()

    for item in sorted(pool, key=rank):
        if (int(item["task_id"]) in old_mbpp or
                any(author.equivalent_known(v, words, shapes, grams) for v in author.aliases(item["text"]))):
            continue
        selected.append(item)
    m = math.checked()
    canonical = Path(m["canonical_tokenizer"])
    tok = Tokenizer.from_file(str(canonical))
    original_protocol = READ(PRIOR_CODE)
    context, cap = original_protocol["context"], original_protocol["cap"]
    cases = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        for offset in range(0, len(selected), 24):
            batch = executor.map(lambda item: mbpp_case(item, tok, cap, context), selected[offset:offset + 24])
            for row in batch:
                if row is None:
                    continue
                seq = author.normalized(row["question"])
                if author.equivalent_known(seq, words, shapes, grams):
                    continue
                if set(row["input_ids"]) & set(original_protocol["stops"]):
                    continue
                cases.append(row)
                words.add(seq)
                shapes.add(author.shape(seq))
                grams.update(author.grams(seq))
                if len(cases) == code.SIZE:
                    break
            if len(cases) == code.SIZE:
                break
    if len(cases) != code.SIZE:
        raise ValueError(f"Only {len(cases)} publisher test problems satisfied the fixed requirements")
    paths = {UPSTREAM_CODE, mbpp.CORPUS, PRIOR_CODE, math.LOCK, canonical, Path(__file__),
             Path(code.__file__), Path(author.__file__), Path(code.history.__file__), Path(code.selection.__file__),
             Path(mbpp.__file__), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), *subjects, *mbpp_refs}
    return {
        "dataset": "Google MBPP author corpus, unused evaluation-only subjects", "revision": mbpp.REVISION,
        "dataset_sha256": mbpp.DATA_SHA256, "selection_salt": code.SALT,
        "number": len(cases), "cases": cases, "batch": original_protocol["batch"], "context": context,
        "stops": original_protocol["stops"], "cap": cap, "smoke_inputs": original_protocol["smoke_inputs"],
        "canonical_tokenizer": str(canonical), "excluded_apps_ids": sorted(old_ids),
        "excluded_mbpp_ids": sorted(old_mbpp),
        "apps_inventory": {"publisher_revision": APPS_REVISION, "source_rows": apps_rows,
                           "callable_rows_before_filtering": apps_callable},
        "blind_math_protocol_sha256": sha(math.LOCK), "checkpoints": list(MODELS),
        "scope": "The introductory APPS publisher test has too few callable tasks. The MBPP official test is "
                 "prioritized, followed by previously unused subjects from other author splits. Exclude known past "
                 "IDs, normalized titles, number templates and shared word fragments before selecting either group. "
                 "Preserve pure function execution and author assertions with a passing reference. "
                 "A teacher's access to publisher data during original training is unknown.",
        "sources": {str(f): sha(f) for f in sorted(paths)},
    }


def freeze():
    p = merge.checked()
    if LOCK.exists():
        return checked()
    math_plan, code_plan = math.freeze(), code.freeze()
    last = READ(PRIOR_CODE)
    previous = {int(r["source"]["source_id"]) for r in last["cases"]}
    if not previous.issubset(code_plan["excluded_apps_ids"]):
        raise ValueError("Prior independent APPS examples were not excluded")
    suite = {
        "mapping_protocol_sha256": sha(merge.LOCK),
        "sources": {str(x): sha(x) for x in (Path(__file__), math.LOCK, code.LOCK, PRIOR_CODE)},
        "roles": list(MODELS), "math": len(math_plan["cases"]), "code": len(code_plan["cases"]),
        "mathematics_scoring": "Correct exact final rational with real EOS. Include denominator-tested "
                               "raw correctness as a separate metric.",
        "program_scoring": "Author assertions for a callable function through the established isolated runner. "
                           "Keep recorded length stops distinct from real EOS.",
        "advancement": "Require a positive paired lower bound versus the strongest resampled full source "
                       "teacher. Further require positive point estimates versus fixed fusion and the reversed "
                       "control, and no drop in the program point estimate versus fixed fusion. "
                       "Original public full-scale and general tests would be separate requirements.",
        "construction_calibration_tokens": p["calibration_tokens"],
    }
    write_json(LOCK, suite)
    print("independent teacher-skew evaluation frozen", sha(LOCK), suite["math"], suite["code"], flush=True)
    return suite


def checked():
    p = READ(LOCK)
    verify(merge.LOCK, p["mapping_protocol_sha256"])
    for name, digest in p["sources"].items():
        verify(Path(name), digest)
    return p


def register():
    checked()
    math_register()
    code.register()


def math_register():
    math.checked()
    math.register([f"{role}={merge.REPORT / (role + '.json')}" for role in merge.ROLES])


def result_arrays(directory, raw, registry_path, registry_field, domain):
    protocol = directory / "protocol.json"
    plan, reg = READ(protocol), READ(registry_path)
    verify(protocol, reg["protocol_sha256"])
    ids = [r["id"] for r in plan["cases"]]
    if set(reg["models"]) != set(MODELS):
        raise ValueError("The checkpoint registry changed")
    arrays, hashes = {}, {}
    for role in MODELS:
        raw_file = raw / f"{role}.json"
        saved = READ(raw_file)
        verify(protocol, saved["protocol_sha256"])
        verify(registry_path, saved[registry_field])
        if saved["model"] != reg["models"][role] or saved["role"] != role:
            raise ValueError(f"Incorrect checkpoint for {role}")
        order = {r["id"]: r for r in saved["rows"]}
        if len(saved["rows"]) != len(ids) or set(order) != set(ids):
            raise ValueError(f"Incorrect case coverage for {role}")
        names = ("strict", "exact", "early_wrong") if domain == "math" else ("executed", "executed_eos")
        fns = ((lambda x: x["strict"], lambda x: x["exact"], lambda x: x["premature_wrong"])
               if domain == "math" else
               (lambda x: x["verdict"] == "pass", lambda x: x["verdict"] == "pass" and x["finish"] == "eos"))
        arrays[role] = {name: np.array([fn(order[i]) for i in ids], dtype=np.int8)
                        for name, fn in zip(names, fns, strict=True)}
        hashes[role] = sha(raw_file)
    return arrays, hashes, reg


def report():
    p = checked()
    a, h_math, reg_math = result_arrays(MATH_DIR, MATH_RAW, math.MODELS, "model_registry_sha256", "math")
    b, h_code, reg_code = result_arrays(CODE_DIR, CODE_RAW, code.REGISTRY, "registry_sha256", "code")
    if reg_math["models"] != reg_code["models"]:
        raise ValueError("The two domains used different checkpoints")
    rng = np.random.default_rng(2026121920)
    math_draw, code_draw = (rng.integers(n, size=(10000, n)) for n in (p["math"], p["code"]))
    point, samples, summaries = {}, {}, {}
    for r in MODELS:
        x, y = a[r]["strict"], b[r]["executed"]
        point[r] = (x.mean() + y.mean()) / 2
        samples[r] = (x[math_draw].mean(1) + y[code_draw].mean(1)) / 2
        summaries[r] = {key: int(value.sum()) for key, value in (a[r] | b[r]).items()}
        summaries[r]["joint_percent"] = 100 * float(point[r])
    teacher = max(point[r] for r in ("code31", "math31"))
    teacher_draw = np.maximum(samples["code31"], samples["math31"])
    primary = merge.ROLES[0]
    comparisons = {
        base: {"pp": float(100 * (point[primary] - base_point)),
               "paired95_pp": (100 * np.quantile(samples[primary] - pairing, (.025, .975))).tolist()}
        for base, base_point, pairing in (
            ("best_complete_teacher", teacher, teacher_draw),
            *((r, point[r], samples[r]) for r in ("fixed_masked", merge.ROLES[1])),
        )
    }
    passes = (comparisons["best_complete_teacher"]["paired95_pp"][0] > 0
              and all(comparisons[r]["pp"] > 0 for r in ("fixed_masked", merge.ROLES[1]))
              and summaries[primary]["executed"] >= summaries["fixed_masked"]["executed"])
    write_json(OUT, {
        "protocol_sha256": sha(LOCK), "math_registry_sha256": sha(math.MODELS),
        "code_registry_sha256": sha(code.REGISTRY), "native_math_sha256": h_math, "native_code_sha256": h_code,
        "math_n": p["math"], "code_n": p["code"], "summaries": summaries,
        "teacher_skew_comparisons": comparisons, "advance": passes,
    })
    print(summaries, comparisons, passes, flush=True)


def execute(stage, role, device):
    math_paths = {k: MATH_DIR / f for k, f in (("LOCK", "protocol.json"), ("MODELS", "checkpoints.json"), ("OUT", "scores.json"))}
    code_paths = {k: CODE_DIR / f for k, f in (("LOCK", "protocol.json"), ("REGISTRY", "checkpoints.json"), ("RESULT", "scores.json"))}
    with (patch.multiple(math, REPORT=MATH_DIR, WORK=MATH_RAW, SALT="drydistill/teacher-skew/math-independent-v1",
                         **math_paths),
          patch.multiple(code, REPORT=CODE_DIR, WORK=CODE_RAW, ROLES=MODELS, SIZE=96,
                         SALT="drydistill/teacher-skew/apps-independent-v1", **code_paths),
          patch.object(code, "frozen_cases", test_cases)):
        if stage == "freeze":
            freeze()
        elif stage == "register":
            register()
        elif stage == "register_math":
            math_register()
        elif stage == "report":
            report()
        elif stage == "math":
            math.checked()
            with Path(f"/tmp/dry_disutil_20261218/cuda{device}.lease").open("r+") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                math.run(role, f"cuda:{device}")
        else:
            checked()
            code.run([role], device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "register", "register_math", "math", "code", "report"))
    parser.add_argument("role", nargs="?", choices=MODELS)
    parser.add_argument("device", nargs="?", type=int)
    args = parser.parse_args()
    if args.stage in ("math", "code") and (args.role is None or args.device is None):
        parser.error("native evaluation needs a frozen role and device index")
    execute(args.stage, args.role, args.device)
