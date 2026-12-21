"""Freeze two fresh, executable APPS function-completion cohorts from the author endpoint."""

import argparse
import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts.ifeval_run import sha, verify, write_json

REPORT = Path(
    "reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/boundary_rounding/protected_qk/output_swap/branch_supervision"
)
SRC = Path("/tmp/dry_disutil_20261218/apps_branch_train_21e74dd.jsonl")
REV = "21e74ddf8de1a21436da12e3e653065c5213e9d1"
SOURCE_SHA = "45e82ef22ed8e7c0c04d881a21b923e9dd233157896b0b8d5b3493e887499cae"
URL = f"https://huggingface.co/datasets/codeparrot/apps/resolve/{REV}/train.jsonl"
TOKENIZER = Path("data/models/olmo-code31/tokenizer.json")
HUMAN = Path("data/diagnostics/humaneval.jsonl")
MBPP = Path("data/diagnostics/mbpp_author_full.jsonl")
LBPP = Path("data/diagnostics/lbpp_python_054f32b.parquet")
SALT = "drydistill/olmo31-branch-supervision-apps-train-v1"
FIT, BLIND = 96, 48
QUESTIONS = {"question", "problem", "prompt", "instruction", "text"}
PURE_IMPORTS = {
    "array",
    "bisect",
    "calendar",
    "cmath",
    "collections",
    "copy",
    "datetime",
    "decimal",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "operator",
    "re",
    "statistics",
    "string",
    "typing",
    "unicodedata",
}
BLOCK_CALLS = {"eval", "exec", "compile", "open", "input", "__import__", "breakpoint"}
SECURITY = re.compile(
    r"\b(?:exploit|malware|ransomware|shellcode|phishing|cryptanalysis|cryptographic|encryption|"
    r"decryption|cipher|AES|SHA1|SHA256|password|brute[ -]force authentication)\b",
    re.IGNORECASE,
)
EXAMPLE = re.compile(
    r"(?im)^\s*(?:[>#* ]+)?(?:for example|example(?:s|\s*\d+)?|sample\s*(?:input|output|test)|"
    r"test cases?)(?:\s*\d+)?\s*(?:[:.]|$)|```|\bfor example\s*:"
)
UNRESOLVED = re.compile(
    r"\b(?:see (?:the )?(?:examples?|below)|shown below|as follows)\s*[.!:]?\s*$", re.IGNORECASE
)
ID_PAT = re.compile(r"\bapps[-_/ ](?:author[-_/ ])?(?:train[-_/ ])?(\d{1,5})\b", re.IGNORECASE)


def jsonl(path):
    with path.open() as fd:
        return [json.loads(line) for line in fd if line.strip()]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def serial_hash(obj):
    return digest(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def normalized(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def shape(words):
    return tuple("<number>" if x.isdecimal() else x for x in words)


def grams(words):
    return {words[i : i + 8] for i in range(max(0, len(words) - 7))}


def cleaned(question):
    whole = unicodedata.normalize("NFKC", question).replace("\r\n", "\n").strip()
    prefix = EXAMPLE.split(whole, maxsplit=1)[0].strip()
    return prefix.rstrip("#* ").strip()


def query_strings(value):
    if isinstance(value, dict):
        for key, obj in value.items():
            if key in QUESTIONS and isinstance(obj, str):
                yield obj
            elif isinstance(obj, (dict, list)):
                yield from query_strings(obj)
    elif isinstance(value, list):
        for obj in value:
            yield from query_strings(obj)


def aliases(question):
    yield normalized(question)
    yield normalized(cleaned(question))
    if "\n\ndef " in question:
        yield normalized(question.split("\n\ndef ", 1)[0])
    for x in re.findall(r'"""(.*?)"""|\x27\x27\x27(.*?)\x27\x27\x27', question, flags=re.DOTALL):
        yield normalized(x[0] or x[1])


def history():
    files = {
        HUMAN: [r["question"] for r in jsonl(HUMAN)],
        MBPP: [r["text"] for r in jsonl(MBPP)],
        LBPP: [r["instruction"] for r in pq.read_table(LBPP, columns=["instruction"]).to_pylist()],
    }
    blocked_ids = set()
    for directory in (Path("configs"), Path("reports/delta_geometry")):
        for f in sorted(directory.rglob("*.json")):
            if REPORT in f.parents:
                continue
            raw = f.read_text()
            local_ids = {int(v) for v in ID_PAT.findall(raw)}
            texts = list(query_strings(json.loads(raw)))
            if texts or local_ids:
                files[f] = texts
                blocked_ids.update(local_ids)
    exact = {s for records in files.values() for q in records for s in aliases(q) if len(s) >= 5}
    history_grams = set().union(*(grams(s) for s in exact))
    return files, exact, {shape(s) for s in exact}, history_grams, blocked_ids


def equivalent_known(real, exact, shapes, old_grams):
    return real in exact or shape(real) in shapes or len(grams(real) & old_grams) >= 2


def canonical_signature(arguments):
    for a in (
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        arguments.vararg,
        arguments.kwarg,
    ):
        if a is not None:
            a.annotation = None
    return ast.unparse(arguments)


def supported(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            alias.name.split(".")[0] not in PURE_IMPORTS for alias in node.names
        ):
            return False
        if isinstance(node, ast.ImportFrom) and (
            node.level or (node.module or "").split(".")[0] not in PURE_IMPORTS
        ):
            return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCK_CALLS:
            return False
    return True


def reference_wrapper(text, name):
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    if not supported(tree):
        return None
    direct = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if direct:
        entry = direct[-1]
        safe = (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)
        if any(
            not isinstance(n, safe) and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
            for n in tree.body
        ):
            return None
        support = [n for n in tree.body if n is not entry and isinstance(n, safe)]
    else:
        cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Solution"), None)
        if cls is None:
            return None
        entry = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
        if entry is None or not entry.args.args or entry.args.args[0].arg != "self":
            return None
        if any(isinstance(n, ast.Name) and n.id == "self" for n in ast.walk(entry)):
            return None
        entry.args.args.pop(0)
        safe = (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)
        if any(
            n is not cls
            and not isinstance(n, safe)
            and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
            for n in tree.body
        ):
            return None
        support = [n for n in tree.body if isinstance(n, safe)]
    if entry.decorator_list or any(isinstance(x, (ast.Global, ast.Nonlocal)) for x in ast.walk(entry)):
        return None
    if (
        entry.body
        and isinstance(entry.body[0], ast.Expr)
        and isinstance(entry.body[0].value, ast.Constant)
        and isinstance(entry.body[0].value.value, str)
    ):
        entry.body = entry.body[1:]
    entry.returns = None
    signature = canonical_signature(entry.args)
    entry.body = support + entry.body
    header, _, continuation = ast.unparse(entry).partition("\n")
    if header != f"def {name}({signature}):" or not continuation:
        return None
    return header, continuation + "\n"


def literal(obj):
    if obj is None or type(obj) in (int, bool, str):
        return len(repr(obj)) <= 800
    return isinstance(obj, list) and len(obj) <= 128 and all(literal(x) for x in obj)


def hidden_tests(item, name, tests):
    output = []
    inputs_seen = set()
    raw_question = re.sub(r"\s+", "", item["question"]).replace('"', "'")
    for i, (a, b) in enumerate(zip(tests["inputs"], tests["outputs"], strict=True)):
        if i < 2 or not isinstance(a, list) or not all(literal(x) for x in a) or not literal(b):
            continue
        call = f"{name}({', '.join(repr(x) for x in a)})"
        if call in inputs_seen or len(call) + len(repr(b)) > 1000 or re.sub(r"\s+", "", call) in raw_question:
            continue
        # Preserve the author harness's top-level tuple normalization and singleton alternative.
        permitted = (b, b[0]) if isinstance(b, list) and b else (b,)
        if isinstance(b, list) and len(b) > 1:
            permitted = (b,)
        test = f"actual = {call}\nif isinstance(actual, tuple): actual = list(actual)\nassert actual in {permitted!r}"
        output.append((i, test))
        inputs_seen.add(call)
    output.sort(key=lambda v: digest(f"{SALT}/hidden/{item['id']}/{v[0]}"))
    return output[:6]


def case_from(item, tok):
    try:
        io = json.loads(item["input_output"])
        solutions = json.loads(item["solutions"])
    except (TypeError, ValueError):
        return None, "malformed_author_record"
    name = io.get("fn_name")
    if not isinstance(name, str) or not name.isidentifier() or name.startswith("__"):
        return None, "non_function_task"
    q = cleaned(item["question"])
    if (
        len(normalized(q)) < 9
        or UNRESOLVED.search(q)
        or len(tok.encode(q, add_special_tokens=False).ids) > 208
    ):
        return None, "prompt_length_or_needs_examples"
    if not all(k in io for k in ("inputs", "outputs")) or len(io["inputs"]) != len(io["outputs"]):
        return None, "malformed_author_tests"
    selection = hidden_tests(item, name, io)
    if len(selection) < 3:
        return None, "insufficient_hidden_official_tests"
    tests = [v for _, v in selection]
    cands = sorted((i, s) for i, s in enumerate(solutions) if isinstance(s, str) and 20 <= len(s) <= 1900)
    cands = sorted(cands, key=lambda row: (len(row[1]), row[0]))[:12]
    for index, upstream in cands:
        ref = reference_wrapper(upstream, name)
        if ref is None:
            continue
        header, body = ref
        prompt = "\n".join("# " + line for line in q.splitlines()) + "\n\n" + header + "\n"
        source = prompt + body
        pl = len(tok.encode(prompt, add_special_tokens=False).ids)
        tl = len(tok.encode(body, add_special_tokens=False).ids)
        if not 16 <= pl <= 240 or not 8 <= tl <= 192:
            continue
        if check(source, tests) != "pass":
            continue
        return {
            "id": f"apps-train-{int(item['id']):05d}",
            "question": q,
            "prompt": prompt,
            "tests": tests,
            "reference": source,
            "reference_completion": body,
            "prompt_sha256": digest(prompt),
            "reference_sha256": digest(source),
            "tests_sha256": serial_hash(tests),
            "prompt_tokens": pl,
            "reference_completion_tokens": tl,
            "source": {
                "dataset": "codeparrot/apps",
                "revision": REV,
                "split": "train",
                "source_id": int(item["id"]),
                "difficulty": item["difficulty"],
                "problem_url": item["url"],
                "upstream_solution_index": index,
                "upstream_solution_sha256": digest(upstream),
                "official_test_indices_zero_based": [i for i, _ in selection],
            },
        }, None
    return None, "no_short_reference_passes_hidden_tests"


def run():
    verify(SRC, SOURCE_SHA)
    REPORT.mkdir(parents=True, exist_ok=True)
    final = REPORT / "cohorts.json"
    if final.exists():
        raise FileExistsError(final)
    files, exact, shapes, old_grams, seen_ids = history()
    tok = Tokenizer.from_file(str(TOKENIZER))
    all_rows = jsonl(SRC)
    if len(all_rows) != 5000 or len({int(r["id"]) for r in all_rows}) != 5000:
        raise ValueError("Unexpected official APPS training snapshot inventory")
    prelim = []
    reasons = Counter()
    for row in sorted(all_rows, key=lambda r: digest(f"{SALT}/candidate/{r['id']}")):
        if row["difficulty"] != "introductory":
            reasons["other_difficulty"] += 1
        elif int(row["id"]) in seen_ids or any(
            equivalent_known(x, exact, shapes, old_grams) for x in aliases(row["question"])
        ):
            reasons["prior_id_or_full_or_ngram_overlap"] += 1
        elif SECURITY.search(row["question"]):
            reasons["non_benign_problem_domain"] += 1
        else:
            prelim.append(row)
    eligible = []
    selected_shapes = set()
    selected_exact = set()
    selected_grams = set()
    seen_url = set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for begin in range(0, len(prelim), 48):
            surveyed = prelim[begin : begin + 48]
            batch = pool.map(lambda row: case_from(row, tok), surveyed)
            for case, reason in batch:
                if case is None:
                    reasons[reason] += 1
                    continue
                real = normalized(case["question"])
                url = urlsplit(case["source"]["problem_url"])
                mark = (url.netloc.casefold().removeprefix("www."), url.path.rstrip("/").casefold())
                if mark in seen_url or equivalent_known(
                    real, selected_exact, selected_shapes, selected_grams
                ):
                    reasons["within_cohort_problem_overlap"] += 1
                    continue
                selected_exact.add(real)
                selected_shapes.add(shape(real))
                selected_grams.update(grams(real))
                seen_url.add(mark)
                eligible.append(case)
                if len(eligible) == FIT + BLIND:
                    break
            if len(eligible) == FIT + BLIND:
                break
            print("APPS source rows audited", begin + len(surveyed), "eligible", len(eligible), flush=True)
    if len(eligible) != FIT + BLIND:
        raise ValueError(f"Only {len(eligible)} safely runnable, disjoint short functions: {reasons}")
    chosen = sorted(eligible, key=lambda r: digest(f"{SALT}/split/{r['id']}"))
    assert len({c["id"] for c in chosen}) == FIT + BLIND
    source_files = (
        Path(__file__),
        SRC,
        TOKENIZER,
        Path("src/drydistill/code_test.py"),
        Path("src/drydistill/_isolated_python.py"),
        *files,
    )
    receipt = {
        "dataset": {
            "provider": "official APPS author-linked mirror",
            "revision": REV,
            "split": "train",
            "url": URL,
            "sha256": SOURCE_SHA,
            "upstream_rows": len(all_rows),
        },
        "seed": SALT,
        "fit_count": FIT,
        "blind_count": BLIND,
        "scope": "Project-blind held-out partition within official APPS training, not APPS official test. No model "
        "generation, correctness, or scores used to select. Public exposure to pretrained models is unknown.",
        "dedup": "All official HumanEval local topics, full MBPP, known Python LBPP, and historical config/report questions. "
        "Veto source ID; exact whole normalized or number-masked question; shared >=2 normalized contiguous 8-grams. "
        "Within the set also veto canonical problem URL. Prompts cut examples. Drop first two official tests and any literal "
        "function call already visible in original question. Restore authentic exact I/O via local isolated Python assertions.",
        "reference": "Select short author source from first twelve shortest upstream implementations that survive supported AST "
        "normalization. Use normalized plain Python function with per-function support; all 3–6 selected original test "
        "inputs execute against original expected outputs, preserving outer tuple and singleton alternatives. "
        "Only pure literal inputs/outputs, no stateful candidate or side-effect tests. All references must pass.",
        "early_screened_counts": dict(reasons),
        "historical_files_with_prompts_or_apps_ids": len(files),
        "historical_normalized_prompts": len(exact),
        "historical_source_ids": sorted(seen_ids),
        "files": {str(f): sha(f) for f in sorted(set(source_files))},
    }
    data = {"schema_version": 1, "fit": chosen[:FIT], "blind": chosen[FIT:]}
    write_json(final, data)
    receipt["cohorts_sha256"] = sha(final)
    write_json(REPORT / "dataset_receipt.json", receipt)
    print("sealed fit/blind", FIT, BLIND, sha(final), flush=True)


def verify_all():
    p = REPORT / "cohorts.json"
    outer = json.loads(p.read_text())
    r = json.loads((REPORT / "dataset_receipt.json").read_text())
    verify(p, r["cohorts_sha256"])
    if (len(outer["fit"]), len(outer["blind"])) != (FIT, BLIND):
        raise ValueError("Frozen split counts changed")
    cases = outer["fit"] + outer["blind"]
    if len({x["id"] for x in cases}) != FIT + BLIND:
        raise ValueError("Overlap between fit and blind IDs")

    def audit(c):
        if (
            c["reference"] != c["prompt"] + c["reference_completion"]
            or c["prompt_sha256"] != digest(c["prompt"])
            or c["tests_sha256"] != serial_hash(c["tests"])
            or c["reference_sha256"] != digest(c["reference"])
            or any(test in c["prompt"] for test in c["tests"])
        ):
            raise ValueError(c["id"])
        return c["id"], check(c["reference"], c["tests"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = dict(pool.map(audit, cases))
    if set(statuses.values()) != {"pass"}:
        raise ValueError({k: v for k, v in statuses.items() if v != "pass"})
    write_json(
        REPORT / "reference_replay.json",
        {
            "cohorts_sha256": sha(p),
            "reference_verdicts": statuses,
            "assertion_count": sum(len(x["tests"]) for x in cases),
        },
    )
    print("all exact hidden-test references execute", len(statuses), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("assemble", "verify"))
    args = parser.parse_args()
    (run if args.stage == "assemble" else verify_all)()
