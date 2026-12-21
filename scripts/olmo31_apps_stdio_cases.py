"""Convert APPS standard-input tasks to an isolated string-to-string interface."""

import ast
from hashlib import sha256
import json

from drydistill.code_test import check

PURE_IMPORTS = {"bisect", "collections", "decimal", "fractions", "functools", "heapq", "itertools", "math",
                "operator", "random", "re", "statistics", "string", "typing"}
UNSAFE_NAMES = {"__builtins__", "__import__", "compile", "eval", "exec", "globals", "locals", "open", "stdout"}


def isolated_reference(source):
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(n.name not in PURE_IMPORTS for n in node.names):
            return None
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in PURE_IMPORTS):
            return None
        if isinstance(node, ast.Name) and node.id in UNSAFE_NAMES:
            return None
    return (
        "def solve(data):\n"
        "    source, lines, output = " + repr(source) + ", iter(data.splitlines()), []\n"
        "    def read():\n"
        "        return next(lines)\n"
        "    def write(*values, sep=' ', end='\\n'):\n"
        "        output.append(sep.join(map(str, values)) + end)\n"
        "    exec(source, {'__name__': '__main__', 'input': read, 'print': write})\n"
        "    return ''.join(output)\n"
    )


def case_from(record, tokenizer, author, salt):
    try:
        examples = json.loads(record["input_output"])
        solutions = json.loads(record["solutions"])
    except (TypeError, ValueError):
        return None
    if not isinstance(examples, dict) or examples.get("fn_name") or not isinstance(solutions, list):
        return None
    question = author.cleaned(record["question"])
    if len(author.normalized(question)) < 12 or author.UNRESOLVED.search(question):
        return None
    prompt = "\n".join("# " + s for s in question.splitlines())
    prompt += "\n# Return the required standard output as a string for the full standard input data.\n\ndef solve(data):\n"
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not 16 <= len(ids) <= 280:
        return None
    inputs, outputs = examples.get("inputs", []), examples.get("outputs", [])
    if len(inputs) != len(outputs):
        return None
    tests, seen = [], set()
    for i, (argument, answer) in enumerate(zip(inputs, outputs, strict=True)):
        if isinstance(answer, list) and len(answer) == 1:
            answer = answer[0]
        if not isinstance(argument, str) or not isinstance(answer, str) or argument in seen:
            continue
        if not (1 <= len(argument) <= 4096 and 1 <= len(answer) <= 4096) or not answer.split():
            continue
        tests.append((i, f"out = solve({argument!r})\nassert isinstance(out, str) and out.split() == {answer.split()!r}"))
        seen.add(argument)
    tests.sort(key=lambda item: sha256(f"{salt}/{record['id']}/{item[0]}".encode()).digest())
    tests = tests[:6]
    if len(tests) < 3:
        return None
    checks = [test for _, test in tests]
    options = sorted((len(source), i, source) for i, source in enumerate(solutions)
                     if isinstance(source, str) and 14 <= len(source) <= 2200)[:20]
    for _, version, source in options:
        wrapper = isolated_reference(source)
        if wrapper is None or check(wrapper, checks) != "pass":
            continue
        return {"id": f"apps-train-{int(record['id']):05d}", "question": question, "prompt": prompt,
                "input_ids": ids, "tests": checks, "source": {"source_id": int(record["id"]),
                "difficulty": record["difficulty"], "problem_url": record["url"], "interface": "stdin_as_string",
                "upstream_solution_index": version, "upstream_solution_sha256": sha256(source.encode()).hexdigest(),
                "official_test_indices_zero_based": [i for i, _ in tests]}}
    return None
