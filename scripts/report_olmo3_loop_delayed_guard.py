"""Isolate the concrete guard retaining two prompt semantics after one shared loop action."""

import ast
import re
from pathlib import Path

from tokenizers import Tokenizer

from scripts import audit_olmo3_forward_loop_stress as stress
from scripts.ifeval_run import sha, write_json


prior, paired, panel = stress.prior, stress.paired, stress.panel
OUTCOME = paired.REPORT / "delayed_guard_assertions.json"
FENCE = chr(96) * 3


def code_block(tokens, tokenizer):
    generated = tokenizer.decode(tokens[:-1], skip_special_tokens=False)
    fields = re.findall(FENCE + r"python\s*([\s\S]*?)" + FENCE, generated, flags=re.IGNORECASE)
    source, = fields
    return source


def replace_guard(source, mode):
    tree = ast.parse(source)
    expected, substitute = (ast.Eq, ast.GtE) if mode == "ordered" else (ast.Lt, ast.NotEq)
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            continue
        test = node.test
        if ast.unparse(test.left) != "i" or len(test.ops) != 1 or not isinstance(test.ops[0], expected):
            continue
        if [ast.unparse(a) for a in test.comparators] == ["j"]:
            matches.append(test)
    guard, = matches
    old = ast.unparse(guard)
    guard.ops = [substitute()]
    return old, ast.unparse(guard), ast.unparse(tree)


def run():
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    config = prior.pinned(paired.LOCK)
    normal = prior.pinned(paired.OUTCOME)["results"]
    opposite = prior.pinned(stress.OUTCOME)["records"]
    plan = panel.freeze()
    token_path = Path(plan["models"][panel.BASE]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(token_path))
    book = {r["id"]: r for r in prior.READ(paired.development.audited.CORRECTED)}
    cases = {mode: book[config[mode]] for mode in ("ordered", "forward")}
    scorer = panel.runner.source.panel.program_score
    results = {}
    for shape, terms in normal.items():
        sources = {"ordered": terms["evidence"]["ordered"]["arm"], "forward": opposite[shape]["single_action"]}
        results[shape] = {}
        for mode, arm in sources.items():
            if not arm["strict"] or len(arm["forced_steps"]) != 1:
                raise ValueError("Expected both outcomes to execute correctly after the same single action")
            other = "forward" if mode == "ordered" else "ordered"
            source = code_block(arm["tokens"], tokenizer)
            old, new, exchanged = replace_guard(source, mode)
            scores = {}
            for tag, text in (("generated", source), ("exchanged_guard", exchanged)):
                scores[tag] = {name: scorer(case, f"{FENCE}python\n{text}\n{FENCE}")[0]
                               for name, case in cases.items()}
            if scores != {"generated": {mode: True, other: False},
                          "exchanged_guard": {mode: False, other: True}}:
                raise ValueError("Changing the single loop guard did not exchange the two execution behaviors")
            results[shape][mode] = {"generated_guard": old, "exchanged_guard": new, "scores": scores}
    files = (Path(__file__), paired.LOCK, paired.OUTCOME, stress.OUTCOME,
             paired.development.audited.CORRECTED, token_path)
    answer = {"pins": {str(p): sha(p) for p in files}, "results": results,
              "scope": "Cross-score both previously observed same-action continuations with real executable "
                       "assertions, then substitute one AST guard per program and re-score. This is a static "
                       "causal check of the observed program behavior, not a new decoder intervention."}
    write_json(OUTCOME, answer)
    print(results, flush=True)
    return answer


if __name__ == "__main__":
    run()
