"""Execute local semantic edits on the already revealed direction-family programs."""

import ast
from pathlib import Path
import re

from tokenizers import Tokenizer

from scripts import eval_olmo3_paired_loop_generalization as panel
from scripts import eval_olmo3_orientation_teacher_b4 as teachers
from scripts.ifeval_run import sha, verify, write_json


REPORT = panel.REPORT / "revealed_failure_semantics"
OUTCOME = REPORT / "outcome.json"
FENCE = re.compile(r"(```(?:python)?\s*\n)(.*?)(\n```)", re.DOTALL)


def residue_edits(text):
    """Locate raw marker comparisons against a modulo expression in complete Python."""
    match = FENCE.search(text)
    if match is None:
        return
    source = match.group(2)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    lines = source.splitlines(keepends=True)
    line_offsets = [sum(len(line.encode()) for line in lines[:n]) for n in range(len(lines))]
    data = source.encode()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or len(node.comparators) != 1 or not isinstance(node.ops[0], ast.Eq):
            continue
        for raw, reduced in ((node.left, node.comparators[0]), (node.comparators[0], node.left)):
            if not (isinstance(raw, ast.Name) and raw.id == "marker" and isinstance(reduced, ast.BinOp)
                    and isinstance(reduced.op, ast.Mod) and isinstance(reduced.right, ast.Name)):
                continue
            at = line_offsets[raw.lineno - 1] + raw.col_offset
            end = line_offsets[raw.end_lineno - 1] + raw.end_col_offset
            for tag, alternative in (("wrap_marker", f"marker % {reduced.right.id}"),
                                     ("absolute_marker", "abs(marker)")):
                changed = (data[:at] + alternative.encode() + data[end:]).decode()
                yield tag, text[:match.start(2)] + changed + text[match.end(2):]


def old_edits(text):
    yield from residue_edits(text)
    for tag, target, replacement in (
        ("signed_return", "return total if marker >= 0 else -total", "return total"),
        ("nullable_maximum", "    max_score = 0", "    max_score = None"),
    ):
        if text.count(target) != 1:
            continue
        modified = text.replace(target, replacement)
        if tag == "nullable_maximum":
            modified = modified.replace("if score > max_score:", "if max_score is None or score > max_score:")
            modified = modified.replace("return max_score", "return 0 if max_score is None else max_score")
        yield tag, modified


def retokenized_tail(tok, original, changed):
    """Keep the actual native prefix, including literal spelling of special tags."""
    for n in range(len(original), -1, -1):
        spelling = tok.decode(original[:n], skip_special_tokens=False)
        if not changed.startswith(spelling):
            continue
        rewritten = original[:n] + tok.encode(changed[len(spelling):], add_special_tokens=False).ids
        if tok.decode(rewritten, skip_special_tokens=False) == changed:
            return rewritten
    raise ValueError("Edited Python text could not be represented after the native token prefix")


def frozen_rows(arm, shape):
    if arm == "think":
        name = "think_b4.json"
        raw, receipt = teachers.WORK / name, teachers.REPORT / name
    else:
        name = f"{arm}_b{shape}.json"
        raw, receipt = panel.WORK / name, panel.REPORT / name
    evidence = panel.prior.READ(receipt)
    verify(raw, evidence["raw_sha256"])
    return panel.prior.READ(raw)["rows"], receipt, evidence["gpu"]


def run():
    plan = panel.freeze()
    checks = panel.prior.pinned(panel.RESULT)
    student = panel.merge.ROLE
    cases = panel.prior.READ(panel.CASES)
    tok = Tokenizer.from_file(str(Path(plan["models"][panel.parent.ROLE]["path"]) / "tokenizer.json"))
    scorer = panel.runner.source.panel.program_score
    pins = {str(f): sha(f) for f in (Path(__file__), panel.LOCK, panel.RESULT)}
    out, devices = [], {}
    for arm, shape in ((student, 1), (student, 4), ("think", 4)):
        originals, receipt, gpu = frozen_rows(arm, shape)
        pins[str(receipt)] = sha(receipt)
        devices[f"{arm}_b{shape}"] = gpu
        for case, raw in zip(cases, originals, strict=True):
            if raw["id"] != case["id"]:
                raise ValueError("The scored case order changed")
            text = tok.decode(raw["tokens"], skip_special_tokens=False)
            if scorer(case, text)[0] != raw["correct"]:
                raise ValueError(f"Original scores failed their independent check for {case['id']}")
            edits = []
            for label, changed in old_edits(text):
                tokens = retokenized_tail(tok, raw["tokens"], changed)
                first = next((i for i, (a,b) in enumerate(zip(raw["tokens"], tokens)) if a != b), None)
                edits.append({"edit": label, "assertions_pass": scorer(case, changed)[0], "first_offset": first,
                              "native_action": raw["tokens"][first] if first is not None else None,
                              "target_action": tokens[first] if first is not None else None})
            out.append({"id": case["id"], "arm": arm, "shape": shape, "original_strict": raw["strict"],
                        "edits": edits})
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(OUTCOME, {"pins": pins, "gpu_from_per_arm_receipts": devices,
                         "historical_summary_default_gpu": checks["gpu"], "outcomes": out,
                         "scope": "Retrospective labeled source programs. Code edits executed in the same scorer. "
                                  "A passing edited string does not prove a deployable native token change."})
    for row in out:
        successful = [v for v in row["edits"] if v["assertions_pass"]]
        if not row["original_strict"] and successful:
            print(row["id"], row["arm"], row["shape"], successful, flush=True)


if __name__ == "__main__":
    run()
