"""Freeze authored Python functions for independent paired-format evaluation."""

from pathlib import Path

from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import audit_olmo31_cross_format_body as source
from scripts.ifeval_run import sha, verify, write_json

REPORT = source.REPORT / "new_confirmation"
WORK = source.WORK / "new_confirmation"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"


def fixtures():
    for left in (True, False):
        side = "left" if left else "right"
        name = f"sum_{side}_anchored_batches"
        anchor = "Only the last chunk may be short." if left else "Only the first chunk may be short."
        reference = ("    return [sum(values[i:i + width]) for i in range(0, len(values), width)]\n" if left else
                     "    lead = len(values) % width\n"
                     "    output = [sum(values[:lead])] if lead else []\n"
                     "    return output + [sum(values[i:i + width]) for i in range(lead, len(values), width)]\n")
        yield "chunks", name, "values, width", (
            "Split values into consecutive chunks and return their sums from left to right. "
            "The width is a positive integer. " + anchor), reference, [
                (([1, 2, 4, 8, 16], 2), [3, 12, 16] if left else [1, 6, 24]),
                (([-5, 1, 2, 3], 3), [-2, 3] if left else [-5, 6]),
                (([3, -3, 6, 7], 4), [13]), (([], 2), []), (([1, -2], 6), [-1]),
            ]
    for touching in (False, True):
        name = "merge_with_shared_edges" if touching else "merge_without_shared_edges"
        comparison = "<=" if touching else "<"
        reference = (
            "    out = []\n"
            "    for start, end in sorted(intervals):\n"
            f"        if out and start {comparison} out[-1][1]:\n"
            "            out[-1] = (out[-1][0], max(end, out[-1][1]))\n"
            "        else:\n"
            "            out.append((start, end))\n"
            "    return out\n"
        )
        rule = "Also join intervals sharing only an endpoint." if touching else "Keep mere endpoint contact separate."
        yield "interval", name, "intervals", (
            "Sort and merge intervals that overlap in their interiors. All pairs have start < end. "
            "Return a list of tuples. " + rule), reference, [
                (([(5, 8), (1, 4), (4, 5), (2, 3)],), [(1, 8)] if touching else [(1, 4), (4, 5), (5, 8)]),
                (([(0, 4), (3, 7), (6, 9)],), [(0, 9)]), (([],), []),
                (([(4, 8), (4, 5)],), [(4, 8)]),
                (([(-5, -3), (-4, 2), (2, 4)],), [(-5, 4)] if touching else [(-5, 2), (2, 4)]),
            ]
    for first in (True, False):
        name = "earliest_present_record" if first else "latest_present_record"
        timing = "earliest" if first else "latest"
        assign = "table.setdefault(key, value)" if first else "table[key] = value"
        reference = (
            "    table = {}\n"
            "    for key, value in records:\n"
            "        if value is not None:\n"
            f"            {assign}\n"
            "    return [table.get(key) for key in keys]\n"
        )
        yield "lookup", name, "keys, records", (
            f"records contains (key, value) pairs in chronological order. Choose the {timing} value "
            "that is not None for each requested key. Preserve request order and repeats, "
            "and return None for an unmatched key."), reference, [
                ((["a", "x", "b", "a"], [("a", None), ("a", 0), ("a", 7), ("b", False)]),
                 [0, None, False, 0] if first else [7, None, False, 7]),
                (([2], [(2, None)]), [None]), (([], [("a", 1)]), []),
                ((["t", "m"], [("m", "")]), [None, ""]), (([4, 4], []), [None, None]),
            ]
    for report_indices in (False, True):
        name = "positions_of_axis_changes" if report_indices else "number_of_axis_changes"
        tail = ("    return [i for i in range(1, len(axes)) if axes[i] != axes[i - 1]]\n" if report_indices else
                "    return sum(a != b for a, b in zip(axes, axes[1:]))\n")
        kind = "Return the zero-based indices of the new steps." if report_indices else "Return the number of changes."
        examples = [("NSWEN", [2, 4]), ("EWE", []), ("", []), ("NEWS", [1, 3]), ("ESES", [1, 2, 3])]
        yield "grid", name, "steps", (
            "The input is a string of N, S, E and W. A change occurs when consecutive steps switch "
            "between the north-south and east-west axes. " + kind), (
            '    axes = [v in ("N", "S") for v in steps]\n' + tail), [
                ((x,), y if report_indices else len(y)) for x, y in examples
            ]


def freeze():
    before = source.freeze()
    if LOCK.exists():
        p = source.READ(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        verify(CASES, p["cases_sha256"])
        return p
    rows = {"code_completion": [], "code_closed": []}
    toks = [Tokenizer.from_file(str(Path(s["path"]) / "tokenizer.json")) for s in before["roles"].values()]
    blocked = {q["case"]["question"].strip() for q in source.READ(source.ROWS)}
    for family, name, arguments, instructions, body, checks in fixtures():
        stub = f'def {name}({arguments}):\n    """{instructions}"""\n'
        case_id = f"format_new/{family}/{name}"
        tests = [f"assert {name}(*{args!r}) == {expected!r}" for args, expected in checks]
        verdict = check(stub + body, tests)
        if stub.strip() in blocked or verdict != "pass":
            raise ValueError(f"Confirmation reference or separation failure: {case_id} {verdict}")
        blocked.add(stub.strip())
        prompt = ("Implement the following Python function. Return the full function definition in "
                  "one Python fenced block.\n\n" + stub)
        for group, text in (("code_completion", stub), ("code_closed", prompt)):
            ids = toks[0].encode(text, add_special_tokens=False).ids
            if not ids or any(t.encode(text, add_special_tokens=False).ids != ids for t in toks[1:]):
                raise ValueError("Candidate and teacher tokenizer strings differ")
            rows[group].append({"id": case_id, "family": family, "task": "humaneval", "question": stub,
                                "prompt": text, "input_ids": ids, "tests": tests})
    if len(rows["code_completion"]) != 8:
        raise ValueError("Expected four two-function confirmation families")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    source.old.SAVE(CASES, rows)
    p = {"pins": {str(q): sha(q) for q in (Path(__file__), source.LOCK)},
         "cases_sha256": sha(CASES), "underlying_functions": 8, "test_assertions": 40,
         "scope": "New authored functions for paired format replication. References executed before locking. "
                  "Construction and source selection never read these prompts, tests, references or results."}
    write_json(LOCK, p)
    return p


if __name__ == "__main__":
    freeze()
    print(sha(LOCK), flush=True)
