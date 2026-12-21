"""Register fresh paired code prompts and math tasks before comparing row edits."""

from pathlib import Path

from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import fit_olmo31_paired_format_readout as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "new_tasks"
WORK = fit.WORK / "new_tasks"
LOCK = REPORT / "protocol.json"
ROWS = WORK / "rows.json"


def fixtures():
    for inclusive in (False, True):
        name = "streak_including_restart" if inclusive else "streak_after_restart"
        fresh = "value" if inclusive else "0"
        description = ("When a reset flag is true, begin a new sum with its value." if inclusive else
                       "When a reset flag is true, set the sum to zero and skip that value.")
        yield "restart", name, "values, reset", (
            "Return the running total after each item. reset is a list of booleans of equal length. " + description
        ), f"""    total = 0
    out = []
    for value, flag in zip(values, reset):
        total = {fresh} if flag else total + value
        out.append(total)
    return out
""", [
            (([2, 5, 3, 7], [False, True, False, False]), [2, 5, 8, 15] if inclusive else [2, 0, 3, 10]),
            (([-2, 4], [True, True]), [-2, 4] if inclusive else [0, 0]),
            (([], []), []), (([5, -5, 8], [False, False, False]), [5, 0, 8]),
        ]
    for hours_first in (False, True):
        name = "clockwise_hour_steps" if hours_first else "counterclockwise_hour_steps"
        subtract = "total - start" if hours_first else "start - total"
        direction = "forward" if hours_first else "backward"
        yield "clock", name, "start, hours", (
            f"On a 24-hour dial, return how many hours to move {direction} from start to "
            "each value in hours. Return the smallest nonnegative distance. Equal hours have distance zero."
        ), f"    return [({subtract}) % 24 for total in hours]\n", [
            ((23, [0, 23, 2, 22]), [1, 0, 3, 23] if hours_first else [23, 0, 21, 1]),
            ((0, [0, 12, 23]), [0, 12, 23] if hours_first else [0, 12, 1]),
            ((5, []), []), ((8, [7, 9]), [23, 1] if hours_first else [1, 23]),
        ]
    for first in (True, False):
        name = "first_key_with_peak_total" if first else "last_key_with_peak_total"
        when = "earliest" if first else "latest"
        select = "seen" if first else "seen[::-1]"
        yield "ties", name, "entries", (
            "Sum all values for each key in a list of (key, integer) pairs. Among keys with the greatest "
            f"total, choose the one whose first occurrence in entries is {when}. Return None when empty."
        ), f"""    totals = {{}}
    seen = []
    for key, value in entries:
        if key not in totals:
            seen.append(key)
            totals[key] = 0
        totals[key] += value
    return max({select}, key=totals.get, default=None)
""", [
            (([("c", 2), ("a", 5), ("c", 3), ("b", 1)],), "c" if first else "a"),
            (([(0, -3), (2, -1), (0, 2)],), 0 if first else 2),
            (([],), None), (([(4, 8), (4, -9), (5, 0)],), 5),
        ]
    for nearest in (True, False):
        name = "distance_to_next_post" if nearest else "distance_to_previous_post"
        direction = "strictly later" if nearest else "strictly earlier"
        comparator, choose, diff = ((">", "min", "found - i") if nearest else
                                    ("<", "max", "i - found"))
        order = f"        found = {choose}((j for j in posts if j {comparator} i), default=None)\n"
        yield "distance", name, "markers", (
            f"For each zero-based position in markers, return its distance to the closest {direction} "
            "True marker. Use None if there is no such marker. A position cannot match itself."
        ), f"""    posts = [i for i, flag in enumerate(markers) if flag]
    out = []
    for i in range(len(markers)):
{order}        out.append(None if found is None else {diff})
    return out
""", [
            (([True, False, False, True],), [3, 2, 1, None] if nearest else [None, 1, 2, 3]),
            (([False, True, True, False],), [1, 1, None, None] if nearest else [None, None, 1, 1]),
            (([],), []), (([False, False],), [None, None]),
        ]
    for intersection in (False, True):
        name = "shared_sorted_labels" if intersection else "exclusive_sorted_labels"
        description = "appear in both" if intersection else "appear in precisely one of the two"
        operation = "&" if intersection else "^"
        yield "sets", name, "left, right", (
            f"Return distinct integers that {description} lists. The result is a list sorted numerically."
        ), f"    return sorted(set(left) {operation} set(right))\n", [
            (([4, -1, 4, 2], [2, 8, 4, 2]), [2, 4] if intersection else [-1, 8]),
            (([2, 2], []), [] if intersection else [2]),
            (([], []), []), (([8, 2], [2, 8, 2]), [2, 8] if intersection else []),
        ]
    for combine in (False, True):
        name = "sum_column_until_empty" if combine else "count_column_until_empty"
        description = "sum of the numbers" if combine else "number of consecutive numeric entries"
        accumulate = "total += r[j]" if combine else "total += 1"
        yield "columns", name, "rows", (
            f"For each column, return the {description} from the top, ending right before its "
            "first None. If the first entry is None, return zero for that column. rows is a "
            "rectangular list of lists. An empty table returns an empty list."
        ), f"""    out = []
    for j in range(len(rows[0]) if rows else 0):
        total = 0
        for r in rows:
            if r[j] is None:
                break
            {accumulate}
        out.append(total)
    return out
""", [
            (([[1, None, 0], [4, 7, None], [None, 8, 9]],), [5, 0, 0] if combine else [2, 0, 1]),
            (([[-3], [4], [5]],), [6] if combine else [3]),
            (([[]],), []), (([],), []),
        ]


def math_fixtures():
    for i, (boxes, capacity, used, returned, donated) in enumerate([
        (17, 28, 239, 19, 44), (11, 33, 187, 23, 55), (26, 14, 196, 32, 64), (9, 47, 261, 18, 74),
    ]):
        text = (f"A library gets {boxes} boxes of {capacity} blank notebooks apiece. It lends {used} "
                f"notebooks to schools, receives {returned} unused notebooks back, and then donates "
                f"{donated} of the ones it has. How many notebooks are at the library now?")
        yield "stock", i, text, boxes*capacity-used+returned-donated
    for i, (length, first, speed, remainder_speed, pause) in enumerate([
        (198, 36, 18, 27, 2), (216, 48, 24, 28, 1), (246, 66, 22, 30, 3), (195, 75, 25, 30, 2),
    ]):
        text = (f"A cyclist travels the first {first} km of a {length} km route at {speed} km per hour, "
                f"rests for {pause} hours, and rides the remainder at {remainder_speed} km per hour. "
                "How many hours elapse from departure to arrival, including the rest?")
        assert first % speed == 0 and (length-first) % remainder_speed == 0
        yield "route", i, text, first//speed+pause+(length-first)//remainder_speed
    for i, (pack, red, blue, containers, remainder) in enumerate([
        (8, 3, 2, 16, 51), (12, 5, 3, 11, 45), (7, 2, 1, 19, 36), (16, 7, 5, 10, 46),
    ]):
        text = (f"There are {containers} kits. Each kit has {pack} tiles, of which {red} are red "
                f"and {blue} are blue. Every other tile is white. All the white tiles are pooled "
                f"with {remainder} loose white tiles. How many white tiles are in the pool?")
        yield "parts", i, text, containers*(pack-red-blue)+remainder
    for i, (students, before, leave, arrive) in enumerate([
        (97, 38, 15, 12), (113, 45, 17, 24), (82, 22, 9, 11), (146, 82, 28, 39),
    ]):
        text = (f"There are {students} students in a line. Nia is in the line and exactly {before} "
                f"students are ahead of her. Then {leave} students ahead leave, and {arrive} students "
                "join behind her. How many students are now behind Nia?")
        yield "queue", i, text, students-before-1+arrive


def freeze():
    plan = fit.freeze()
    if LOCK.exists():
        q = fit.READ(LOCK)
        for path, digest in q["pins"].items():
            verify(Path(path), digest)
        verify(ROWS, q["rows_sha256"])
        return q
    tokenizers = [Tokenizer.from_file(str(Path(s["path"]) / "tokenizer.json")) for s in plan["models"].values()]
    rows = {k: [] for k in ("code_signature", "code_full_a", "code_full_b", "math_a", "math_b")}

    def append(group, case, prompt):
        ids = tokenizers[0].encode(prompt, add_special_tokens=False).ids
        if not ids or any(t.encode(prompt, add_special_tokens=False).ids != ids for t in tokenizers[1:]):
            raise ValueError("Tokenizer mismatch in new confirmation material")
        rows[group].append(case | {"prompt": prompt, "input_ids": ids})

    test_count = 0
    for family, name, arguments, description, reference, examples in fixtures():
        stub = f'def {name}({arguments}):\n    """{description}"""\n'
        tests = [f"assert {name}(*{params!r}) == {expected!r}" for params, expected in examples]
        if check(stub + reference, tests) != "pass":
            raise ValueError(f"An independent program reference missed its assertions: {name}")
        case = {"id": f"paired_v2/{family}/{name}", "family": family, "task": "humaneval",
                "question": stub, "tests": tests}
        append("code_signature", case, stub)
        append("code_full_a", case, "Fill in the body and show the entire function. "
               "Present the result as Python code between triple backticks.\n\n" + stub)
        append("code_full_b", case, "A grader will run the code below after you finish it.\n\n" + stub
               + "\nGive the finished definition as a single Markdown code block with language python.")
        test_count += len(tests)
    for family, i, question, answer in math_fixtures():
        case = {"id": f"paired_v2/math/{family}/{i}", "family": family,
                "task": "gsm8k", "question": question, "answer": str(answer)}
        append("math_a", case, "Work out the following problem. End with Answer: followed by the final integer."
               "\n\n" + question)
        append("math_b", case, question + "\n\nShow the calculation. On the final line, put the exact value after Answer:.")
    for names in (("code_signature", "code_full_a", "code_full_b"), ("math_a", "math_b")):
        keys = [[q["id"] for q in rows[name]] for name in names]
        if any(other != keys[0] for other in keys[1:]) or len(keys[0]) != len(set(keys[0])):
            raise ValueError("Independent prompts must pair unique underlying IDs")
    signature_source = {p["signature"]["question"].strip() for p in fit.READ(fit.ROWS)}
    if any(r["question"].strip() in signature_source for r in rows["code_signature"]):
        raise ValueError("A development function entered confirmation")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    fit.CORE.old.SAVE(ROWS, rows)
    frozen = {"pins": {str(q): sha(q) for q in (Path(__file__), fit.LOCK, fit.ROWS)},
              "rows_sha256": sha(ROWS), "counts": {k: len(v) for k, v in rows.items()},
              "assertions": test_count, "scope": "Fresh underlying questions. The code references are "
              "executed against all assertions before registration. No input or result enters the writeback."}
    write_json(LOCK, frozen)
    return frozen


if __name__ == "__main__":
    freeze()
    print(sha(LOCK), flush=True)
