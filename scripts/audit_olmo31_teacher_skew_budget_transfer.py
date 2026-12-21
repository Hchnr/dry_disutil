"""Describe the completion budget of the archived independent and official answers."""

import json
from pathlib import Path

from scripts import eval_olmo31_teacher_skew_formal as formal
from scripts import eval_olmo31_teacher_skew_independent as independent
from scripts.ifeval_run import sha, verify, write_json

OUT = formal.REPORT / "budget_transfer.json"
read = formal.read


def curve(rows, budgets):
    """An EOS predicted at position n is visible only if the budget is greater than n."""
    return {
        str(b): {"already_correct_and_eos": sum(ok and finish == "eos" and tokens < b
                                               for ok, finish, tokens in rows),
                 "mean_completion_over_budgets_percent": 100 * sum(
                     max(0, b - tokens) for ok, finish, tokens in rows if ok and finish == "eos") / (len(rows) * b)}
        for b in budgets
    }


def length(row):
    if "generated" in row:
        count = len(row["generated"])
        if row["total_new"] != count:
            raise ValueError("Formal generated IDs and token count differ")
        return count
    return int(row["tokens"])


def main():
    f, i = formal.checked(), independent.checked()
    full = read(formal.REPORT / "scores.json")
    short = read(independent.OUT)
    verify(formal.LOCK, full["protocol_sha256"])
    verify(independent.LOCK, short["protocol_sha256"])
    official, audit = {}, {}
    for role in formal.ROLES:
        if role in formal.BASES:
            raw = Path(f["archive"][role]["path"])
        else:
            raw = formal.WORK / f"{role}.json"
        verify(raw, full["raw_sha256"][role])
        data = ([json.loads(line) for line in raw.read_text().splitlines()] if raw.suffix == ".jsonl"
                else read(raw)["rows"])
        rows = [(x["correct"], x["finish"], length(x)) for x in data if x["task"] == "gsm8k"]
        if len(rows) != len(f["expected_ids"]["gsm8k"]):
            raise ValueError("Unexpected official GSM count")
        official[role] = curve(rows, (128, 256, 384, 512))
        raw = independent.MATH_RAW / f"{role}.json"
        verify(raw, short["native_math_sha256"][role])
        rows = [(x["strict"], x["finish"], len(x["tokens"])) for x in read(raw)["rows"]]
        if len(rows) != i["math"]:
            raise ValueError("Unexpected independent GSM count")
        audit[role] = curve(rows, (128, 256, 384, 512, 640, 768, 896, 1024))
    write_json(OUT, {
        "formal_scores_sha256": sha(formal.REPORT / "scores.json"),
        "independent_scores_sha256": sha(independent.OUT),
        "source_sha256": sha(Path(__file__)),
        "scope": "Count actual correct EOS visible at smaller budgets in the archived traces. Prefix clipping "
                 "does not reschedule the native batch and cannot reproduce independent shorter-budget runs.",
        "official_gsm8k": official, "independent_author_math": audit,
    })
    for label, values in (("formal", official), ("independent", audit)):
        print(label, {r: {b: p["already_correct_and_eos"] for b, p in row.items()} for r, row in values.items()})


if __name__ == "__main__":
    main()
