"""Re-score the exact prefix that each teacher ending would have committed."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from scripts import olmo3_reasoning_closure_probe as closure
from scripts.ifeval_run import sha, verify, write_json

REPORT = closure.REPORT
LOCK = REPORT / "exact_answer_protocol.json"


def freeze():
    if LOCK.exists():
        plan = closure.probe.fit_read(LOCK)
        for f, digest in plan["pins"].items():
            verify(f, digest)
        return plan
    closure.freeze()
    plan = {"pins": {str(f): sha(f) for f in (Path(__file__), closure.LOCK, Path(closure.__file__),
                                               Path(closure.BASE.scoring.__file__))},
            "scope": "Require a parsed exact final value on the very prefix at each teacher-native EOS. A correct "
                     "ending commits the verified gold value, while an incorrect control commits a different "
                     "parsed value. Drop prefixes whose previous answer has been made incomplete by later text. "
                     "Apply the same frozen minimum case and family gate to the validated actions."}
    write_json(LOCK, plan)
    return plan


def stats():
    freeze()
    p = closure.freeze()
    states = closure.declare()
    tokenizer = Tokenizer.from_file(str(Path(p["models"]["mixed"]["path"]) / "tokenizer.json"))
    stops = closure.opening.freeze()["stops"]
    roles = {}
    closure.probe.fit_read(REPORT / "result.json")
    for role in ("mixed", "anchor", "think"):
        q = closure.probe.fit_read(REPORT / f"{role}_closure.json")
        verify(closure.LOCK, q["protocol_sha256"])
        verify(closure.STATES, q["states_sha256"])
        roles[role] = q["rows"]
    cases = []
    for row in states:
        q, ids = row["case"], row["source_tokens"]
        i = q["id"]
        unique = {}
        counts = {}
        for teacher in ("anchor", "think"):
            support, before = [], 0
            for x, observed in zip(roles["mixed"][i], roles[teacher][i], strict=True):
                t = x["position"]
                if t != observed["position"] or x["winner"] != ids[t] or x["winner"] in stops:
                    raise ValueError("A replay control is not aligned to the original natural sequence")
                if observed["winner"] not in stops or observed["margin"] < .0625:
                    continue
                before += 1
                text = tokenizer.decode(ids[:t], skip_special_tokens=False).rsplit("</think>", 1)[-1]
                value = closure.BASE.scoring.final_rational(text)
                if value is None or (str(value) == q["gold"]) != row["correct_capped"]:
                    continue
                support.append(observed | {"committed_value": str(value), "saved_visible_tokens": len(ids) - t})
            counts[teacher] = {"inspected_teacher_eos": before, "valid_numeric_eos": len(support)}
            if support:
                unique[teacher] = support[0]
        cases.append({"id": i, "family": q["family"], "correct_capped": row["correct_capped"],
                      "counts": counts, "teacher_actions": unique})
    positive = [q for q in cases if q["correct_capped"]]
    negative = [q for q in cases if not q["correct_capped"]]
    supported = [q for q in positive if q["teacher_actions"]]
    wrong = [q for q in negative if q["teacher_actions"]]
    passed = (len(supported) >= 3 and len({q["family"] for q in supported}) >= 2 and bool(negative)
              and len(supported) / len(positive) > len(wrong) / len(negative))
    result = {"protocol_sha256": sha(LOCK), "states_sha256": sha(closure.STATES), "cases": cases,
              "positives": len(positive), "negatives": len(negative), "supported": supported,
              "wrong_supported": wrong, "passed": passed}
    write_json(REPORT / "exact_answer_result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "stats"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    else:
        stats()
