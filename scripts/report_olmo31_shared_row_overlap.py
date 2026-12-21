"""Apply the frozen shared-row diagnostic to actual first-candidate flips."""

from collections import defaultdict

import torch
from torch.nn import functional as F

from scripts import audit_olmo31_shared_row_modes as modes
from scripts.ifeval_run import sha, verify, write_json

KEYS = ["math_canonical", "math_reordered", "original_break", "direct_break", "author",
        *[f"{view}_math_forward" for view in modes.VIEWS]]
RESULT = modes.REPORT / "flip_probe.json"


def solve(row, events, features):
    pos = [i for i, x in enumerate(events) if (x["row"], x["label"], x["cohort"]) ==
           (row, "code", "code_dev")]
    neg = [i for i, x in enumerate(events) if (x["row"], x["label"], x["cohort"]) ==
           (row, "math", "math_dev")]
    if not pos or not neg:
        return None, None
    direction = F.normalize(modes.task_mean(pos, features, events) -
                            modes.task_mean(neg, features, events), dim=-1)
    scores = (features * direction).sum(-1)
    return scores, (scores[pos].median(dim=0).values + scores[neg].median(dim=0).values) * .5


def compare():
    raw, events, features = modes.collect(KEYS)
    features = F.normalize(features, dim=-1)
    baseline = modes.READ(modes.REPORT / "result.json")
    verify(modes.LOCK, baseline["protocol_sha256"])
    first = {(q["group"], q["id"], q["role"]): q["first"]["step"] for q in raw if q["first"]}
    output = {}
    for row, text in modes.TARGET.items():
        scores, limit = solve(row, events, features)
        if scores is None:
            continue
        count = defaultdict(list)
        for i, q in enumerate(events):
            if q["row"] != row or q["old"] == q["new"]:
                continue
            if row not in (q["old"], q["new"]):
                continue
            if q["cohort"] == "code_dev":
                continue
            bucket = q["cohort"]
            if bucket == "math_novel":
                bucket += "/" + q["group"]
            key = q["group"], q["id"], q["role"]
            count[bucket].append({**q, "first": first[key] == q["step"],
                                  "code_vote": bool(scores[i, -1] > limit[-1])})
        expected = baseline["ranks"][text.strip()]["layers"]["readout"]["threshold"]
        if abs(float(limit[-1]) - expected) > 1e-7:
            raise ValueError("The physical-fork diagnostic changed its fixed threshold")
        groups = {}
        for name, entries in count.items():
            groups[name] = {"flips": len(entries), "code_votes": sum(q["code_vote"] for q in entries),
                            "first_flips": sum(q["first"] for q in entries),
                            "first_code_votes": sum(q["first"] and q["code_vote"] for q in entries),
                            "passing_body_uses": sum(q["label"] == "code" for q in entries),
                            "passing_body_code_votes": sum(q["label"] == "code" and
                                                           q["code_vote"] for q in entries),
                            "events": entries}
        output[text.strip()] = groups

    write_json(RESULT, {"protocol_sha256": sha(modes.LOCK),
                        "primary_result_sha256": sha(modes.REPORT / "result.json"),
                        "scope": "Post-hoc application of previously fixed readout score and threshold. "
                                 "Read native matched first-candidate flips, with no intervened generation. "
                                 "Other changed rows may also compete if an edit were reverted.",
                        "rows": output})


if __name__ == "__main__":
    compare()
