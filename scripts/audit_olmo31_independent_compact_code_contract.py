"""Classify code score and response-contract differences from frozen blind receipts."""

import re
from pathlib import Path

from tokenizers import Tokenizer

from scripts import eval_olmo31_independent_compact_code as source
from scripts.ifeval_run import sha, write_json

MARKER = re.compile(r"^[ \t]*```[^\r\n]*$", re.MULTILINE)


def layout(text):
    text = text.strip()
    blocks = list(source.fmt.FENCED_SOURCE.finditer(text))
    return {
        "python_blocks": len(blocks),
        "fence_markers": len(MARKER.findall(text)),
        "text_before_first_closed_block": bool(blocks and text[:blocks[0].start()].strip()),
        "text_after_last_closed_block": bool(blocks and text[blocks[-1].end():].strip()),
    }


def audit(plan):
    groups = source.READ(source.ROWS)
    spec = Path(plan["models"][source.PRIMARY[0]]["path"])
    tok = Tokenizer.from_file(str(spec / "tokenizer.json"))
    reports, pins = {}, {}
    for role in source.ROLES:
        reports[role] = {}
        for group in source.GROUPS:
            registration = groups[group]
            rows = []
            for start in range(0, len(registration), plan["batch"]):
                ids = [q["id"] for q in registration[start:start+plan["batch"]]]
                rows.extend(source.read_packet(plan, role, group, start, ids))
                receipt, _ = source.packet(role, group, start)
                pins[str(receipt)] = sha(receipt)
            counts = {"executed": 0, "strict": 0, "correct_eos_missing_single_block": 0,
                      "correct_single_block_missing_eos": 0, "correct_missing_both": 0}
            differences = []
            for q in rows:
                if not q["correct"]:
                    continue
                counts["executed"] += 1
                eos = q["finish"] == "eos"
                single = q["single_python_block"]
                if q["joint"] != (eos and single):
                    raise ValueError("The archived strict conjunction differs")
                if q["joint"]:
                    counts["strict"] += 1
                    continue
                bucket = ("correct_eos_missing_single_block" if eos else
                          "correct_single_block_missing_eos" if single else "correct_missing_both")
                counts[bucket] += 1
                text = tok.decode(q["tokens"], skip_special_tokens=False)
                details = layout(text)
                if source.fmt.matching_format("fenced", text) != single:
                    raise ValueError("The exact saved tokens differ from archived format decision")
                differences.append({"id": q["id"], "finish": q["finish"], "tokens": len(q["tokens"]),
                                    "single_python_block": single, "layout": details})
            if counts["executed"] != sum(v for k, v in counts.items() if k != "executed"):
                raise ValueError("Response-contract counts do not reconstruct executed passes")
            reports[role][group] = {"counts": counts, "correct_but_not_joint": differences}
    write_json(source.REPORT / "execution_vs_contract.json",
               {"protocol_sha256": sha(source.LOCK), "packets": pins, "roles": reports,
                "scope": "Post-hoc descriptive audit of exact frozen output tokens. No feedback to scoring or fit."})
    print(reports, flush=True)


if __name__ == "__main__":
    audit(source.freeze())
