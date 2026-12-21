"""Check the single-code-block contract against exact archived tokens."""

import ast
import re
from pathlib import Path

from tokenizers import Tokenizer

from scripts import eval_olmo31_contract_wording_control as wording
from scripts import eval_olmo31_output_contract as study
from scripts.ifeval_run import sha, verify, write_json

FENCED_SOURCE = re.compile(r"```(?:python|py)[ \t]*\r?\n([\s\S]+?)\r?\n```", re.IGNORECASE)
MARKER = re.compile(r"^[ \t]{0,3}`{3,}[ \t]*([A-Za-z0-9_-]+[ \t]*)?$")
OUT = study.REPORT / "strict_format_audit.json"


def matching_format(mode, text):
    text = text.strip()
    if mode == "fenced":
        m = FENCED_SOURCE.fullmatch(text)
        return bool(m and not any(MARKER.fullmatch(line) for line in m[1].splitlines()))
    if mode == "plain":
        try:
            ast.parse(text)
            return bool(text)
        except SyntaxError:
            return False
    raise ValueError("Unregistered code format")


def audit():
    p = study.freeze()
    tok = Tokenizer.from_file(str(Path(p["models"]["math_forward"]["path"])/"tokenizer.json"))
    studies = [(study.REPORT, study.LOCK)]
    if wording.LOCK.exists():
        wording.freeze()
        studies.append((wording.REPORT, wording.LOCK))
    receipts, table, changed_successes = {}, {}, []
    for root, lock in studies:
        for path in sorted(root.glob("*.json")):
            if "_development_" not in path.stem and "_fresh_" not in path.stem:
                continue
            r = study.READ(path)
            if not {"raw", "raw_sha256", "protocol_sha256"} <= r.keys():
                continue
            mode = "plain" if "_plain" in path.stem else "fenced"
            verify(lock, r["protocol_sha256"])
            verify(r["raw"], r["raw_sha256"])
            result = study.READ(r["raw"])
            diffs, passed = 0,0
            per_case = {}
            for q in result:
                status = matching_format(mode, tok.decode(q["tokens"], skip_special_tokens=False))
                strict = status and q["strict"]
                diffs += int(status != q["contract"])
                passed += int(strict)
                if strict != q["all_three"]:
                    changed_successes.append({"packet": str(path), "case": q["id"],
                                              "before": q["all_three"], "after": strict})
                per_case[q["id"]] = {"contract": status, "joint": strict}
            receipts[str(path)] = sha(path)
            key = str(path.relative_to(study.REPORT))
            table[key] = {"format_disagreements": diffs, "strict_complete": passed,
                          "programs": len(result), "per_case": per_case}
    write_json(OUT, {"pins": receipts, "source_rows_sha256": p["rows_sha256"],
                     "changed_joint_successes": changed_successes, "records": table})
    print(f"Strictly audited {len(table)} native panels; {len(changed_successes)} changed joint outcomes", flush=True)


if __name__ == "__main__":
    audit()
