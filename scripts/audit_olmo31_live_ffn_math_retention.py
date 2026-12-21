"""Decode and independently regrade the live-FFN and incumbent math receipts."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo31_live_ffn_funding as study
from scripts.ifeval_run import sha, verify


def audit():
    report, work, lock = study.scope("math")
    scores = report / "comparison.json"
    comparison = study.READ(scores)
    verify(lock, comparison["protocol_sha256"])
    parent = study.parent
    plan = study.READ(lock)
    cases = study.READ(study.AR.ROWS)
    tok_path = Path(plan["models"][study.ROLE]["path"]) / "tokenizer.json"
    verify(tok_path, plan["models"][study.ROLE]["metadata"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(tok_path))
    locations = {study.ROLE: (report, work, lock),
                 study.LIVE_PARENT: (parent.MATH_REPORT, parent.MATH_WORK, parent.MATH_LOCK)}
    outputs, int_checks = {}, 0
    for role, (folder, private, proto) in locations.items():
        outputs[role] = {}
        setting = study.READ(proto)
        with patch.multiple(study.NATIVE, REPORT=folder, WORK=private, LOCK=proto, ROWS=study.AR.ROWS):
            _, model_sha = study.NATIVE.model_for(setting, role)
            for group, rows in cases.items():
                ordered = {}
                for start in range(0, len(rows), setting["batch"]):
                    packet, _ = study.NATIVE.packet_paths(role, group, start)
                    verify(packet, comparison["packets"][str(packet)])
                    batch = rows[start:start + setting["batch"]]
                    found = study.NATIVE.read_result(role, group, start, model_sha, [r["id"] for r in batch])
                    ordered.update({r["id"]: r for r in found})
                    for case in batch:
                        raw = ordered[case["id"]]
                        text = tok.decode(raw["tokens"], skip_special_tokens=False)
                        again = study.NATIVE.native.official.judge(group, case, text)
                        if any(raw[k] != again[k] for k in ("correct", "raw_correct", "explicit_answer")):
                            raise ValueError("Independent native regrade differs from stored numeric verdict")
                        if raw["strict"] != (again["correct"] and raw["finish"] == "eos"):
                            raise ValueError("Independent strict regrade differs from stored math verdict")
                        int_checks += 1
                outputs[role][group] = [ordered[row["id"]] for row in rows]
    effects = {}
    for group in study.NATIVE.GROUPS:
        before, after = (outputs[role][group] for role in (study.LIVE_PARENT, study.ROLE))
        changed, identical = [], 0
        for a, b in zip(before, after, strict=True):
            if (a["tokens"], a["finish"]) == (b["tokens"], b["finish"]):
                identical += 1
            else:
                changed.append(next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y),
                                    min(len(a["tokens"]), len(b["tokens"]))))
        effects[group] = {"same_tokens_and_stop": identical, "changes": len(changed),
                          "median_generated_index_of_first_change": float(np.median(changed)) if changed else None}
    out = {"protocol_sha256": sha(lock), "comparison_sha256": sha(scores), "audit_source_sha256": sha(Path(__file__)),
           "independent_numeric_regrades": int_checks, "trajectory_stability": effects}
    study.WRITE(report / "numeric_reaudit.json", out)
    print(int_checks, effects, flush=True)


if __name__ == "__main__":
    audit()
