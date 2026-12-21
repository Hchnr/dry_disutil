"""Recheck code execution flips and measure exact suffix retention of the FFN swap."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_live_ffn_funding as study
from scripts.ifeval_run import sha, verify


def audit():
    code, read, write = study.CODE, study.READ, study.WRITE
    report, work, lock = study.scope("code")
    external = read(report / "comparison.json")
    verify(lock, external["protocol_sha256"])
    plan, prior = read(lock), read(study.parent.CODE_LOCK)
    case_map = {case["id"]: case for case in code.generation.load_rows("humaneval")}
    roles = {
        study.ROLE: (plan, work, lock),
        study.LIVE_PARENT: (prior, study.parent.CODE_WORK, study.parent.CODE_LOCK),
    }
    tok = code.tokenizer(plan["models"][study.ROLE])
    raw = {}
    for role, (settings, folder, protocol) in roles.items():
        with patch.multiple(code, WORK=folder, LOCK=protocol):
            raw[role] = []
            for start in settings["packets"]:
                path = code.packet_path(role, start)
                verify(path, external["private_packet_sha256"][role][start])
                raw[role].extend(code.read_packet(role, start, settings)["rows"])
    identical = first_flips = live_gain = lost = 0
    divergences = {"execution_both": [], "execution_gains": [], "execution_losses": [], "execution_neither": []}
    checks = []
    for a, b in zip(raw[study.LIVE_PARENT], raw[study.ROLE], strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Different underlying code IDs")
        before, after = a["correct"], b["correct"]
        same = a["tokens"] == b["tokens"] and a["eos"] == b["eos"]
        identical += same
        if same and before != after:
            raise ValueError("Equal native outputs must have the same executable verdict")
        if not same:
            first = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y),
                         min(len(a["tokens"]), len(b["tokens"])))
            first_flips += first == 0
            category = ("execution_both" if before else "execution_gains") if after else (
                "execution_losses" if before else "execution_neither"
            )
            divergences[category].append(first)
        if before != after:
            live_gain += bool(after)
            lost += bool(before)
            for role, row in zip(roles, (b, a), strict=True):
                case = case_map[row["id"]]
                text = tok.decode(row["tokens"], skip_special_tokens=False)
                observed = [bool(code.generation.score(case, text)["correct"]) for _ in range(3)]
                if observed != [row["correct"]] * 3:
                    raise ValueError("Recovered an execution flip that does not repeat")
                checks.append({"id": row["id"], "role": role, "archived": row["correct"], "rechecks": observed})
    result = {
        "protocol_sha256": sha(lock), "score_sha256": sha(report / "comparison.json"),
        "audit_source_sha256": sha(Path(__file__)),
        "exact_suffix_and_stop_pairs": identical, "first_generated_token_pairs_changed": first_flips,
        "execution_gains": live_gain, "execution_losses": lost,
        "first_divergence_when_changed": {k: {"cases": len(v), "median_index": float(np.median(v)) if v else None}
                                          for k, v in divergences.items()},
        "total_fresh_execution_rechecks": 3 * len(checks), "rechecks": checks,
    }
    write(report / "execution_reaudit.json", result)
    print(identical, live_gain, lost, result["first_divergence_when_changed"], len(checks) * 3, flush=True)


if __name__ == "__main__":
    audit()
