"""Require the final short-path receipt before scoring the frozen branch graft."""

import sys
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo3_archive_branch_graft as evaluator
from scripts.ifeval_run import sha, write_json


def final_gate():
    graft = evaluator.graft
    result = graft.prior.pinned(graft.FREE)
    short = result.get("short_negative_b1", {})
    if not (result.get("ready_for_public") is True and short.get("kept_budget") is True and
            short.get("case") == graft.SHORT and short["tokens"] <= short["limit"]):
        raise ValueError("Wait for the final free-generation receipt with the complete short-path check")
    return result


def main():
    proof = final_gate()
    paths = (Path(__file__), evaluator.graft.FREE, evaluator.graft.RELOAD, evaluator.graft.REQUIREMENTS)
    certificate = {"pins": {str(path): sha(path) for path in paths}, "short_negative_b1": proof["short_negative_b1"]}
    target = evaluator.REPORT / "final_gate_certificate.json"
    if target.exists():
        if evaluator.prior.pinned(target) != certificate:
            raise ValueError("The finalized gate certificate changed")
    else:
        write_json(target, certificate)

    original = evaluator.admit

    def admit(plan):
        final_gate()
        return original(plan)

    with patch.object(evaluator, "admit", admit), patch.object(sys, "argv", [__file__, "candidate"]):
        evaluator.main()
    with patch.object(sys, "argv", [__file__, "compare"]):
        evaluator.main()


if __name__ == "__main__":
    main()
