"""Score all fixed phase packets with the original distance cohort registry."""

from pathlib import Path
from unittest.mock import patch

from scripts import audit_olmo31_distance_arithmetic_rope_phase as phase
from scripts.ifeval_run import sha


def main():
    plan = phase.freeze()
    # The archived action model resolves its registration digest before the
    # comparison switches the rest of the native reader to the distance cohort.
    with patch.object(phase.fresh.native, "LOCK", phase.fresh.LOCK):
        phase.compare(plan)
    path = phase.REPORT / "comparison.json"
    phase.WRITE(phase.REPORT / "aggregation.json", {
        "intervention_protocol_sha256": sha(phase.LOCK),
        "score_runner_sha256": sha(Path(__file__)),
        "original_distance_cohort_registry_sha256": sha(phase.fresh.LOCK),
        "comparison_sha256": sha(path),
        "correction": "Original action checkpoint registration resolves to the frozen distance registry "
                      "before entering the native packet-reader context. Generation, scoring and statistics "
                      "in the intervention protocol are unchanged.",
    })


if __name__ == "__main__":
    main()
