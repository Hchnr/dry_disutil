"""Repeat frozen strict-positive code responses for the competition-guard arms."""

from unittest.mock import patch

from scripts import audit_olmo31_transport_validation_repeats as audit
from scripts import fit_olmo31_competition_guard as fit

REPORT, WORK = fit.REPORT / "code_repeats", fit.WORK / "code_repeats"
EUCLIDEAN, WEIGHTED = (f"{role}_compact" for role in fit.ROLES)
PREVIOUS = "program_body_compact"
ROLES = (audit.fresh.SMALL, PREVIOUS, EUCLIDEAN, WEIGHTED)
PAIRS = ((WEIGHTED, audit.fresh.SMALL), (WEIGHTED, PREVIOUS), (WEIGHTED, EUCLIDEAN))


if __name__ == "__main__":
    with patch.multiple(audit, REPORT=REPORT, WORK=WORK, LOCK=REPORT / "protocol.json",
                        RESULT=REPORT / "score_audit.json", ROLES=ROLES, PAIRS=PAIRS):
        audit.main()
