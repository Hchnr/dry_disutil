"""Dispatch the frozen execution supplement with its corrected context binding."""

import argparse
from contextlib import contextmanager
from unittest.mock import patch

from scripts import extend_olmo31_execution_delta_restore as study


@contextmanager
def bind(plan, work=study.WORK):
    with (
        patch.multiple(study.original, LOCK=study.LOCK, WORK=work, REPORT=study.REPORT,
                       ART=study.ART, freeze=lambda: plan),
        patch.multiple(study.fit, FIT_LOCK=study.REPORT / "fit_protocol.json", FIT=study.REPORT / "fit.json"),
    ):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("supplement", "construct", "blind", "report"))
    parser.add_argument("--role", choices=study.original.ROLES)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    with patch.object(study, "binding", new=bind):
        if args.action == "supplement" and args.role in ("code31", "donor_only"):
            study.supplement(args.role, args.device)
        elif args.action == "construct":
            study.construct(args.device)
        elif args.action == "blind" and args.role:
            study.blind(args.role, args.device)
        elif args.action == "report":
            with bind(study.freeze()):
                study.original.report()
        else:
            parser.error("select the role required for the stage")


if __name__ == "__main__":
    main()
