"""Bind the frozen action tokenizer reference for the shared native holdout runner."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_distance_matched_records as matched
from scripts import eval_olmo31_matched_records_wider_reference as wider
from scripts.ifeval_run import sha


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=(*matched.ROLES, wider.ROLE), required=True)
    cli.add_argument("--group", choices=matched.NATIVE.GROUPS, required=True)
    cli.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()

    anchor = matched.old.ACTION
    primary = matched.freeze()
    suite = wider if args.role == wider.ROLE else matched
    plan = wider.freeze() if suite is wider else primary
    if plan["models"][anchor] != primary["models"][anchor]:
        raise ValueError("The native tokenizer anchor differs from the frozen action checkpoint")
    print(f"Native runner {sha(Path(__file__))} uses tokenizer anchor {anchor}", flush=True)
    with patch.object(matched.NATIVE, "BASE", anchor):
        if suite is wider:
            wider.run(plan, args.group, args.gpu)
        else:
            matched.run(plan, args.role, args.group, args.gpu)


if __name__ == "__main__":
    main()
