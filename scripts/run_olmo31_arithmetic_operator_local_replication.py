"""Apply the locked operation follow-up with the registered shared-history decoder."""

import argparse
from unittest.mock import patch

from scripts import audit_olmo31_arithmetic_operator_local_replication as local

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "replay", "score"))
    cli.add_argument("--role", choices=local.branch.ROLES)
    cli.add_argument("--split", choices=local.branch.SPLITS, default="dev")
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    protocol = local.freeze()
    if args.action == "prepare":
        local.prepare(protocol, args.split)
    else:
        with local.isolated(), patch.object(local.branch, "freeze", lambda: protocol):
            if args.action == "replay":
                local.branch.replay(args.role, args.split, args.device)
            else:
                local.branch.result(args.split)
