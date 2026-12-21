"""Run the frozen projection and require each authoritative stage receipt."""

import argparse
import subprocess
import sys
from unittest.mock import patch

from scripts import olmo3_parent_projection as projection
from scripts.ifeval_run import write_json


def report():
    from scripts import eval_olmo3_parent_projection as evaluator

    def serializable(path, data):
        for row in data.get("paired_delivery", {}).values():
            row["shorter_same_strict"] = int(row["shorter_same_strict"])
        write_json(path, data)

    with patch.object(evaluator, "write_json", serializable), patch.object(sys, "argv", [__file__, "compare"]):
        evaluator.main()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--report", action="store_true", help="Compare already sealed independent outputs")
    args = cli.parse_args()
    if args.report:
        report()
        return
    stages = (("fit", projection.FIT, "published"), ("verify", projection.RELOAD, "reload_pass"),
              ("free", projection.FREE, "ready_for_public"))
    for stage, path, flag in stages:
        subprocess.run([sys.executable, "-m", projection.__name__, stage, "--gpu", str(args.gpu)], check=True)
        receipt = projection.prior.pinned(path)
        if receipt[flag] is not True:
            raise SystemExit(f"{stage} failed its authoritative receipt: {path}")


if __name__ == "__main__":
    main()
