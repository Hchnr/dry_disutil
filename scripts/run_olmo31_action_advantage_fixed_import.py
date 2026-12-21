"""Bind the archived guard-reader alias for the already-frozen action evaluator."""

import argparse

from scripts import eval_olmo31_action_advantage_gate as run
from scripts import olmo31_full_outcome_transfer as archive


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    # The sealed evaluator names this already existing archive through the carrier
    # module. Set the omitted alias without altering either the artifact or the gate.
    run.exp.carrier.original = archive
    plan = run.exp.freeze()
    parent = run.exp.carrier.freeze()
    source = parent["anchor_author_raw"]
    run.io.verify(source, parent["pins"][source])
    plan = plan | {"anchor_author_raw": source}
    run.freeze()
    run.evaluate(plan, args.device)
