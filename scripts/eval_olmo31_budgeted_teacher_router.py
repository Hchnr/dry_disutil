"""Apply the already-frozen untouched independent panel to the budgeted router."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_reachable_fork_merge as evaluator
from scripts import eval_olmo31_whole_teacher_null_merge as blind
from scripts import olmo31_budgeted_teacher_router as exp

io, trial = exp.io, exp.trial
LOCK = exp.REPORT / "independent_runtime.json"


def freeze(plan):
    if LOCK.exists():
        result = trial.read(LOCK)
        for p, sha in result["pins"].items():
            io.verify(Path(p), sha)
        return result
    panels = trial.read(blind.LOCK)
    for p, digest in panels["pins"].items():
        io.verify(Path(p), digest)
    for d in ("olmo31_whole_teacher_null_merge", "olmo31_broad_response_null_merge"):
        if list((exp.WORK.parent / d).glob("independent_*.json")):
            raise ValueError("Previously sealed independent panel ceased to be untouched")
    result = {
        "pins": {str(p): io.sha(p) for p in (Path(__file__), Path(evaluator.__file__), Path(exp.__file__), exp.LOCK, blind.LOCK)},
        "panel_sha256": io.sha(blind.LOCK), "roles": evaluator.ROLES,
        "map": {"candidate": "routed", "shuffled": "constant"},
        "scope": (
            "Original 16 mathematics, 10 benign programs, 12 strict IFEval. The routed physical candidate "
            "and the constant exact-parameter control load the same registered artifact with different mode. "
            "Score requires the full original author gate for routed, and verified original guards for both."
        ),
    }
    io.write_json(LOCK, result)
    return result


def execute(plan, device, roles, summarize=False):
    verdict = trial.read(exp.REPORT / "routed_author.json")
    control = trial.read(exp.REPORT / "constant_author.json")
    if not verdict["qualified"] or control["original_guard_losses"]:
        raise ValueError("Actual frozen joint author/protection criteria prevent using independent prompts")
    receipt = trial.read(exp.REPORT / "physical.json")
    io.verify(exp.LOCK, receipt["protocol_sha256"])
    aliases = {"candidate": "routed", "shuffled": "constant"}
    for role, mode in aliases.items():
        original = verdict if mode == "routed" else control
        path = exp.REPORT / f"{role}.json"
        out = receipt | {"model": receipt["model"] | {"runtime_mode": mode}}
        if path.exists() and trial.read(path) != out:
            raise ValueError("Existing independent route receipt disagrees with the frozen artifact")
        if not path.exists():
            io.write_json(path, out)
        if mode == "routed":
            io.write_json(exp.REPORT / "candidate_author.json", original)
    before = exp.native.load_model

    def load(spec, device):
        if "runtime_mode" not in spec:
            return before(spec, device)
        if spec != receipt["model"] | {"runtime_mode": spec["runtime_mode"]}:
            raise ValueError("Independent route model recipe inconsistent with physical weights")
        return exp.load_artifact(receipt, device, spec["runtime_mode"])

    with (
        patch.multiple(evaluator.exp, REPORT=exp.REPORT, WORK=exp.WORK, LOCK=exp.LOCK),
        patch.multiple(evaluator, LOCK=blind.LOCK, SEED=blind.SEED),
        patch.object(exp.native, "load_model", load),
    ):
        if summarize:
            evaluator.summarize(trial.read(blind.LOCK))
        else:
            evaluator.run(plan, trial.read(blind.LOCK), roles, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "summarize"))
    cli.add_argument("--device", default="cuda:4")
    cli.add_argument("--roles", nargs="+", default=evaluator.ROLES, choices=evaluator.ROLES)
    args = cli.parse_args()
    plan = exp.freeze()
    frozen = freeze(plan)
    print("budgeted router independent lock", io.sha(LOCK), frozen["panel_sha256"], flush=True)
    if args.action != "freeze":
        execute(plan, args.device, args.roles, args.action == "summarize")
