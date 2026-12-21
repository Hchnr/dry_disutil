"""Supplement the fixed rank-512 result with the original complete English utility gate."""

import argparse
from pathlib import Path

from score_qwen15b_multilingual_ffn import formal
from score_qwen15b_rank512_subspace import ARM, REPORT, WORK, hash_weight, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save


def run(args):
    sources = (args.report / "plan.json", args.report / "construction.json",
               args.report / "recent_confirmation/decision.json", args.report / "independent/decisions.json")
    plan, physical, latest, independent = map(read, sources)
    if latest["all_teacher_upper_percent_le_2"] or independent["passed"]:
        raise ValueError("This supplemental protocol is for the already-recorded strict-failure result")
    record = {"checkpoint_and_prior_decisions": {str(source): sha256(source) for source in sources},
              "fixed_checkpoint": str(args.work / ARM),
              "device": args.device, "evaluation": "Original complete WikiText-2 and 14,256 choices, "
              "as a supplemental diagnostic after strict English/C4 failure on the already-frozen entity",
              "score_source": sha256(__file__), "unchanged_bootstrap": True, "artifact_can_be_reselected": False}
    lock = args.report / "supplemental_general_protocol.json"
    if lock.exists() and read(lock) != record:
        raise ValueError("The fixed original-quality supplemental evaluation changed")
    if not lock.exists():
        save(lock, record)
    if physical["plan_sha256"] != sha256(sources[0]) or any(hash_weight(args.work / ARM / name) != h
                                                           for name,h in physical["files"][ARM].items()):
        raise ValueError("Changed one physically verified weight component")
    formal(args, {**plan, "old_language": plan["rank1024_historical_english"]}, physical, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", default="cuda:7", choices=("cuda:7",))
    run(parser.parse_args())
