"""Keep a complete native code token when its extra suffix is only whitespace."""

import argparse
import re
from pathlib import Path

from drydistill.code_test import check
from scripts import tf_opd_code31_reference as ref
from scripts.ifeval_run import sha, verify


ORIGINAL_FIT = ref.FIT
ORIGINAL_SHA256 = "a407f93c51faf35c983ec6a773c67ed9878271a28f4322ed57f32ef0a256f915"
REPAIRED_FIT = ref.REPORT / "fit_verified.json"
original_program = ref.verified_code_completion
original_fixed = ref.fixed


def verified_code_completion(row, tests, tokenizer):
    previous = original_program(row, tests, tokenizer)
    if previous:
        return previous
    visible = re.split(r"\n(?:assert |# Example|if __name__|print\(|\x60\x60\x60)", row["text"], maxsplit=1)[0]
    for count in range(len(row["generated"]), 0, -1):
        prefix = row["generated"][:count]
        text = tokenizer.decode(prefix, skip_special_tokens=False)
        if text.rstrip() == visible.rstrip() and check(text, tests) == "pass":
            return prefix
    return ()


def fixed(path, value):
    if path == REPAIRED_FIT:
        kept = [r["row"]["id"] for r in value["inputs"]["code"]]
        old = ref.read_json(ORIGINAL_FIT)
        original_ids = [r["row"]["id"] for r in old["inputs"]["code"]]
        if set(kept) - set(original_ids) != {"mbpp-author-train-682"} or not set(original_ids) <= set(kept):
            raise ValueError("The boundary fix must change only the independently identified token")
        if old["inputs"]["math31"] != value["inputs"]["math31"]:
            raise ValueError("The pairing must preserve all selected Math trajectories")
        value["checksums"] |= {str(Path(__file__)): sha(__file__), str(ORIGINAL_FIT): ORIGINAL_SHA256}
        value["boundary_repair"] = {"row": "mbpp-author-train-682", "verified_prefix_tokens": 28,
            "padding": "The last code token contains closing parentheses and one extra trailing newline.",
            "extra_attempts": 0, "same_minimum_per_domain": True}
    original_fixed(path, value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "capture", "part", "join", "score"))
    parser.add_argument("--role", choices=ref.ROLES[:2])
    parser.add_argument("--part", type=int, choices=(0, 1))
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    args = parser.parse_args()
    verify(ORIGINAL_FIT, ORIGINAL_SHA256)
    ref.FIT = REPAIRED_FIT
    ref.verified_code_completion = verified_code_completion
    ref.fixed = fixed
    if args.action == "fit":
        ref.freeze_fit()
    elif args.action == "capture":
        if args.role is None:
            parser.error("capture requires a teacher role")
        ref.bind()
        ref.capture.capture(args.role, args.device)
    elif args.action == "part":
        if args.part is None:
            parser.error("part requires a partition number")
        ref.bind()
        ref.export.solve_part(args.part, args.device)
    elif args.action == "join":
        ref.join()
    else:
        ref.score()
