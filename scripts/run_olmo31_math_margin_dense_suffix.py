"""Repeat the frozen margin test at every mathematical position of the same solutions."""

import argparse
import unicodedata
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import audit_olmo31_rational_branch_scout as heldout
from scripts import capture_olmo31_math_margin_ffn as sparse
from scripts import fit_olmo31_math_margin_ffn as fit
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts.ifeval_run import sha, verify, write_json

REPORT = sparse.REPORT / "all_math_suffix"
WORK = sparse.WORK / "all_math_suffix"
LOCK = REPORT / "protocol.json"
COHORT = REPORT / "cases.json"
read = sparse.read


def neutral(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def freeze():
    if LOCK.exists():
        protocol = read(LOCK)
        for path, digest in protocol["files"].items():
            verify(Path(path), digest)
        return protocol
    source = sparse.checked()
    teacher_cases = trial.old_guard.checked()
    external = heldout.checked()
    fit_questions = {neutral(row["question"]) for row in teacher_cases["cases"]["math"]}
    heldout_questions = {neutral(row["question"]) for row in external["cases"]}
    if fit_questions & heldout_questions:
        raise ValueError("Teacher-forced fitting and independent native math cases overlap")
    tokenizer = Tokenizer.from_file(source["tokenizer"])
    all_ids = {
        token for row in teacher_cases["cases"]["math"] for token in row["input"][min(row["positions"]) + 1:]
    }
    selected = {token for token in all_ids if sparse.MATH_TOKEN.search(
        tokenizer.decode([token], skip_special_tokens=False)
    )}
    math = []
    total_by_subset = dict(fit=0, shadow=0)
    for row in teacher_cases["cases"]["math"]:
        # The original first supervised position predicts the first solution token.
        candidate = [i for i in range(min(row["positions"]), len(row["input"]) - 1)
                     if row["input"][i + 1] in selected]
        if not candidate:
            raise ValueError("An existing mathematical reference has no arithmetic suffix state")
        math.append(row | {"positions": candidate})
        total_by_subset[row["subset"]] += len(candidate)
    expanded = teacher_cases | {"cases": {"code": teacher_cases["cases"]["code"], "math": math}}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(COHORT, expanded)
    inputs = (
        Path(__file__), Path(sparse.__file__), Path(fit.__file__), sparse.LOCK, fit.LOCK, heldout.LOCK,
        trial.old_guard.LOCK, COHORT,
    )
    protocol = source | {
        "files": source["files"] | {str(path): sha(path) for path in inputs},
        "semantic_math_ids": sorted(selected),
        "data": "Use exactly the previous 48 reference texts and original fit/shadow assignment. Preserve "
                "the original ancestor prompt in all model forwards. Observe every arithmetic-suffix next-token "
                "position instead of discarding states between uniformly sampled positions; keep the original "
                "per-case cap for final fit, three-way teacher margin/rank, code guards, and all numeric gates.",
        "arithmetic_positions_by_subset": total_by_subset, "heldout_protocol_sha256": sha(heldout.LOCK),
    }
    write_json(LOCK, protocol)
    print("Dense reference positions frozen", total_by_subset, sha(LOCK), flush=True)
    return protocol


def stage(action, role, device):
    protocol = freeze()
    prior = read(COHORT)
    with (
        patch.object(trial.old_guard, "checked", lambda: prior),
        patch.multiple(sparse, REPORT=REPORT, WORK=WORK, LOCK=LOCK, checked=lambda: protocol),
        patch.multiple(fit, REPORT=REPORT, WORK=WORK, LOCK=REPORT / "fit_protocol.json", FIT=REPORT / "fit.json",
                       CHECKPOINTS=REPORT / "checkpoints.json", SHADOW=REPORT / "shadow.json"),
    ):
        if action == "capture":
            sparse.capture(role, device)
        elif action == "fit":
            fit.fit(device)
        elif action == "shadow":
            fit.shadow(role, device)
        else:
            fit.score_shadow()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("freeze")
    for name, roles in (("capture", sparse.ROLES), ("shadow", fit.VARIANTS)):
        sub = commands.add_parser(name)
        sub.add_argument("role", choices=roles)
        sub.add_argument("device")
    commands.add_parser("fit").add_argument("device")
    commands.add_parser("score")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        stage(args.action, getattr(args, "role", None), getattr(args, "device", None))
