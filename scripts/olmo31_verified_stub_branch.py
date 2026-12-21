"""Extend verified body substitutions to the recipient's emitted incomplete stubs."""

import argparse
import ast
import fcntl
import re
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import olmo31_verified_program_branch as branch
from scripts.ifeval_run import sha, write_json

REPORT = branch.REPORT.with_name("olmo31_verified_stub_branch")
WORK = branch.WORK.with_name(REPORT.name)
LOCK, CASES = REPORT / "protocol.json", WORK / "development_cases.json"
IDENTITY = REPORT / "extension.json"
ORIGINAL = branch.edited_path
ROOT_WORK = branch.validation.native.official.linear.WORK.parent
OPENER = re.compile(r"\A\s*```python[^\S\n]*\n")
READ = branch.READ


def stub_header(text, entry, arglist):
    """Take the longest original line boundary with only a signature/docstring/comments."""
    opened = OPENER.match(text)
    if not opened:
        return None
    old = text[opened.end():]
    end = old.find("\n```")
    if end >= 0:
        old = old[:end]
    lines = old.splitlines(keepends=True)
    expected = ast.parse("def f(" + arglist + "):\n    pass").body[0].args
    for n in range(len(lines), 0, -1):
        tender = "".join(lines[:n])
        if not tender.endswith("\n"):
            tender += "\n"
        try:
            node = ast.parse(tender + "    pass\n").body
        except SyntaxError:
            continue
        funcs = [d for d in node if isinstance(d, ast.FunctionDef) and d.name == entry]
        if len(funcs) != 1 or ast.dump(funcs[0].args) != ast.dump(expected):
            continue
        f = funcs[0]
        if f.decorator_list or not isinstance(f.body[-1], ast.Pass):
            continue
        before_pass = f.body[:len(f.body)-1]
        if before_pass and (len(before_pass) != 1 or ast.get_docstring(f, clean=False) is None):
            continue
        return text[:opened.end()] + tender
    return None


def branchable(tok, raw, case, reference):
    initial, reason = ORIGINAL(tok, raw, case, reference)
    if initial or raw["correct"] or reason == "signature_incompatible":
        return initial, reason
    text = tok.decode(raw["tokens"], skip_special_tokens=False)
    entry, args, body = reference
    header = stub_header(text, entry, args)
    if header is None:
        return None, "no_recoverable_exact_signature_or_stub"
    full = header + body.rstrip() + "\n```"
    if not branch.validation.fmt.matching_format("fenced", full) or not all(
        branch.validation.native.official.judge("code_closed", case, full)["correct"] for _ in range(3)
    ):
        return None, "body_after_stub_not_verified"
    new = branch.witness_ids(tok, full)
    pivot = branch.first_divergence(raw["tokens"], new)
    end = len(full)-len("\n```")
    spans = tok.encode(full, add_special_tokens=False).offsets
    if pivot >= len(spans) or spans[pivot][1] <= len(header):
        return None, "first_fork_not_body"
    body_slots = sum(b <= end for _, b in spans[pivot:])
    if body_slots < 4:
        return None, "body_half_too_short"
    cap = pivot+body_slots//2
    return {"case": case, "reference_tokens": new[:cap], "pivot": pivot, "last_observable_body_token": cap-1,
            "old": {k: raw[k] for k in ("id", "tokens", "finish", "correct", "strict", "strict_format")}}, None


def isolated_settings():
    return patch.multiple(branch, WORK=WORK, REPORT=REPORT, LOCK=LOCK, CASES=CASES, edited_path=branchable)


def freeze():
    baseline_plan = branch.freeze()
    with isolated_settings():
        plan = branch.freeze()
    new = {"protocol_sha256": sha(LOCK), "program_branch_source_sha256": sha(Path(branch.__file__)),
           "stub_extension_source_sha256": sha(Path(__file__)), "untouched_preliminary_protocol_sha256": sha(branch.LOCK),
           "overall_fixed_parent": plan["parent"], "original_hash": baseline_plan["cases_sha256"],
           "scope": "Previously released code only. Extend syntax-valid replacements with compiler-verified "
                    "emitted headers from incomplete stubs. Preserve the emitted signature and any full "
                    "docstring or comments. Append only an exact verified reference function body. No "
                    "labels from either fresh code bank. Keep original physical B8, dose, and half-body cap."}
    if IDENTITY.exists() and READ(IDENTITY) != new:
        raise ValueError("The incomplete-stub extension changed")
    if not IDENTITY.exists():
        write_json(IDENTITY,new)
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", *branch.VIEWS, "report"))
    p.add_argument("--gpu", type=int, choices=(2,3), default=2)
    args = p.parse_args()
    data = freeze()
    with isolated_settings():
        if args.stage == "freeze":
            print(IDENTITY, sha(IDENTITY), flush=True)
        elif args.stage == "report":
            branch.compare()
        else:
            torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32 = False
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            with (ROOT_WORK / f"cuda{args.gpu}.lease").open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                branch.probe(data, args.stage, device)
