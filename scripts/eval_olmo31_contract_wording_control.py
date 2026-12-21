"""Replay equivalent complete-program instructions on the same new function IDs."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_output_contract as prior
from scripts.ifeval_run import sha, verify, write_json

REPORT = prior.REPORT / "wording_control"
WORK = prior.WORK / REPORT.name
LOCK, ROWS = REPORT/"protocol.json", WORK/"rows.json"
ROLES = ("math31", "code31", "math_forward")
READ = prior.READ


def freeze():
    p = prior.freeze()
    if LOCK.exists():
        data = READ(LOCK)
        for name, digest in data["pins"].items():
            verify(name, digest)
        verify(ROWS, data["rows_sha256"])
        return p | {"shape": data["shape"]}
    clauses = READ(prior.transplant.boundary.base.shared.state.clause.LOCK)
    letter = "{stub}\nGive the finished definition as a single Markdown code block with language python."
    stem = "Implement the Python function described in this specification."
    forms = {
        "fresh_matched": stem + "\n\n{stub}\nDeliver the complete implementation in one fenced Python block. "
                                "Leave everything outside it empty.",
        "fresh_no_empty_cue": stem + "\n\n{stub}\nDeliver the complete implementation in one fenced Python block. "
                                      "Do not write commentary before or after the block.",
        "legacy_grader": clauses["original_sentence"] + "\n\n" + letter,
        "legacy_direct": clauses["neutral_sentence"] + "\n\n" + letter,
    }
    vocab = Path(p["models"]["math_forward"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(vocab))
    source = READ(prior.ROWS)["fresh"]["fenced_break"]
    cases = {}
    for style, fmt in forms.items():
        local = []
        for old in source:
            text = fmt.format(stub=old["question"])
            text_ids = tok.encode(text, add_special_tokens=False).ids
            ids = tok.encode(text + prior.BREAK, add_special_tokens=False).ids
            if ids[:-1] != text_ids:
                raise ValueError("The single-token answer separator changed")
            if style == "fresh_matched" and ids != old["input_ids"]:
                raise ValueError("The new run does not reproduce the original control")
            local.append({**old, "prompt": text+prior.BREAK, "input_ids": ids})
        cases[style] = local
    width = (max(len(q["input_ids"]) for view in cases.values() for q in view)+63)//64*64
    cap = p["shape"]["fresh"]["cap"]
    shape = {"fresh": {"prompt_width":width, "cap":cap, "context":(width+cap+127)//128*128}}
    if shape["fresh"] != p["shape"]["fresh"]:
        raise ValueError("The wording-control set changed the fixed native processing shape")
    files = (Path(__file__), prior.LOCK, prior.ROWS, vocab, prior.transplant.boundary.base.shared.state.clause.LOCK)
    report = {"pins": {str(f): sha(f) for f in files}, "shape": shape, "scope":
              "Same presealed new functions, assertions, separator ID, roles and native shape. Repeat the "
              "prospective wording, replace its final no-extraneous-text clause, and replay both exact "
              "older successful instructions. This analysis is diagnostic after the prospective wording "
              "result; it does not select or fit a new deployment artifact."}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    prior.SAVE(ROWS, {"fresh": cases})
    write_json(LOCK, report | {"rows_sha256": sha(ROWS)})
    return p | {"shape": shape}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *ROLES))
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    p = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        lease = prior.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle, patch.multiple(prior, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
            fcntl.flock(handle, fcntl.LOCK_EX)
            d = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(d)
            torch.backends.cuda.matmul.allow_tf32 = False
            prior.run(p, args.role, d, ["fresh"], False)
