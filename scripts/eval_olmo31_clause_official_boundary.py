"""Evaluate the frozen output-row artifact under two public program wordings."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_clause_answer_boundary as boundary
from scripts.ifeval_run import sha, verify, write_json

REPORT = boundary.REPORT / "official_pair"
WORK = boundary.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
READ = boundary.READ
EVAL = boundary.base.shared.state.ladder.evaluation
PANEL = "official"
NEW = ("original_break", "direct_break")


def freeze():
    parent, bp = boundary.freeze()
    if LOCK.exists():
        p = READ(LOCK)
        for f, digest in p["pins"].items():
            verify(Path(f), digest)
        verify(ROWS, p["rows_sha256"])
        return parent, p
    tok = Tokenizer.from_file(str(Path(parent["fixed"]["math31"]["path"]) / "tokenizer.json"))
    clause = READ(boundary.base.shared.state.clause.LOCK)
    stems = (clause["original_sentence"], clause["neutral_sentence"])
    original = EVAL.prompts(PANEL)["code_closed"]
    cases = {}
    for label, stem in zip(NEW, stems, strict=True):
        formatted = []
        for q in original:
            prompt = (stem + "\n\n" + q["question"]
                      + "\nGive the finished definition as a single Markdown code block with language python.")
            ids = tok.encode(prompt, add_special_tokens=False).ids
            text = prompt + " \n\n"
            separated = tok.encode(text, add_special_tokens=False).ids
            if separated[:len(ids)] != ids or tok.decode(separated[len(ids):]) != " \n\n":
                raise ValueError("The separator changed the original input IDs")
            formatted.append(q | {"input_ids": separated, "prompt": text})
        cases[label] = formatted
    for lhs, rhs in zip(cases[NEW[0]], cases[NEW[1]], strict=True):
        k = clause["prefix_tokens"]
        if lhs["id"] != rhs["id"] or lhs["input_ids"][k:] != rhs["input_ids"][k:]:
            raise ValueError("Public code prompts do not have matching suffix coordinates")
    paths = (Path(__file__), Path(boundary.base.__file__), boundary.LOCK, EVAL.LOCK,
             EVAL.native.LOCK, EVAL.native.ROWS)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    boundary.base.shared.state.ladder.PAIR.SAVE(ROWS, {PANEL: cases})
    width = (max(len(q["input_ids"]) for arm in cases.values() for q in arm)+63)//64*64
    cap = 1024
    shape = {"prompt_width": width, "cap": cap, "context": (width+cap+127)//128*128}
    p = {"pins": {str(f): sha(f) for f in paths}, "rows_sha256": sha(ROWS), "shape": {PANEL: shape},
         "models": bp["models"], "draws": 30000, "seed": 48319,
         "scope": "Use the existing deduplicated public complement. Freeze both wordings and compare "
                  "all four physical checkpoints. Reuse exact archived math and signature scores. "
                  "Weight formats equally in each domain and each domain equally. Recompute the "
                  "best intact teacher on the same resampled questions for both teachers."}
    write_json(LOCK, p)
    return parent, p


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *boundary.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    parent, plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        graph_lease = boundary.base.shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with graph_lease.open("a") as handle, patch.multiple(
            boundary.base, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS
        ):
            fcntl.flock(handle, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            boundary.base.run(parent, plan, args.role, device)
