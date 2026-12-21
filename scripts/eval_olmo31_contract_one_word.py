"""Replace just one token of the no-surrounding-text instruction."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_output_contract as base
from scripts.ifeval_run import sha, verify, write_json

REPORT = base.REPORT / "one_word_control"
WORK = base.WORK / REPORT.name
LOCK, ROWS = REPORT/"protocol.json", WORK/"rows.json"
ROLES = ("math_forward", "math31", "code31")
ALTERNATIVES = ("blank", "untouched")
READ = base.READ


def freeze():
    p = base.freeze()
    if LOCK.exists():
        saved = READ(LOCK)
        for path, digest in saved["pins"].items():
            verify(path, digest)
        verify(ROWS, saved["rows_sha256"])
        return p
    root = Path(p["models"]["math_forward"]["path"])
    tok = Tokenizer.from_file(str(root/"tokenizer.json"))
    original = READ(base.ROWS)["fresh"]["fenced_break"]
    by_word, changes = {}, {}
    for word in ALTERNATIVES:
        examples = []
        for q in original:
            prompt = q["prompt"].replace("Leave everything outside it empty.", f"Leave everything outside it {word}.")
            ids = tok.encode(prompt, add_special_tokens=False).ids
            edited = [(i,a,b) for i,(a,b) in enumerate(zip(q["input_ids"], ids, strict=True)) if a!=b]
            if len(edited)!=1 or ids[-1]!=q["input_ids"][-1]:
                raise ValueError("Each instruction must change one and only one non-boundary token")
            signature = edited[0][1:]
            if changes.setdefault(word, signature) != signature:
                raise ValueError("The one-token edit must have the same ID pair for every task")
            examples.append({**q, "prompt":prompt, "input_ids":ids})
        by_word[word] = examples
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    base.SAVE(ROWS, {"fresh":by_word})
    files = (Path(__file__), base.LOCK, base.ROWS, root/"tokenizer.json")
    write_json(LOCK, {"pins": {str(f):sha(f) for f in files}, "rows_sha256": sha(ROWS),
                      "changed_token_ids": changes, "scope": "Same first instruction, task IDs, tests, "
                      "entire response contract, answer-separator ID, model and decoder. Replace the "
                      "single word empty only. This is a follow-up of the locked format sensitivity, "
                      "not an intervention used to fit or select a new checkpoint."})
    return p


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *ROLES))
    cli.add_argument("--gpu", type=int, default=2)
    cfg = cli.parse_args()
    plan = freeze()
    if cfg.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        lease = base.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{cfg.gpu}.lease"
        with lease.open("a") as handle, patch.multiple(base, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
            fcntl.flock(handle, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{cfg.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            base.run(plan, cfg.role, device, ["fresh"], False)
