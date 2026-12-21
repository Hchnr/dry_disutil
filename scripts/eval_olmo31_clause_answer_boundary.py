"""Test an output boundary on the original models and the frozen output-row artifact."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_clause_without_seed as base
from scripts.ifeval_run import sha, verify, write_json

REPORT = base.REPORT / "answer_boundary"
WORK = base.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
ROLES = ("fusion_parent", "fusion_unrestricted", "math31", "code31")
READ = base.READ


def freeze():
    parent, prior = base.freeze()
    evaluation = base.shared.state.ladder.evaluation
    fitted = evaluation.spec_for(parent, "fusion_unrestricted")
    parent = parent | {"fixed": parent["fixed"] | {"fusion_unrestricted": fitted}}
    if LOCK.exists():
        p = READ(LOCK)
        for f, digest in p["pins"].items():
            verify(Path(f), digest)
        verify(ROWS, p["rows_sha256"])
        return parent, p
    tok = Tokenizer.from_file(str(Path(fitted["path"]) / "tokenizer.json"))
    cases = {}
    for cohort, rows in READ(base.ROWS).items():
        cases[cohort] = {}
        for arm in ("original", "direct"):
            proposed = []
            for q in rows[arm]:
                prompt = q["prompt"] + " \n\n"
                ids = tok.encode(prompt, add_special_tokens=False).ids
                if ids[:len(q["input_ids"])] != q["input_ids"] or len(ids) <= len(q["input_ids"]):
                    raise ValueError("Adding the answer boundary must preserve every original prompt token")
                if len(ids) > prior["shape"][cohort]["prompt_width"]:
                    raise ValueError("The appended boundary changed the registered batch shape")
                suffix = tok.decode(ids[len(q["input_ids"]):], skip_special_tokens=False)
                if suffix != " \n\n":
                    raise ValueError("The added positions must be the exact empty answer separator")
                proposed.append(q | {"prompt": prompt, "input_ids": ids})
            cases[cohort][f"{arm}_break"] = proposed
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    base.shared.state.ladder.PAIR.SAVE(ROWS, cases)
    files = (Path(__file__), Path(base.__file__), base.LOCK, base.ROWS,
             evaluation.LOCK, evaluation.fit.REPORT / "fusion.json")
    p = {"pins": {str(f): sha(f) for f in files}, "rows_sha256": sha(ROWS), "shape": prior["shape"],
         "scope": "Append a space and two newline characters as one native token to each of the two frozen prompts. "
                  "No declaration, code or response is injected. Evaluate the fixed physical output-row "
                  "artifact alongside both intact teachers and its unchanged fusion anchor.",
         "models": {role: parent["fixed"][role] for role in ROLES}}
    write_json(LOCK, p)
    return parent, p


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    parent, plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        graph_lease = base.shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with graph_lease.open("a") as handle, patch.multiple(base, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
            fcntl.flock(handle, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            base.run(parent, plan, args.role, device)
