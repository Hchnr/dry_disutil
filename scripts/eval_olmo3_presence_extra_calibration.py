"""Run a small separately frozen calibration expansion without opening prospective scores."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_presence_late_teacher as late
from scripts import eval_olmo3_presence_teacher_frontier as primary
from scripts import olmo3_presence_transfer_extension as author
from scripts.ifeval_run import sha, verify, write_json


prior = primary.prior
REPORT, WORK = primary.REPORT/"extra_calibration",primary.WORK/"extra_calibration"
LOCK, BASE, TEACHER, RELEASE = (REPORT/f"{name}.json" for name in (
    "protocol","adapt_native_receipt","adapt_teacher_receipt","adapt_release_receipt"))
CASES = WORK/"cases.json"


def freeze():
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(CASES,plan["case_sha256"])
        return plan
    original = primary.freeze()
    exact = primary.saved(primary.RELEASE)
    before = primary.saved(late.OUT)
    if len(set(exact["distinct_both_shape_successes"])|set(before["distinct_both_shape_successes"]))>=2:
        raise ValueError("An additional round is allowed only if fixed original calibration has insufficient coverage")
    inventory = [*prior.READ(primary.CAL),*prior.READ(primary.HOLD)]
    ids = {r["id"] for r in inventory}
    names = {r["function"] for r in inventory}
    texts = {primary.normalize(r["question"]) for r in inventory}
    tok = Tokenizer.from_file(str(Path(original["model"]["path"])/"tokenizer.json"))
    rows = []
    for case in author.panel():
        row = {k:v for k,v in case.items() if k!="oracle"}
        identity = primary.normalize(row["question"])
        if row["id"] in ids or row["function"] in names or identity in texts:
            raise ValueError(f"Expanded calibration overlap at {row['id']}")
        if not primary.scoring.source.panel.program_score(row,primary.FENCE+"python\n"+case["oracle"]+"\n"+primary.FENCE)[0]:
            raise ValueError(f"Could not validate author fixture {row['id']}")
        ids.add(row["id"])
        names.add(row["function"])
        texts.add(identity)
        prompt = primary.source.prior.code_prompt(row)
        rows.append(row|{"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids})
    if Counter(r["stratum"] for r in rows)!={"presence":6,"structural":2}:
        raise ValueError("Expanded calibration set is incomplete")
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    primary.scoring.source.fixed.reserved.write_private(CASES,rows)
    files = (Path(__file__),Path(author.__file__),Path(primary.__file__),primary.LOCK,primary.RELEASE,late.OUT)
    plan = original | {"pins":{str(p):sha(p) for p in files},"case_sha256":sha(CASES),"teachers":["code31"],
                       "original_prospective_case_hash":original["case_files"][str(primary.HOLD)],
                       "scope":"After a confirmed copy-before-update source, add exactly eight calibration procedures "
                               "with explicit copy/state/output controls. Do not score or change the original "
                               "prospective programs. Reuse exact original strict chooser and top-eight/3-logit "
                               "release constraints. Code3.1 chosen only from original calibration. Limit the "
                               "extension to this one registered batch of new calibration cases."}
    write_json(LOCK,plan)
    return plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","all"))
    args = cli.parse_args()
    plan = freeze()
    if args.stage=="freeze":
        print(LOCK,flush=True)
        return
    with patch.multiple(primary,LOCK=LOCK,WORK=WORK,CAL=CASES,BASE=BASE,TEACHER=TEACHER,RELEASE=RELEASE):
        with prior.gpu_lease(plan["gpu"]) as device:
            torch.set_float32_matmul_precision("highest")
            primary.base(plan,device)
            primary.teach(plan,device)
            result=primary.release(plan,device)
    print({key:len(value) for key,value in result.items()},flush=True)


if __name__=="__main__":
    main()
