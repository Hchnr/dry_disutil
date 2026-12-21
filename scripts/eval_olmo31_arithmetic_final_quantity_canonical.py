"""Same mathematical requests with the previously validated canonical instruction."""

import argparse
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import audit_olmo31_arithmetic_final_quantity_policy as main
from scripts.ifeval_run import sha, verify, write_json

REPORT=main.REPORT/"canonical_prompt"
WORK=main.WORK/"canonical_prompt"
LOCK,BOOK=REPORT/"protocol.json",WORK/"cases.json"
TEMPLATE=("Solve the following math problem step by step. Give the exact final value on "
          "a separate line headed Answer:.\n\n{}\n")


def freeze():
    if LOCK.exists():
        p=main.READ(LOCK)
        verify(BOOK,p["cases_sha256"])
        for f,d in p["pins"].items():
            verify(f,d)
        return p
    p=main.freeze()
    original=main.READ(main.BOOK)
    toks=[Tokenizer.from_file(str(Path(v["path"])/"tokenizer.json")) for v in p["models"].values()]
    rows=[]
    for q in original["ordinary"]["dev"]:
        text=TEMPLATE.format(q["question"])
        ids=toks[0].encode(text,add_special_tokens=False).ids
        if ids==q["input_ids"] or any(t.encode(text,add_special_tokens=False).ids!=ids for t in toks):
            raise ValueError("Canonical comparison requires different but equally shared prompt coordinates")
        rows.append(q | {"prompt":text,"input_ids":ids})
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    main.PRIVATE(BOOK,original | {"ordinary":original["ordinary"] | {"dev":rows}})
    p=p | {"parent_protocol_sha256":sha(main.LOCK),
           "pins":p["pins"] | {str(x):sha(x) for x in (Path(__file__),main.LOCK,main.BOOK,
                               main.REPORT/"math31_ordinary.json",main.REPORT/"code_ordinary.json")},
           "cases_sha256":sha(BOOK),
           "scope":"After observing empty-answer behavior, a development-only rerun changes the instruction "
                   "to the previously fixed standard form. The same questions, hidden answers, physical B8 "
                   "shape, greedy arithmetic scorer and natural completion budget remain paired. "
                   "The untouched confirmation prompts are not run through either instruction."}
    write_json(LOCK,p)
    print("Canonical instruction pinned",len(rows),sha(LOCK),flush=True)
    return p


def aggregate():
    with patch.multiple(main,REPORT=REPORT,WORK=WORK,LOCK=LOCK,BOOK=BOOK):
        p=main.freeze()
        rows={q["id"]:q for q in main.READ(BOOK)["ordinary"]["dev"]}
        base={r:main.load(r,"ordinary",p) for r in main.ROLES}
    original=main.freeze()
    edits={}
    t={r:Tokenizer.from_file(str(Path(p["models"][r]["path"])/"tokenizer.json")) for r in main.ROLES}
    for r,data in base.items():
        old=main.load(r,"ordinary",original)
        if data.keys()!=old.keys():
            raise ValueError("Question IDs do not pair across format-only control")
        entries={}
        for key,ob in data.items():
            before=old[key]
            a,b=[tok["strict"] for tok in (before,ob)]
            entries[key]={"alternative":rows[key]["alternative"],
                          "ordinary_strict":a,"canonical_strict":b,
                          "ordinary_empty_answer_eos":before["finish"]=="eos"
                          and t[r].decode(before["tokens"],skip_special_tokens=False).strip()=="Answer:",
                          "canonical_empty_answer_eos":ob["finish"]=="eos"
                          and t[r].decode(ob["tokens"],skip_special_tokens=False).strip()=="Answer:",
                          "ordinary_explicit_alternate":before["explicit_answer"]==rows[key]["alternative"],
                          "canonical_explicit_alternate":ob["explicit_answer"]==rows[key]["alternative"]}
        edits[r]={"n":len(entries),"strict_gains":sum(q["canonical_strict"] and not q["ordinary_strict"] for q in entries.values()),
                  "strict_losses":sum(q["ordinary_strict"] and not q["canonical_strict"] for q in entries.values()),
                  "counts":{k:sum(q[k] for q in entries.values()) for k in next(iter(entries)) if k!="alternative"},
                  "rows":entries}
    write_json(REPORT/"prompt_comparison.json",{"protocol":sha(LOCK),"roles":edits})
    print({r:{k:v for k,v in x.items() if k!="rows"} for r,x in edits.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","native","select","cross","score","aggregate"))
    cli.add_argument("--role",choices=main.ROLES)
    cli.add_argument("--device",default="cuda:0")
    args=cli.parse_args()
    freeze()
    if args.action=="aggregate":
        aggregate()
    elif args.action!="freeze":
        with patch.multiple(main,REPORT=REPORT,WORK=WORK,LOCK=LOCK,BOOK=BOOK):
            if args.action=="native":
                main.ordinary(args.role,args.device)
            elif args.action=="select":
                main.ordinary_select()
            elif args.action=="cross":
                main.ordinary_cross(args.device)
            else:
                main.report_ordinary()
