"""Test literal operator tokens from disjoint verified teacher arithmetic traces."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import olmo3_matched_arithmetic_plan_action as archived
from scripts.ifeval_run import sha, verify, write_json

TRIAL, BENCH = archived.TRIAL, archived.BENCH
REPORT = TRIAL.REPORT / "literal_arithmetic_plan_action"
WORK = TRIAL.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
OUT = REPORT / "outcome.json"
QUOTA = 2


def item(tok,q,operation,flip):
    source,foil=operation["operator"],operation["foil_operator"]
    shown=(foil,source) if flip else (source,foil)
    prompt=("Choose the arithmetic operation for the indicated calculation, then finish the whole word problem. "
            f"Start with just one symbol, either {shown[0]} or {shown[1]}. Give a short calculation, then write "
            "the exact final numerical value as Answer: <number> and stop.\n\n"
            f"{q['question'].strip()}\n\nStarting calculation: {operation['a']} [operation] {operation['b']}\nOperation:\n")
    ids=tok.encode(prompt,add_special_tokens=False).ids
    choices={k:tok.encode(k,add_special_tokens=False).ids for k in (source,foil)}
    if any(len(v)!=1 or tok.encode(prompt+k,add_special_tokens=False).ids!=ids+v for k,v in choices.items()):
        raise ValueError("The source and foil must be equally sized single literal operations")
    return {k:q[k] for k in ("id","question","gold","author_row_index")}|{
        "prompt":prompt,"input_ids":ids,"source_label":source,"source_token":choices[source][0],"foil_token":choices[foil][0],
        "source_operation":operation,"presentation_order":shown}


def freeze():
    if LOCK.exists():
        plan=BENCH.read(LOCK)
        for name,digest in plan["pins"].items():
            verify(Path(name),digest)
        return plan
    past=archived.reopen()
    receipt=BENCH.read(archived.FIT)
    verify(archived.LOCK,receipt["protocol_sha256"])
    if receipt["independent_opened"]:
        raise ValueError("Independent A/B evaluation unexpectedly opened before archive freeze")
    source=BENCH.read(archived.memo.SOURCE)
    verify(archived.memo.ARCHIVE,source["protocol_sha256"])
    table=BENCH.read(archived.memo.ARCHIVE)
    earlier=BENCH.read(TRIAL.LOCK)
    phase=BENCH.read(archived.memo.LOCK)
    native_middle=BENCH.read(archived.rank.LOCK)
    previous=past["archive_support"]+earlier["support"]+[r["case"] for r in phase["supports"]]+native_middle["math_eval"]
    blocked={BENCH.gsm.rate.diag.words(q["question"]) for q in previous}
    receiver=past["receiver"]
    vocab=Path(receiver["path"])/"tokenizer.json"
    verify(vocab,receiver["files"]["tokenizer.json"])
    tok=Tokenizer.from_file(str(vocab))
    raw={r["id"]:r for r in source["rows"] if r["strict"] and r["finish"]=="eos"}
    choices=[]
    for q in table["cases"]:
        reference=raw.get(q["id"])
        if reference is None or str(reference["answer"])!=q["gold"] or BENCH.gsm.rate.diag.words(q["question"]) in blocked:
            continue
        op=archived.candidate_operation(q["question"],archived.memo.argument.indexed_equations(reference["text"]),q["gold"])
        if op:
            choices.append((q,op))
    chosen=[]
    for group,operator in enumerate(("+","-","*","/")):
        matching=sorted((x for x in choices if x[1]["operator"]==operator),key=lambda x:archived.order("disjoint-literal",x[0]["id"]))
        if len(matching)<QUOTA:
            raise ValueError(f"Disjoint source proofs cannot fill the frozen literal quota for {operator}")
        chosen.extend(item(tok,q,op,bool((i+group)%2)) for i,(q,op) in enumerate(matching[:QUOTA]))
    if {q["id"] for q in chosen}&{q["id"] for q in past["archive_support"]}:
        raise ValueError("Literal diagnosis overlaps the A/B archive")
    deps=(Path(__file__),Path(archived.__file__),Path(archived.PROOF.__file__),Path(archived.memo.argument.__file__),
          archived.LOCK,archived.FIT,archived.memo.ARCHIVE,archived.memo.SOURCE,TRIAL.LOCK,archived.memo.LOCK,
          archived.rank.LOCK,BENCH.JOINT,vocab)
    result={"pins":{str(p):sha(p) for p in deps},"receiver":receiver,"archive_support":chosen,"cap":past["cap"],
            "stops":past["stops"],"max_competitive_gap":past["max_competitive_gap"],"quota_per_operation":QUOTA,
            "scope":"Disjoint eight-case archive, two certified teacher choices per literal +,-,*,/. Balance alternate symbol "
                    "presentation within each operator and device. Use exact cloned recipient prefix, native, one correct operator and equal "
                    "foil. The recipient supplies the whole computation/output/stop. No fitting or fresh independent scoring. "
                    "A balanced success requires at least two exact native-control releases with differing teacher operators across "
                    "the additive and multiplicative families, while staying inside the competitive gap bound."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,result)
    print("frozen disjoint literal cases",[(q["id"],q["source_label"],q["presentation_order"]) for q in chosen],sha(LOCK),flush=True)
    return result


def summarize(plan):
    rows,pins=archived.archive_records(plan)
    screened=[r for r in rows.values() if r["screened"]]
    passed=[r for r in screened if r["accepted"]]
    operators={r["label"] for r in passed}
    more=bool(operators&set("+-")) and bool(operators&set("*/"))
    summary={"protocol_sha256":sha(LOCK),"raw_sha256":pins,"n":len(rows),"native_strict":sum(r["native"]["strict"] for r in rows.values()),
             "native_uses_literal_source":sum(r["native_already_source"] for r in rows.values()),"native_initial_ids":dict(Counter(r["native_first"] for r in rows.values())),
             "matched_forks":len(screened),"exact_native_replays":sum(r["native_replay_exact"] for r in screened),
             "teacher_strict":sum(r["teacher"]["strict"] for r in screened),"foil_strict":sum(r["foil"]["strict"] for r in screened),
             "competitively_accepted":[r["id"] for r in passed],"accepted_operators":sorted(operators),"balanced_gate":more,
             "independent_opened":False,"weights_changed":False,"cases":archived.bench_archive_summary(plan)}
    write_json(OUT,summary)
    print({k:v for k,v in summary.items() if k!="cases"},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","report"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args=parser.parse_args()
    plan=freeze()
    if args.mode=="freeze":
        return
    with patch.multiple(archived,LOCK=LOCK,WORK=WORK):
        if args.mode=="report":
            summarize(plan)
        else:
            if args.gpu is None:
                parser.error("Probe requires --gpu")
            with TRIAL.device_lease(args.gpu):
                archived.test_archive(plan,args.gpu)


if __name__ == "__main__":
    main()
