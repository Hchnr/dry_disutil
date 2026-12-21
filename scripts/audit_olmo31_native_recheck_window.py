"""Same-length authentic donor windows, with their same-history opposite-target controls."""

import argparse
import fcntl
import re
from pathlib import Path

import torch

from scripts import audit_olmo31_native_recheck_action as base
from scripts.ifeval_run import sha, verify, write_json

REPORT = base.REPORT / "bounded_window"
WORK = base.WORK / "bounded_window"
LOCK, BOOK = REPORT / "protocol.json", WORK / "cases.json"
WIDTH = 4
READ, PRIVATE = base.READ, base.PRIVATE


def freeze():
    p = base.freeze()
    if LOCK.exists():
        note = READ(LOCK)
        verify(BOOK, note["book_sha256"])
        for key,digest in note["pins"].items():
            verify(key,digest)
        return p,note
    cases = READ(base.CASES)["archive"]
    role = {r:base.record(p,r,"probe") for r in base.ROLES}
    tok = base.prior.tokenizer(p["models"][base.ANCHOR])
    hist = {}
    for q in cases:
        key = q["id"]
        k = len(q["history"])
        holdout = tuple(role[base.DONOR][q["peer"]]["tokens"][k:k+WIDTH])
        native = tuple(role[base.ANCHOR][key]["tokens"][k:k+WIDTH])
        aligned = tuple(role[base.DONOR][key]["tokens"][k:k+WIDTH])
        hist[key] = {"self":native,"aligned":aligned,"crossed":holdout}
    pairs={}
    for q in cases:
        key,peer=q["id"],q["peer"]
        if not q["scope_wrong"]:
            continue
        own, mirror=hist[key],hist[peer]
        if own["aligned"]==own["crossed"] or (own["aligned"]==own["self"] and mirror["aligned"]==mirror["self"]):
            continue
        arms=[]
        for side in (key,peer):
            for mode,dose in hist[side].items():
                text=tok.decode(list(dose),skip_special_tokens=False)
                if len(dose)==WIDTH and not (set(dose)&set(p["stops"])) and not re.search(r"[\d=+*/]",text):
                    arms.append((side,mode))
        if len(arms)==6:
            pairs[q["pair"]]={"original":key,"peer":peer}
    chosen={key:hist[key] for pair in pairs.values() for key in pair.values()}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    PRIVATE(BOOK,chosen)
    files=(Path(__file__),Path(base.__file__),base.LOCK,base.CASES,base.REPORT/"anchor_probe.json",
           base.REPORT/"code_probe.json")
    note={"pins":{str(f):sha(f) for f in files},"book_sha256":sha(BOOK),"width":WIDTH,"pairs":pairs,
          "scope":"Exploratory finite-window diagnosis after verifying both natural baseline token histories. "
                  "Use four genuinely emitted successive Code tokens from the exact common-prefix target "
                  "and its opposite request; use four actual Math self tokens for exact A/A. No number, symbol "
                  "equation or EOS is forced. Identical cache, width, and fork position for all three arms. "
                  "Only fixed archived loci; no score-based window length, weight change, or confirmation read."}
    write_json(LOCK,note)
    print("Frozen natural lexical windows",len(pairs),sha(LOCK),
          {k:{m:tok.decode(list(t),skip_special_tokens=False) for m,t in v.items()} for k,v in chosen.items()},flush=True)
    return p,note


def run(p,note,gpu):
    native=base.record(p,base.ANCHOR,"probe")
    cases=READ(base.CASES)["archive"]
    book=READ(BOOK)
    if not book:
        write_json(REPORT/"result.json",{"protocol":sha(LOCK),"count":0,"rows":[]})
        return
    model,tok=base.NATIVE.open_model(base.ANCHOR,torch.device(f"cuda:{gpu}"),p)
    arms={}
    for mode in ("aligned","crossed","self"):
        receipt, raw=REPORT/f"{mode}.json",WORK/f"{mode}.json"
        if receipt.exists():
            seen=READ(receipt)
            verify(LOCK,seen["protocol"])
            verify(raw,seen["sha256"])
            data=READ(raw)
        else:
            profiles={q["id"]:base.prior.CertifiedDraft(
                forced_tokens=tuple(q["history"])+tuple(book[q["id"]][mode]) if q["id"] in book else tuple(q["history"]))
                for q in cases}
            out=base.NATIVE.generation(model,tok,base.GROUP,cases,p,profiles)
            data={k:out[k] for k in book}
            PRIVATE(raw,data)
            write_json(receipt,{"protocol":sha(LOCK),"sha256":sha(raw)})
        for q in cases:
            key=q["id"]
            if key not in book:
                continue
            expected=q["history"]+book[key][mode]
            entry=data[key]
            if entry["applied"]!=expected or entry["tokens"][:len(expected)]!=expected:
                raise ValueError("The common history and the four native tokens did not replay")
            if mode=="self" and any(entry[k]!=native[key][k] for k in ("tokens","finish")):
                raise ValueError("Forcing four actual native actions changed the full self trajectory")
        arms[mode]=data
    out=[]
    for pair,ids in note["pairs"].items():
        result={}
        for side,key in ids.items():
            q=next(x for x in cases if x["id"]==key)
            result[side]={mode:base.evaluate(q,data[key],tok) for mode,data in arms.items()}
        out.append({"pair":pair,"ids":ids,"outcomes":result})
    write_json(REPORT/"result.json",{"protocol":sha(LOCK),"count":len(out),"rows":out})
    print([(x["pair"],{side:{k:v["strict_recomputed"] for k,v in modes.items()}
                        for side,modes in x["outcomes"].items()}) for x in out],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run"))
    cli.add_argument("--gpu",type=int,default=0,choices=(0,1))
    args=cli.parse_args()
    plan,registration=freeze()
    if args.stage=="run":
        lease=base.prior.row_study.base.shared.state.ladder.PAIR.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            torch.cuda.set_device(args.gpu)
            torch.backends.cuda.matmul.allow_tf32=False
            run(plan,registration,args.gpu)
