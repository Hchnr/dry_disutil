"""Equal-length semantic cue controls after genuinely inherited arithmetic."""

import argparse
import re
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_arithmetic_late_value_policy as late
from scripts import audit_olmo31_arithmetic_target_binding as original
from scripts.ifeval_run import sha, verify, write_json

REPORT=original.REPORT/"semantic_rebind"
WORK=original.WORK/"semantic_rebind"
LOCK,ROWS=REPORT/"protocol.json",WORK/"rows.json"
PREFIX=". The requested quantity concerns"
CUES={
    "tray_total":{"positive":" all kinds","negative":" original trays","neutral":" the situation"},
    "tray_original":{"positive":" original trays","negative":" all kinds","neutral":" the situation"},
    "floor":{"positive":" the remaining area","negative":" total area removed","neutral":" the given situation"},
}
MODES=("none","aligned","crossed","neutral")


def freeze():
    p=late.freeze()
    if LOCK.exists():
        proof=late.READ(LOCK)
        for path,d in proof["pins"].items():
            verify(path,d)
        verify(ROWS,proof["rows_sha256"])
        return p,late.READ(ROWS)
    exposed=late.READ(late.CASES)["dev"]
    native_code=late.packet(late.CODE,"native",p)
    taught={r:late.packet(r,"cross",p) for r in late.ROLES}
    toks={r:Tokenizer.from_file(str(Path(p["models"][r]["path"])/"tokenizer.json")) for r in late.ROLES}
    result=[]
    for row in exposed:
        key=row["id"]
        if key not in CUES:
            continue
        for side in ("positive","negative"):
            case=row[side]
            trace=native_code[case["id"]]
            literal=CUES[key][side]
            if not trace["strict"] or literal not in toks[late.CODE].decode(trace["tokens"],skip_special_tokens=False):
                raise ValueError(f"Authentic requested-quantity wording absent {key}/{side}")
        stored={}
        for mode in ("positive","negative","neutral"):
            phrase=PREFIX+CUES[key][mode]+"."
            if re.search(r"\d",phrase):
                raise ValueError("No known answer value can enter an appended cue")
            ids=[t.encode(phrase,add_special_tokens=False).ids for t in toks.values()]
            if any(x!=ids[0] for x in ids) or any(i in p["stops"] for i in ids[0]):
                raise ValueError("The same safe phrase must be one shared sequence")
            stored[mode]=ids[0]
        if len({len(v) for v in stored.values()})!=1:
            raise ValueError("Cue doses differ")
        source_ids=row["prefix"]
        for side in ("positive","negative"):
            for r in late.ROLES:
                obs=taught[r][row[side]["id"]]
                if obs["applied"]!=source_ids or obs["tokens"][:len(source_ids)]!=source_ids:
                    raise ValueError("The inherited original sentence did not reproduce")
        result.append(row | {"cues":stored,"literal_cues":CUES[key],"cue_length":len(stored["neutral"])})
    files=(Path(__file__),late.LOCK,late.CASES,late.REPORT/"result.json",late.REPORT/"code_native.json",
           late.REPORT/"math31_native.json",late.REPORT/"math31_cross.json",late.REPORT/"code_cross.json",
           original.LOCK,original.MATCH)
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    late.PRIVATE(ROWS,result)
    doc={"pins":{str(f):sha(f) for f in files},"rows_sha256":sha(ROWS),"development_pairs":len(result),
         "scope":"Exploratory explicit semantic cue at the same organically produced late candidate history. "
                 "Every quantity-specific differentiating phrase occurs verbatim in the intact Code model's "
                 "successful native answer to the corresponding real request. Shared introduction is scripted. "
                 "Aligned, crossed target and neutral wording match token length. No numbers or EOS forced. "
                 "The original late-value no-cue arm is replayed under identical physical batching. "
                 "This is an assistant-history intervention; it is not a learned or weight-level result."}
    write_json(LOCK,doc)
    print("sealed",[(r["id"],r["cue_length"]) for r in result],sha(LOCK),flush=True)
    return p,result


def packet(role,arm,p,data=None):
    path=REPORT/f"{role}_{arm}.json"
    raw=WORK/f"{role}_{arm}.json"
    if data is not None:
        late.PRIVATE(raw,data)
        write_json(path,{"lock":sha(LOCK),"model":p["models"][role],"raw":str(raw),"sha256":sha(raw)})
        return data
    receipt=late.READ(path)
    verify(LOCK,receipt["lock"])
    verify(receipt["raw"],receipt["sha256"])
    if receipt["model"]!=p["models"][role]:
        raise ValueError("Wrong physical model")
    return late.READ(receipt["raw"])


def run(role,device):
    p,pairs=freeze()
    originals=late.packet(role,"native",p)
    crossed=late.packet(role,"cross",p)
    all_rows=[q[k] for q in late.READ(late.CASES)["dev"] for k in ("positive","negative")]
    model,tok=late.handoff.open_model(role,device,p)
    late.handoff.check_tokenizer(tok,all_rows)
    for mode in MODES:
        name=REPORT/f"{role}_{mode}.json"
        if name.exists():
            packet(role,mode,p)
            continue
        profiles={q["id"]:Splice() for q in all_rows}
        known={}
        for q in pairs:
            for side in ("positive","negative"):
                key=q[side]["id"]
                branch=side if mode=="aligned" else ("negative" if side=="positive" else "positive") if mode=="crossed" else "neutral"
                spoken=q["prefix"]+([] if mode=="none" else q["cues"][branch])
                profiles[key]=Splice((),originals[key]["tokens"][0],tuple(spoken))
                known[key]=spoken
        raw=late.handoff.generation(model,tok,late.GROUP,all_rows,p,profiles)
        data={k:raw[k] for k in known}
        for key,ids in known.items():
            x=data[key]
            if x["applied"]!=ids or x["tokens"][:len(ids)]!=ids:
                raise ValueError(f"Cue history {mode}/{key} was not exact")
            if mode=="none" and any(x[a]!=crossed[key][a] for a in ("tokens","strict","finish")):
                raise ValueError(f"Old no-cue original did not reproduce on the same physical layout {key}")
        packet(role,mode,p,data)
        print(role,mode,sum(q["strict"] for q in data.values()),"/",len(data),flush=True)


def report():
    p,pairs=freeze()
    roles={}
    for r in late.ROLES:
        arms={a:packet(r,a,p) for a in MODES}
        rows=[]
        for q in pairs:
            row={"id":q["id"],"cue_length":q["cue_length"],"cues":q["literal_cues"]}
            for side in ("positive","negative"):
                case=q[side]
                row[side]={"answer":case["answer"],"arms":{a:late.stats(v[case["id"]]) for a,v in arms.items()}}
            rows.append(row)
        roles[r]=rows
    result={"lock_sha256":sha(LOCK),"roles":roles,"new_model_artifacts":0}
    write_json(REPORT/"result.json",result)
    print(result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run","report"))
    cli.add_argument("--role",choices=late.ROLES)
    cli.add_argument("--device",default="cuda:0")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="run":
        run(args.role,args.device)
    else:
        report()
