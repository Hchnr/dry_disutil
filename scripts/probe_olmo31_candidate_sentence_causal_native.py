"""Repeat fixed matched sentence controls with native BF16 Flash decoding."""

import argparse
from pathlib import Path

from scripts import audit_olmo31_arithmetic_candidate_state as main
from scripts import probe_olmo31_candidate_sentence_causal_cpu as cpu
from scripts.ifeval_run import sha, verify, write_json

REPORT = main.REPORT / "native_sentences"
WORK = main.WORK / "native_sentences"
LOCK = REPORT / "protocol.json"


def freeze():
    src,p,cases = cpu.freeze()
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    spec = {"base_protocol":sha(main.LOCK),"matched_cpu_protocol":sha(cpu.LOCK),
            "matched_cases":sha(cpu.CASES),"script":sha(Path(__file__)),
            "budget":p["budget"],"physical_batch":src["batch"],
            "scope":"Same four development sentences selected by CPU first-number coverage. First establish each "
                    "natural native B8 BF16 continuation. Admit the pair only if both GPU candidates and first "
                    "native action reproduce their CPU prefix. Compare self, Check, Answer and newline "
                    "on the resulting native histories. No number or EOS is forced."}
    if LOCK.exists():
        if main.READ(LOCK)!=spec:
            raise ValueError("Native replay protocol changed")
    else:
        write_json(LOCK,spec)
    src = src | {"archive_limits":src["archive_limits"] | {main.GROUP:p["budget"]}}
    return src,p,cases


def packet(role,label,plan,data=None):
    proof=REPORT/f"{role}_{label}.json"
    raw=WORK/f"{role}_{label}.json"
    if data is not None:
        main.PRIVATE(raw,data)
        write_json(proof,{"lock":sha(LOCK),"model":plan["models"][role],"raw":str(raw),"sha256":sha(raw)})
        return data
    info=main.READ(proof)
    verify(LOCK,info["lock"])
    verify(info["raw"],info["sha256"])
    if info["model"]!=plan["models"][role]:
        raise ValueError("Native model role changed")
    return main.READ(info["raw"])


def run(role,device):
    plan,p,cases=freeze()
    selected=cases[role]
    model,tok=main.handoff.open_model(role,device,plan)
    rows=[item["q"] | {"input_ids":item["input_ids"]} for item in selected]
    if (REPORT/f"{role}_native.json").exists():
        first=packet(role,"native",plan)
    else:
        first=packet(role,"native",plan,main.handoff.generation(model,tok,main.GROUP,rows,plan))
    eligible=[]
    for item in selected:
        tokens=first[item["q"]["id"]]["tokens"]
        pivot=len(item["prefix"])
        eligible.append(len(tokens)>pivot and tokens[:pivot+1]==item["reference"][:pivot+1])
    summary={"initial_native_tokens":{k:v["tokens"][:16] for k,v in first.items()},"eligible":eligible}
    if all(eligible):
        diag={a:tok.encode(text,add_special_tokens=False).ids for a,text in p["actions"].items() if text is not None}
        if any(len(ids)!=1 or ids[0] in plan["stops"] for ids in diag.values()):
            raise ValueError("Invalid lexical action dose")
        diag={a:ids[0] for a,ids in diag.items()}
        states={}
        for arm in p["actions"]:
            profiles={}
            witness={}
            for item in selected:
                key=item["q"]["id"]
                native_first=item["reference"][len(item["prefix"])]
                token=native_first if arm=="self" else diag[arm]
                profiles[key]=main.ObservedSplice(tuple(item["prefix"]),native_first,(token,),diagnostic_tokens=diag)
                witness[key]=token
            if (REPORT/f"{role}_{arm}.json").exists():
                score=packet(role,arm,plan)
            else:
                raw=main.handoff.generation(model,tok,main.GROUP,rows,plan,profiles)
                score=packet(role,arm,plan,{k:v | {"logit_margins":profiles[k].observed_margins} for k,v in raw.items()})
            if any(score[key]["applied"]!=[token] for key,token in witness.items()):
                raise ValueError("The exact native next action did not replay")
            states[arm]=score
        for key,origin in first.items():
            if states["self"][key]["tokens"]!=origin["tokens"] or states["self"][key]["finish"]!=origin["finish"]:
                raise ValueError("Native self tokens/stop did not replay")
            if any(s[key]["logit_margins"]!=states["self"][key]["logit_margins"] for s in states.values()):
                raise ValueError("Candidate branch changed original logit margins")
        summary["outcomes"]={arm:{k:{prop:o[prop] for prop in ("strict","correct","raw_correct","finish",
                                      "explicit_answer","logit_margins")} | {"length":len(o["tokens"])}
                                  for k,o in state.items()} for arm,state in states.items()}
    write_json(REPORT/f"{role}.json",{"lock":sha(LOCK),"model":plan["models"][role],"summary":summary})
    print(role,summary,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=main.ROLES)
    cli.add_argument("--device",default="cuda:0")
    cli.add_argument("--freeze",action="store_true")
    args=cli.parse_args()
    if args.freeze:
        freeze()
    else:
        run(args.role,args.device)
