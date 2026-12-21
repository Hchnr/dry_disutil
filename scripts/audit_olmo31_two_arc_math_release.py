"""Measure whole math release after a verified two-step teacher arithmetic chain."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import monotonic

import torch

from scripts import audit_olmo31_fixed_fusion_native_arithmetic_branch as branch
from scripts.ifeval_run import sha, verify, write_json


BASE,PILOT=branch.base,branch.PILOT
REPORT=BASE.REPORT/"two_arc_release"
WORK=BASE.WORK/"two_arc_release"
INITIAL=REPORT/"protocol.json"
LOCK,OUT=REPORT/"runtime_protocol.json",REPORT/"paired.json"
LIMIT=4


def freeze():
    primary=BASE.freeze()
    source=branch.freeze()
    if LOCK.exists():
        plan=PILOT.READ(LOCK)
        for p,d in plan["pins"].items():
            verify(Path(p),d)
        return plan
    if INITIAL.exists():
        original=PILOT.READ(INITIAL)
        plan=original | {"pins":original["pins"] | {str(Path(__file__)):sha(Path(__file__)),str(INITIAL):sha(INITIAL)},
                         "runtime_correction":"Use actual native first-token greedy when the shared prefill has "
                         "no generated tokens. Reject accidental copy of the answer in the corrupted chain. "
                         "No causal release or selection happened before correcting these checks."}
        write_json(LOCK,plan)
        return plan
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    plan={"pins":{str(p):sha(p) for p in (Path(__file__),BASE.LOCK,branch.LOCK,Path(branch.__file__))},
          "cap":primary["cap"],"stops":primary["stops"],"gpu":2,"limit":LIMIT,"no_independent_outcomes_used":True,
          "scope":"New training-only native donor witnesses, no independent outcomes. If the native-arc trial "
                  "does not supply two realizable weight witnesses, attempt an authentic linked two-step chain. "
                  "Both truth equations occur in the teacher's strict native transcript and independently in the "
                  "official verified author arithmetic. A subsequent matching equation, not supplied to the "
                  "receiver, uses the second intermediate. Neither supplied result is the answer. Supply the "
                  "two actual equations at an identical recipient prefill; compared to a mathematically false "
                  "two-step chain with identical syntax/token dose and a clean native continuation. Rerun exact "
                  "first 64 native tokens as an A/A guard. Both true and foil are diagnostics, not weight "
                  "candidates. Demand exact correct final answer and actual EOS and an independently supported "
                  "free downstream equation. Do not force any of these latter events."}
    write_json(LOCK,plan)
    print("linked-step causal control registered",sha(LOCK),flush=True)
    return plan


def token_blocks(tok,first,second,gold):
    if any(Fraction(arc[k]).denominator!=1 for arc in (first,second) for k in ("a","b","c")):
        return None
    def display(a,op,b,c):
        return f"{a} {op} {b} = {c}"
    def encode(x):
        return tok.encode(x,add_special_tokens=False).ids
    first_body=display(*(first[k] for k in ("a","op","b","c")))
    second_body=display(*(second[k] for k in ("a","op","b","c")))
    true=first_body+"\n"+second_body+"\n\n"
    exact=encode(true)
    if not 8<=len(exact)<=29:
        return None
    for delta in (1,-1,2,-2):
        a,b,c=(int(Fraction(second[k])) for k in ("a","b","c"))
        f_c=int(Fraction(first["c"]))+delta
        f_a=f_c if second["a"]==first["c"] else a
        f_b=f_c if second["b"]==first["c"] else b
        f_n=c+delta
        if str(f_c)==gold or str(f_n)==gold:
            continue
        # The first altered identity is always wrong. Its downstream operand follows the same variable.
        first_wrong=display(first["a"],first["op"],first["b"],f_c)
        second_wrong=display(f_a,second["op"],f_b,f_n)
        text=first_wrong+"\n"+second_wrong+"\n\n"
        foil=encode(text)
        if len(foil)==len(exact) and foil!=exact:
            return true,text,exact,foil
    return None


def chain(tok,case,sources):
    for role,row in sources.items():
        arcs=branch.verified(tok,case,row)
        for i,first in enumerate(arcs):
            if first["c"]==case["gold"]:
                continue
            for j in range(i+1,len(arcs)):
                second=arcs[j]
                if first["c"] not in (second["a"],second["b"]) or second["c"]==case["gold"]:
                    continue
                downstream=[branch.key(later) for later in arcs[j+1:] if second["c"] in (later["a"],later["b"])]
                if not downstream:
                    continue
                blocks=token_blocks(tok,first,second,case["gold"])
                if blocks is not None:
                    mathematical,corrupt,good,bad=blocks
                    return {"role":role,"expected_downstream":downstream,"stem_true":mathematical,
                            "stem_foil":corrupt,"true":good,"foil":bad}
    return None


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)["protocol_sha256"])
        return
    primary=BASE.freeze()
    initial=PILOT.READ(branch.OUT)
    verify(branch.LOCK,initial["protocol_sha256"])
    if len(initial["native_weight_candidate_witnesses"])>=2:
        raise ValueError("Native witnesses take priority over supplied arithmetic diagnostic")
    tok=BASE.Tokenizer.from_file(str(Path(primary["models"]["fixed_masked"]["path"])/"tokenizer.json"))
    traces={role:{row["id"]:row for row in BASE.raw_rows(role)} for role in BASE.ROLES}
    available=[]
    reasons=Counter()
    for q in primary["cases"]:
        if traces["fixed_masked"][q["id"]]["strict"]:
            continue
        solved={role:traces[role][q["id"]] for role in ("math31","code31") if traces[role][q["id"]]["strict"]}
        if not solved:
            reasons["no_strict_teacher"]+=1
            continue
        proposed=chain(tok,q,solved)
        if not proposed:
            reasons["no_exact_linked_pair"]+=1
            continue
        available.append((q,proposed))
    if not available:
        write_json(OUT,{"protocol_sha256":sha(LOCK),"reasons":reasons,"selected":0,"arms":[],
                        "sealed_untouched":True})
        print("no native donor chain",reasons,flush=True)
        return
    start=monotonic()
    rows=[]
    with BASE.models.leases.gpu_lease(plan["gpu"]) as device:
        net,tok=BASE.models.open_role(primary,"fixed_masked",device)
        with PILOT.PROOF.action.steppable(net) as step:
            for q,option in available[:plan["limit"]]:
                # Common prompt cache, with no receiver text injected before the controls.
                state=step(q["input_ids"])
                first_greedy=[int(state.logits[0,-1].argmax())]
                control,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan|{"cap":64},state,[],first_greedy,capture=False)
                control2,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan|{"cap":64},state,[],first_greedy,capture=False)
                item={"id":q["id"],"chain":option,"native_short_aa":PILOT.all_tokens(control)==PILOT.all_tokens(control2)}
                if item["native_short_aa"]:
                    arms={}
                    for role,ids in (("native",[]),("true",option["true"]),("foil",option["foil"])):
                        score,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan,state,[],ids or first_greedy,capture=False)
                        free=score["tokens"][len(ids):]
                        equations={branch.key(eq) for eq in PILOT.operations(tok.decode(free,skip_special_tokens=False),
                                                                             require_true=True)}
                        verified=sorted(equations.intersection(tuple(x) for x in option["expected_downstream"]))
                        arms[role]={"score":score,"later_author_equation":verified}
                    item["arms"]=arms
                rows.append(item)
                write_json(WORK/"partial.json",{"protocol_sha256":sha(LOCK),"rows":rows})
                print(q["id"],item["native_short_aa"],{k:(PILOT.brief(v["score"]),v["later_author_equation"])
                                                          for k,v in item.get("arms",{}).items()},
                      round(monotonic()-start,1),flush=True)
    raw=WORK/"raw.json"
    write_json(raw,{"protocol_sha256":sha(LOCK),"rows":rows})
    wins=[r["id"] for r in rows if "arms" in r and r["arms"]["true"]["score"]["strict"]
          and r["arms"]["true"]["later_author_equation"] and not (
              r["arms"]["native"]["score"]["strict"] or r["arms"]["foil"]["score"]["strict"])]
    write_json(OUT,{"protocol_sha256":sha(LOCK),"native_arc_summary_sha256":sha(branch.OUT),
                    "raw_sha256":sha(raw),"reasons":reasons,"eligible":len(available),"selected":len(rows),
                    "teacher_chain_only_strict_with_later_equation":wins,"sealed_untouched":True,
                    "arms":[r|{"arms":{k:v|{"score":PILOT.brief(v["score"])} for k,v in r.get("arms",{}).items()}}
                            for r in rows]})
    print("teacher chain sealed",sha(OUT),wins,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    args=parser.parse_args()
    config=freeze()
    if args.stage=="run":
        run(config)
