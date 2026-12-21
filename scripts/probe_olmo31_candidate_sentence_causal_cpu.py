"""Bounded actual CPU continuations on numerically matched provisional states."""

import argparse
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from scripts import audit_olmo31_arithmetic_candidate_state as main
from scripts import probe_olmo31_candidate_sentence_formats_cpu as stems
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = main.REPORT / "cpu_causal", main.WORK / "cpu_causal"
LOCK, CASES = REPORT / "protocol.json", WORK / "matched.json"
BUDGET = 192
STEM = "estimate"
ACTIONS = {"self":None, "check":" Check", "answer":" Answer", "blank":"\n"}


def freeze():
    plan = main.freeze()
    if LOCK.exists():
        p=main.READ(LOCK)
        verify(CASES,p["sha"])
        for path,digest in p["pins"].items():
            verify(path,digest)
        return plan,p,main.READ(CASES)
    pairs={}
    pins=[Path(__file__),Path(stems.__file__),stems.LOCK,main.LOCK]
    dev={q["id"]:q for q in main.READ(main.CASES)["dev"]}
    for role in main.ROLES:
        root=Path(plan["models"][role]["path"])
        tok=Tokenizer.from_file(str(root/"tokenizer.json"))
        experiment=stems.REPORT/f"{role}.json"
        pins.append(experiment)
        matches=main.READ(experiment)["formats"][STEM]["matched"]
        packet={}
        for receipt in sorted(stems.REPORT.glob(f"{role}_{STEM}_*.json")):
            proof=main.READ(receipt)
            verify(stems.LOCK,proof["lock"])
            verify(proof["raw"],proof["sha256"])
            if proof["model"]!=plan["models"][role]:
                raise ValueError("CPU provisional model changed")
            pins.append(receipt)
            packet.update(main.READ(proof["raw"]))
        if len(matches)!=1:
            raise ValueError("Expected exactly one matched development pair per model in the common stem")
        pairs[role]=[]
        for status in ("correct","distractor"):
            key=matches[0][status]
            q=dev[key]
            text=("Solve the arithmetic problem. Start by completing the tentative sentence with one integer "
                  "and then check the calculation. Give the final integer on its own Answer: line.\n\n"
                  f"{q['question']}\n\n{stems.FORMATS[STEM]}")
            reference=packet[key]["tokens"]
            numeral=matches[0]["candidate"]
            prefix=tok.encode(f" {numeral}.",add_special_tokens=False).ids
            if reference[:len(prefix)]!=prefix or len(reference)<=len(prefix):
                raise ValueError("Expected the original unforced signed numeral and period")
            if re.fullmatch(r" [+-]?\d+\.",tok.decode(prefix,skip_special_tokens=False)) is None:
                raise ValueError("Malformed provisional integer")
            pairs[role].append({"q":q,"status":status,"numeral":numeral,"prefix":prefix,
                                "reference":reference,"input_ids":tok.encode(text,add_special_tokens=False).ids})
        if pairs[role][0]["prefix"]!=pairs[role][1]["prefix"]:
            raise ValueError("Numeric history before intervention must match exactly")
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    main.PRIVATE(CASES,pairs)
    p={"pins":{str(path):sha(path) for path in pins},"sha":sha(CASES),"stem":STEM,
       "budget":BUDGET,"batch":8,"actions":ACTIONS,
       "scope":"Exploratory matched development pairs only, selected from provisional number equality "
               "before any complete causal continuations. Packed CPU BF16 stock-HF greedy actual continuation. "
               "Compare original action, Check, Answer and newline at exact same pre-intervention numeral "
               "history; never force a number or EOS. The previously unscored 24 confirmation cases stay sealed."}
    write_json(LOCK,p)
    return plan,p,pairs


@torch.inference_mode()
def rollout(model,tok,data,plan,p):
    rows=[(row,arm) for row in data for arm in p["actions"]]
    static={a:tok.encode(t,add_special_tokens=False).ids for a,t in p["actions"].items() if t is not None}
    if any(len(v)!=1 or v[0] in plan["stops"] for v in static.values()):
        raise ValueError("Control is not one non-EOS token")
    n=len(rows)
    width=max(len(q["input_ids"]) for q,_ in rows)
    ids=torch.tensor([[0]*(width-len(q["input_ids"]))+q["input_ids"] for q,_ in rows],dtype=torch.long)
    mask=torch.tensor([[0]*(width-len(q["input_ids"]))+[1]*len(q["input_ids"]) for q,_ in rows],dtype=torch.long)
    positions=(mask.cumsum(-1)-1).clamp(min=0)
    active=torch.ones(n,dtype=torch.bool)
    out=[{"tokens":[],"finish":"length"} for _ in rows]
    stops=torch.tensor(plan["stops"])
    cache=None
    for step in range(p["budget"]):
        scored=model(input_ids=ids,attention_mask=mask,position_ids=positions,past_key_values=cache,
                     use_cache=True,logits_to_keep=1)
        cache=scored.past_key_values
        logits=scored.logits[:,-1].float()
        top=logits.argmax(-1)
        for i,(q,arm) in enumerate(rows):
            if step!=len(q["prefix"]):
                continue
            rec=out[i]
            if not active[i] or rec["tokens"]!=q["prefix"] or int(top[i])!=q["reference"][step]:
                raise ValueError("CPU observed provisional prefix or native next token did not reproduce")
            margin=logits[i]-logits[i,top[i]]
            rec["relative_logits"]={name:float(margin[t[0]]) for name,t in static.items()}
            rec["native_action"]=int(top[i])
            if arm!="self":
                top[i]=static[arm][0]
                rec["applied"]=int(top[i])
        for i,is_active in enumerate(active.tolist()):
            if not is_active:
                continue
            token=int(top[i])
            if token in plan["stops"]:
                out[i]["finish"]="eos"
            else:
                out[i]["tokens"].append(token)
        active&=~torch.isin(top,stops)
        if not active.any():
            break
        ids=top[:,None]
        mask=torch.cat((mask,active.long()[:,None]),dim=1)
        positions=(mask.cumsum(-1)[:,-1:]-1).clamp(min=0)
        if (step+1)%32==0:
            print("CPU bounded continuation",step+1,"active",int(active.sum()),flush=True)
    result={}
    for (q,arm),answer in zip(rows,out,strict=True):
        text=tok.decode(answer["tokens"],skip_special_tokens=False)
        origin=q["q"]
        grade=main.handoff.grade(origin,main.GROUP,text,answer["finish"])
        result.setdefault(origin["id"],{})[arm]=answer | grade
    for q in data:
        site=result[q["q"]["id"]]
        if site["self"]["tokens"][:len(q["reference"])]!=q["reference"]:
            raise ValueError("CPU natural 16-token replay diverged")
        diag=site["self"]["relative_logits"]
        if any(res["relative_logits"]!=diag for res in site.values()):
            raise ValueError("CPU intervention arms disagreed at the same pre-branch state")
    return result


def run(role):
    plan,p,pairs=freeze()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    spec=plan["models"][role]
    folder=Path(spec["path"])
    for name,digest in spec["shards"].items():
        verify(folder/name,digest)
    model=AutoModelForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation="sdpa",
                                                local_files_only=True,device_map={"":"cpu"}).eval()
    tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    if sum(t.numel() for t in model.parameters())!=plan["parameters"]:
        raise ValueError("Unexpected physical CPU parameter count")
    raw=rollout(model,tok,pairs[role],plan,p)
    raw_file=WORK/f"{role}.json"
    main.PRIVATE(raw_file,raw)
    summary={key:{a:{f:o[f] for f in ("strict","correct","raw_correct","finish","explicit_answer","relative_logits")}
                  | {"length":len(o["tokens"])} for a,o in arms.items()} for key,arms in raw.items()}
    write_json(REPORT/f"{role}.json",{"lock":sha(LOCK),"model":spec,"path":str(raw_file),
                                     "sha256":sha(raw_file),"summary":summary})
    print(role,summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=main.ROLES)
    parser.add_argument("--freeze",action="store_true")
    args=parser.parse_args()
    if args.freeze:
        freeze()
    else:
        run(args.role)
