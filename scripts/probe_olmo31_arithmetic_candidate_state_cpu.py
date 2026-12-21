"""Short CPU BF16 format/state screen, separate from native GPU qualification."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from scripts import audit_olmo31_arithmetic_candidate_state as experiment
from scripts.ifeval_run import sha, verify, write_json

REPORT = experiment.REPORT / "cpu_short"
WORK = experiment.WORK / "cpu_short"
LOCK = REPORT / "protocol.json"
BATCH, LIMIT = 8, 16


def freeze():
    p = experiment.freeze()
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    spec = {"main_protocol":sha(experiment.LOCK),"implementation":sha(Path(__file__)),
            "scope":"Same frozen development prompts; sixteen original unforced tokens from each exact source "
                    "run on CPU via HF BF16 SDPA. Candidate formatting and relative action logits only. "
                    "CPU output never selects the native GPU cohort or a physical checkpoint.",
            "batch":BATCH,"limit":LIMIT}
    if LOCK.exists() and experiment.READ(LOCK)!=spec:
        raise ValueError("The independent CPU screen changed")
    if not LOCK.exists():
        write_json(LOCK,spec)
    return p


@torch.inference_mode()
def native_block(model, data, plan):
    width = max(len(q["input_ids"]) for q in data)
    ids = torch.tensor([[0]*(width-len(q["input_ids"]))+q["input_ids"] for q in data],dtype=torch.long)
    mask = torch.tensor([[0]*(width-len(q["input_ids"]))+[1]*len(q["input_ids"]) for q in data],dtype=torch.long)
    pos = (mask.cumsum(-1)-1).clamp(min=0)
    n = len(data)
    output = [{"tokens":[],"margins":[],"finish":"short_screen"} for _ in range(n)]
    active = torch.ones(n,dtype=torch.bool)
    past = None
    actions = plan["actions"]
    for _ in range(LIMIT):
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=past,
                    use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        logits = out.logits[:,-1].float()
        top = logits.argmax(-1)
        where = logits.gather(1,top[:,None])[:,0]
        action_logits = (logits[:,list(actions.values())]-where[:,None]).tolist()
        for i,is_active in enumerate(active.tolist()):
            if not is_active:
                continue
            winner = int(top[i])
            if winner in plan["stops"]:
                output[i]["finish"] = "eos"
            else:
                output[i]["tokens"].append(winner)
                output[i]["margins"].append(dict(zip(actions,action_logits[i],strict=True)))
        active &= ~torch.isin(top,torch.tensor(plan["stops"]))
        if not active.any():
            break
        ids = top[:,None]
        mask = torch.cat((mask,active.long()[:,None]),dim=1)
        pos = (mask.cumsum(-1)[:,-1:]-1).clamp(min=0)
    return {q["id"]:o for q,o in zip(data,output,strict=True)}


def screen(role, threads):
    plan = freeze()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    spec = plan["models"][role]
    root = Path(spec["path"])
    for f,digest in spec["shards"].items():
        verify(root / f,digest)
    model = AutoModelForCausalLM.from_pretrained(root,torch_dtype=torch.bfloat16,attn_implementation="sdpa",
                                                local_files_only=True).eval()
    if sum(t.numel() for t in model.parameters()) != plan["parameters"]:
        raise ValueError("CPU smoke screen changed model parameter inventory")
    if any(t.device.type!="cpu" or t.dtype!=torch.bfloat16 for t in model.parameters()):
        raise ValueError("CPU smoke model was not loaded in BF16")
    data = experiment.READ(experiment.CASES)["dev"]
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    experiment.handoff.check_tokenizer(tok,data)
    result = {}
    for k in range(0,len(data),BATCH):
        rows = data[k:k+BATCH]
        proof = REPORT / f"{role}_{k:02d}.json"
        if proof.exists():
            r = experiment.READ(proof)
            verify(LOCK,r["lock"])
            verify(r["raw"],r["sha256"])
            if r["model"]!=spec:
                raise ValueError("CPU model role changed")
            raw = experiment.READ(r["raw"])
        else:
            started = monotonic()
            raw = native_block(model,rows,plan)
            f = WORK / proof.name
            experiment.PRIVATE(f,raw)
            write_json(proof,{"lock":sha(LOCK),"model":spec,"raw":str(f),"sha256":sha(f),
                             "seconds":monotonic()-started})
        if raw.keys()!={q["id"] for q in rows}:
            raise ValueError("Provisional packet IDs changed")
        result.update(raw)
        print(role,"CPU native",len(result),"/",len(data),flush=True)
    counts, eligible = Counter(), {}
    for q in data:
        item = result[q["id"]]
        row,status = experiment.capture(q,item,tok)
        counts[status]+=1
        if row is not None:
            i = len(row["prefix"])
            margins = item["margins"][i]
            eligible[q["id"]] = {"candidate":row["candidate"],"status":status,"pivot":i,
                                  "native_action":row["native_literal"],"margins":margins,
                                  "check_minus_answer":margins["check"]-margins["answer"]}
    pairs = []
    for q in data:
        a,b = eligible.get(q["id"]),eligible.get(q["peer"])
        if a and b and a["status"]=="correct" and b["status"]=="distractor" and a["candidate"]==b["candidate"]:
            pairs.append({"correct":q["id"],"distractor":q["peer"],"value":a["candidate"],
                          "check_minus_answer_shift":b["check_minus_answer"]-a["check_minus_answer"]})
    final = {"lock":sha(LOCK),"model":spec,"predeclared_status":dict(counts),
             "same_numeral_pairs":pairs,"rows":eligible}
    write_json(REPORT / f"{role}.json",final)
    print(role,dict(counts),"same numeral pairs",len(pairs),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=experiment.ROLES,required=True)
    cli.add_argument("--threads",type=int,default=12)
    args = cli.parse_args()
    screen(args.role,args.threads)
