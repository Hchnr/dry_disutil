"""Matched canonical SDPA generation after the head-matched Flash parity veto."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_qk_head_matched_budget as matched
from scripts import olmo3_qk_stagewise_budget as stage
from scripts.ifeval_run import sha, verify, write_json


core=stage.core
REPORT=stage.REPORT/"canonical_sdpa"
LOCK=REPORT/"protocol.json"
WORK=stage.WORK/"canonical_sdpa"
ROLES=(*stage.ROLES,matched.ROLE)


def freeze():
    if LOCK.exists():
        plan=core.panel.read(LOCK)
        for f,d in plan["pins"].items():
            verify(Path(f),d)
        return plan
    primary=core.panel.freeze()
    code=core.closed.freeze(primary)
    fail=matched.WORK/"evaluate.log"
    if "Decode verification failed" not in fail.read_text():
        raise ValueError("The recorded Flash preflight failure is missing")
    paths=[stage.REPORT/f"{r}.json" for r in stage.ROLES]+[matched.REPORT/f"{matched.ROLE}.json"]
    inputs=(Path(__file__),Path(stage.__file__),Path(matched.__file__),stage.LOCK,matched.LOCK,
            core.panel.LOCK,core.closed.LOCK,fail,*paths)
    specs={r:core.panel.read(p) for r,p in zip(ROLES,paths,strict=True)}
    if len({v["parameters"] for v in specs.values()})!=1:
        raise ValueError("The matched fallback comparison must preserve one parameter total")
    payload={"pins":{str(k):sha(k) for k in inputs},"models":specs,"batch":primary["batch"],
             "caps":{"math":primary["caps"]["math"],"code":code["cap"]},"stops":primary["stops"],
             "cases":{"math":primary["rows"]["math"],"code":code["rows"]},
             "scope":"The head-matched weight failed the frozen Flash-versus-SDPA parity check. Do not "
                     "override it. Evaluate all three equal-budget fixed checkpoints under the canonical "
                     "BF16 Transformers SDPA cache and native layer-specific RoPE instead. Use exact original "
                     "prompt IDs, cap, greedy EOS and isolated scoring. Left padding supplies the common "
                     "attention mask; report canonical pairs separately from Flash results. Only old "
                     "exposed inputs, no additional calibration or heldout access."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,payload)
    return payload


@torch.inference_mode()
def evaluate(plan, role, device):
    s=plan["models"][role]
    path=Path(s["path"])
    for f,d in s["files"].items():
        verify(path/f,d)
    model=core.load_paired_parent_vocab(path,device)
    if sum(x.numel() for x in model.parameters())!=s["parameters"] or model.dtype!=torch.bfloat16:
        raise ValueError("Wrong canonical model or dtype")
    if model.config._attn_implementation!="sdpa":
        raise ValueError("Canonical evaluation requires the configured native SDPA")
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    eos=set(plan["stops"])
    pad=model.config.pad_token_id
    if pad is None:
        raise ValueError("Expected the original configured padding token")
    output={}
    with olmo_layer_rope(model):
        for domain in ("code","math"):
            queue=plan["cases"][domain]
            raw=WORK/f"{role}_{domain}.json"
            if raw.exists():
                verify(LOCK,core.panel.read(raw)["protocol_sha256"])
                output[domain]={"sha256":sha(raw),"strict":sum(x["strict"] for x in core.panel.read(raw)["rows"])}
                continue
            config=GenerationConfig(max_new_tokens=plan["caps"][domain],do_sample=False,
                                    pad_token_id=pad,eos_token_id=sorted(eos),use_cache=True)
            rows=[]
            for start in range(0,len(queue),plan["batch"]):
                part=queue[start:start+plan["batch"]]
                width=max(len(r["input_ids"]) for r in part)
                prefixes=[]
                valid=[]
                for row in part:
                    ids=row["input_ids"]
                    if tok.encode(row["prompt"],add_special_tokens=False).ids!=ids:
                        raise ValueError("Native tokenizer changed the frozen prompt")
                    offset=width-len(ids)
                    prefixes.append([pad]*offset+ids)
                    valid.append([0]*offset+[1]*len(ids))
                generated=model.generate(input_ids=torch.tensor(prefixes,device=device),
                                         attention_mask=torch.tensor(valid,device=device),
                                         generation_config=config).tolist()
                for row,words in zip(part,generated,strict=True):
                    if words[:width]!=prefixes[len(rows)%plan["batch"]]:
                        raise ValueError("Canonical runtime did not preserve actual prompt")
                    suffix=words[width:]
                    stop=next((i for i,t in enumerate(suffix) if t in eos),None)
                    finish="eos" if stop is not None else "length"
                    actual=suffix[:stop]
                    if finish=="length" and len(actual)!=plan["caps"][domain]:
                        raise ValueError("Unregistered stop behavior")
                    correct,detail=core.panel.score(domain,row,tok.decode(actual,skip_special_tokens=False))
                    rows.append({"id":row["id"],"tokens":actual,"finish":finish,"correct":correct,
                                 "strict":correct and finish=="eos","score":detail})
                print(role,domain,len(rows),flush=True)
            write_json(raw,{"protocol_sha256":sha(LOCK),"rows":rows})
            output[domain]={"sha256":sha(raw),"n":len(rows),"strict":sum(r["strict"] for r in rows),
                            "correct":sum(r["correct"] for r in rows),"eos":sum(r["finish"]=="eos" for r in rows)}
            print(role,domain,output[domain],flush=True)
    write_json(REPORT/f"{role}_scores.json",{"protocol_sha256":sha(LOCK),"domains":output})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=(*ROLES,"freeze"))
    p.add_argument("--gpu",type=int,default=0)
    options=p.parse_args()
    plan=freeze()
    print("Canonical comparison frozen",sha(LOCK),flush=True)
    if options.role!="freeze":
        with (core.panel.WORK.parent/f"cuda{options.gpu}.lease").open("r+") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu=torch.device(f"cuda:{options.gpu}")
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            evaluate(plan,options.role,gpu)
