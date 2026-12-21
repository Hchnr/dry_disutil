"""Compare two fixed composed-readout endpoints on the existing 36 code cases."""

import argparse
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_kl_budget_fresh_holdout as fixed
from scripts import olmo3_compose_execution_suffix as compose
from scripts.ifeval_run import sha, verify, write_json


BASE, CHILD = compose.BASELINE, compose.ROLE
REPORT = compose.REPORT / "fixed_code_36"
WORK = compose.WORK / REPORT.name
LOCK = REPORT / "protocol.json"


def freeze():
    read = compose.core.panel.read
    if LOCK.exists():
        old = read(LOCK)
        for path,h in old["pins"].items():
            verify(Path(path),h)
        return old
    finished = compose.freeze()
    parent = compose.original.REPORT / f"{BASE}.json"
    child = compose.REPORT / f"{CHILD}.json"
    pair_path = compose.REPORT / "paired_old16.json"
    physical = compose.REPORT / "physical_parity.json"
    proof = read(pair_path)
    verify(compose.LOCK,proof["protocol_sha256"])
    verify(compose.LOCK,read(physical)["protocol_sha256"])
    specs = {role:read(p) for role,p in ((BASE,parent),(CHILD,child))}
    if ({m["parameters"] for m in specs.values()}!={6_933_386_752} or
            specs[CHILD]["changed_readout_rows"] != [finished["edited_row"]] or
            proof["counts"]["all"]["after"]!=15):
        raise ValueError("The pre-existing composed physical endpoint has not been confirmed")
    plan=read(fixed.LOCK)
    verify(fixed.CASES,plan["case_sha256"])
    prompts=read(fixed.CASES)["code"]
    if (len(prompts)!=36 or fixed.apps.serial_hash([r["id"] for r in prompts])!=plan["ids_sha256"]["code"] or
            fixed.apps.serial_hash([r["input_ids"] for r in prompts])!=plan["input_ids_sha256"]["code"] or
            plan["batch"]!=8 or plan["caps"]["code"]!=1536 or plan["graph"]):
        raise ValueError("The fixed 36 code cases, prompt order or token budget changed")
    paths=(Path(__file__),Path(compose.__file__),compose.LOCK,parent,child,pair_path,physical,
           fixed.LOCK,fixed.CASES,Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/code_test.py"),
           Path("src/drydistill/_isolated_python.py"))
    locked={"pins":{str(p):sha(p) for p in paths},"models":specs,"batch":8,"cap":1536,
            "stops":plan["stops"],"case_count":len(prompts),"cases_sha256":plan["case_sha256"],
            "device":"cuda:5","draws":20_000,"seed":202612204920,
            "scope":"Both frozen physical endpoints freshly decoded on one GPU after old16 composition. "
                    "Existing fixed code only, same left padding, order, canonical BF16 SDPA, layered RoPE, "
                    "native cached greedy decode and isolated strict program scoring. No endpoint or prompt "
                    "selection, weights updates, or math evaluation."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,locked)
    return locked


def generate(plan,role,prompts,device):
    net=compose.oracle.parent.open_model(plan["models"][role],device)
    tok=Tokenizer.from_file(str(Path(plan["models"][role]["path"])/"tokenizer.json"))
    if net.dtype!=torch.bfloat16 or net.config._attn_implementation!="sdpa" or len(prompts)!=36:
        raise ValueError("Unexpected physical generation path")
    terminal=[]
    native=net.generate

    def trace(*args,**kwargs):
        words=native(*args,**kwargs)
        width=kwargs["input_ids"].shape[1]
        for seq in words[:,width:].tolist():
            terminal.append(next((t for t in seq if t in plan["stops"]),None))
        print(role,"fixed-code generated",len(terminal),flush=True)
        return words

    with patch.object(net,"generate",trace):
        rows,_,_=compose.generate(net,tok,plan|{"cases":prompts})
    for r,stop in zip(rows,terminal,strict=True):
        if (stop is not None)!=(r["finish"]=="eos"):
            raise ValueError("The terminal token does not match the canonical stopping state")
        r["stop_token_id"]=stop
    del net,native
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def summarize(plan):
    read=compose.core.panel.read
    reference=[q["id"] for q in read(fixed.CASES)["code"]]
    old,new=[] ,[]
    paths={}
    for target,role in ((old,BASE),(new,CHILD)):
        raw=WORK/f"{role}.json"
        receipt=read(REPORT/f"{role}_completion.json")
        verify(raw,receipt["raw_sha256"])
        verify(LOCK,receipt["protocol_sha256"])
        r=read(raw)["rows"]
        if [q["id"] for q in r]!=reference:
            raise ValueError("Fixed score order mismatch")
        target.extend(r)
        paths[role]=receipt
    a,b=(np.array([q["strict"] for q in r],dtype=np.int8) for r in (old,new))
    delta=b-a
    rng=np.random.default_rng(plan["seed"])
    draws=rng.integers(0,len(old),(plan["draws"],len(old)))
    same=[(x["tokens"],x["stop_token_id"],x["finish"])==(y["tokens"],y["stop_token_id"],y["finish"])
          for x,y in zip(old,new,strict=True)]
    if any(eq and x["strict"]!=y["strict"] for eq,x,y in zip(same,old,new,strict=True)):
        raise ValueError("Identical code and terminal token produced opposite strict scores")
    paired={"protocol_sha256":sha(LOCK),"models":paths,"n":len(old),
            "strict":{"before":int(a.sum()),"after":int(b.sum()),"delta_pp":100*float(delta.mean()),
                      "paired_95ci_pp":(100*np.quantile(delta[draws].mean(1),[.025,.975])).tolist()},
            "natural_eos":{BASE:sum(r["finish"]=="eos" for r in old),CHILD:sum(r["finish"]=="eos" for r in new)},
            "exact_tokens_and_stop":sum(same),"changed_sequence_ids":[i for i,eq in zip(reference,same,strict=True) if not eq],
            "strict_wins":[i for i,q in zip(reference,delta,strict=True) if q==1],
            "strict_losses":[i for i,q in zip(reference,delta,strict=True) if q==-1]}
    write_json(REPORT/"paired.json",paired)
    print("fixed36 paired",paired,flush=True)


@torch.inference_mode()
def run(plan):
    device=torch.device(plan["device"])
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    prompts=compose.core.panel.read(fixed.CASES)["code"]
    for role in (BASE,CHILD):
        raw=WORK/f"{role}.json"
        stamp=REPORT/f"{role}_completion.json"
        if not stamp.exists():
            rows=generate(plan,role,prompts,device)
            write_json(raw,{"protocol_sha256":sha(LOCK),"role":role,"rows":rows})
            write_json(stamp,{"protocol_sha256":sha(LOCK),"raw_path":str(raw),"raw_sha256":sha(raw),
                              "device":str(device),"parameters":plan["models"][role]["parameters"],
                              "strict":sum(r["strict"] for r in rows),"n":len(rows)})
    summarize(plan)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    plan=freeze()
    print("Frozen evaluation-only physical pair for 36 programs",sha(LOCK),flush=True)
    with (compose.core.panel.WORK.parent/"cuda5.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(plan)
