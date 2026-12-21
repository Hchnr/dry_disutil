"""Parallel prefills shortlist exact cached releases for the joint edit."""
import argparse
import fcntl
from pathlib import Path

from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_execution_panel as panel
from scripts import olmo3_execution_prefix_oracle as oracle
from scripts.ifeval_run import sha, verify, write_json

LOCK = panel.REPORT / "sharded_search_protocol.json"
GPUS = (1, 2, 4, 6)


def freeze():
    panel.freeze()
    if LOCK.exists():
        plan = panel.READ(LOCK)
        for f, digest in plan["pins"].items():
            verify(Path(f), digest)
        return plan
    source = panel.output_path(panel.BASE, "adapt")
    receipt = panel.REPORT / f"{panel.BASE}_adapt.json"
    verify(source, panel.READ(receipt)["raw_sha256"])
    raw = panel.READ(source)
    verify(panel.LOCK, raw["protocol_sha256"])
    failed = [x["id"] for x in raw["rows"] if not x["strict"]]
    pins = (Path(__file__), Path(panel.__file__), Path(oracle.__file__), panel.LOCK, source, receipt)
    plan = {"pins": {str(p):sha(p) for p in pins},
            "shards": {str(g):failed[i::len(GPUS)] for i,g in enumerate(GPUS)},
            "screen_cap": 256, "max_screened": 3,
            "scope": "Parallel prefill heuristic after the support-only baseline, before evaluating reserved outputs. "
                     "Only a same-device, single-row native cached strict release on GPU0 enters fitting."}
    write_json(LOCK, plan)
    return plan


def screen(net, tok, case, proposals, root, plan):
    passing = []
    for i in range(0, len(proposals), 8):
        chunk = proposals[i:i+8]
        inputs = [case["input_ids"] + p["branch_words"] for p in chunk]
        size = max(map(len, inputs))
        padded = [[net.config.pad_token_id]*(size-len(x))+x for x in inputs]
        mask = [[0]*(size-len(x))+[1]*len(x) for x in inputs]
        config = GenerationConfig(max_new_tokens=plan["screen_cap"], do_sample=False,
                                  pad_token_id=net.config.pad_token_id, eos_token_id=root["stops"], use_cache=True)
        with olmo_layer_rope(net):
            sequences = net.generate(input_ids=torch.tensor(padded,device=net.device),
                                     attention_mask=torch.tensor(mask,device=net.device),generation_config=config).tolist()
        for p, src, dest in zip(chunk,inputs,sequences,strict=True):
            scored = oracle.score_program(case,tok,torch.tensor([src+dest[size:]]),set(root["stops"]))[0]
            if scored["strict"]:
                passing.append(p)
        if len(passing) >= plan["max_screened"]:
            break
    return passing[:plan["max_screened"]]


@torch.inference_mode()
def worker(plan, gpu):
    root = panel.freeze()
    net = oracle.parent.open_model(root["baseline"],torch.device(f"cuda:{gpu}"))
    tok = Tokenizer.from_file(str(Path(root["baseline"]["path"])/"tokenizer.json"))
    cases = {q["id"]:(i,q) for i,q in enumerate(root["cases"]["adapt"])}
    out = {}
    path = panel.WORK / f"screen_gpu{gpu}.json"
    for key in plan["shards"][str(gpu)]:
        i, case = cases[key]
        natural = oracle.generate(net,tok,case,root)[0]
        donors = []
        sampled = 0
        if not natural["strict"]:
            for j,temp in enumerate(root["temperatures"]):
                sample = oracle.generate(net,tok,case,root,temperature=temp,seed=root["seed"]+i*100+j)
                sampled += sum(len(r["tokens"]) for r in sample)
                donors.extend((f"self:{temp}:{k}",r["tokens"]) for k,r in enumerate(sample) if r["strict"])
        options = donors + [("author",tok.encode(case["reference"],add_special_tokens=False).ids)]
        unique = {}
        for name, tokens in sorted(options,key=lambda r:(-oracle.common_prefix(natural["tokens"],r[1]),r[0])):
            pivot = oracle.common_prefix(natural["tokens"],tokens)
            if not natural["strict"] and pivot < min(len(natural["tokens"]),len(tokens)):
                unique.setdefault(tuple(tokens),(name,pivot))
        proposals = [{"donor":name,"branch_words":list(tokens[:pivot+dose])}
                     for dose in root["doses"] for tokens,(name,pivot) in list(unique.items())[:root["max_donors"]]
                     if pivot+dose <= len(tokens)]
        passing = screen(net,tok,case,proposals,root,plan)
        out[key] = {"natural":natural,"sample_strict":len(donors),"sampled_tokens":sampled,"screened":passing}
        print(gpu,key,"sample wins",len(donors),"prefill survivors",len(passing),flush=True)
        write_json(path,{"protocol_sha256":sha(LOCK),"cases":out})
    write_json(path,{"protocol_sha256":sha(LOCK),"cases":out,"complete":True})


@torch.inference_mode()
def confirm(plan):
    root = panel.freeze()
    merged, pins = {}, {}
    for gpu in GPUS:
        path = panel.WORK / f"screen_gpu{gpu}.json"
        raw = panel.READ(path)
        verify(LOCK,raw["protocol_sha256"])
        if not raw["complete"] or list(raw["cases"]) != plan["shards"][str(gpu)]:
            raise ValueError(f"Incomplete screen on GPU {gpu}")
        merged.update(raw["cases"])
        pins[str(path)] = sha(path)
    net = oracle.parent.open_model(root["baseline"],torch.device("cuda:0"))
    tok = Tokenizer.from_file(str(Path(root["baseline"]["path"])/"tokenizer.json"))
    result = {}
    for case in root["cases"]["adapt"]:
        key = case["id"]
        if key not in merged:
            continue
        item = merged[key]
        natural = oracle.generate(net,tok,case,root)[0] if item["screened"] else item["natural"]
        row = {"native_single":natural,"sample_strict_count":item["sample_strict"],
               "sampled_tokens":item["sampled_tokens"],"attempts":[]}
        if not natural["strict"]:
            for donor in item["screened"]:
                words = donor["branch_words"]
                k = oracle.common_prefix(natural["tokens"],words)
                n = len(words)-k
                if not (0<n<=max(root["doses"]) and k<len(natural["tokens"])):
                    continue
                force = oracle.BranchPatch(case["input_ids"],natural["tokens"],words,k,n)
                try:
                    generated = oracle.generate(net,tok,case,root,branch=force)[0]
                except ValueError as err:
                    if not any(s in str(err) for s in ("not reproduced","never reached")):
                        raise
                    row["attempts"].append({"invalid":str(err)})
                    continue
                trial = donor|{"generated":generated,"first_different":k,"forced_count":n,"competitive_steps":force.steps}
                row["attempts"].append(trial)
                if generated["strict"] and force.steps:
                    row["winning"] = trial
                    break
        result[key] = row
        print("GPU0 native cached",key,"prefills",len(item["screened"]),"winning dose",
              row.get("winning",{}).get("forced_count"),flush=True)
    path = panel.WORK / "native_oracles.json"
    if path.exists():
        raise FileExistsError("Preserve the existing complete oracle result")
    write_json(path,{"protocol_sha256":sha(panel.LOCK),"search_protocol_sha256":sha(LOCK),
                     "shard_sha256":pins,"outcomes":result})
    write_json(panel.REPORT/"native_oracles.json",{"protocol_sha256":sha(panel.LOCK),"raw":str(path),
        "raw_sha256":sha(path),"search_protocol_sha256":sha(LOCK),"gpu":0,
        "summary":{k:{"sample_strict":r["sample_strict_count"],"dose":r.get("winning",{}).get("forced_count"),
        "competitive_steps":len(r.get("winning",{}).get("competitive_steps",[]))} for k,r in result.items()}})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("freeze","screen","confirm"))
    cli.add_argument("--gpu",type=int,choices=(0,*GPUS),default=0)
    args=cli.parse_args()
    plan=freeze()
    if args.command!="freeze":
        if (args.command=="confirm")!=(args.gpu==0):
            raise ValueError("Expected GPU0 for confirmation and a registered device for screening")
        with (panel.CORE.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(args.gpu)
            torch.set_float32_matmul_precision("highest")
            if args.command=="screen":
                worker(plan,args.gpu)
            else:
                confirm(plan)
