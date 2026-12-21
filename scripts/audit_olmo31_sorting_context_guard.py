"""Capture native first-action constraints on independent MBPP program histories."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill import generation
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_ordering_slot_transport as sorting
from scripts.ifeval_run import sha,verify,write_json


study = sorting.study
REPORT = study.REPORT/"context_guard"
WORK = study.WORK/"context_guard"
LOCK = REPORT/"activation_protocol.json"
CORPUS = Path("data/diagnostics/mbpp_author_full.jsonl")
PUBLIC = Path("data/diagnostics/humaneval.jsonl")
CAP = 256
BATCH = 4


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def shingles(text):
    words = re.findall(r"[a-z]+",text.lower())
    return set(zip(*(words[i:] for i in range(6))))


def fixture(row,blocked,tok):
    if row["test_setup_code"].strip() or len(row["test_list"])!=3:
        return None
    code = row["code"]
    try:
        native = ast.parse(code)
        fn = next(c for c in native.body if isinstance(c,ast.FunctionDef))
    except (SyntaxError,StopIteration):
        return None
    text = " ".join(row["text"].split())
    if fn.name in blocked["names"] or shingles(text)&blocked["shingles"] or '"""' in text:
        return None
    case = {"id":f"mbpp-guard-{row['task_id']}","function":fn.name,"task":"humaneval",
            "tests":row["test_list"],"category":"order" if re.search(r"\bsort|\.sort\(",code+" "+text,re.I) else "other"}
    if not study.SCORER(case,study.FENCE+code+"\n"+chr(96)*3)[0]:
        return None
    prompt = f'def {fn.name}({ast.unparse(fn.args)}):\n    """{text}"""\n'
    return case | {"question":prompt,"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids}


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    plan = study.freeze()
    parent = plan["models"]["fixed_masked"]
    tok = Tokenizer.from_file(str(Path(parent["path"])/"tokenizer.json"))
    public = load_rows(PUBLIC)
    blocked = {"names":{case["entry"] for case in public},"shingles":set().union(
        *(shingles(case["question"]) for case in public))}
    rows = load_rows(CORPUS)
    rows.sort(key=lambda row:hashlib.sha256(f"202612201031/{row['task_id']}".encode()).digest())
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True,mode=0o700)
    specs = {}
    for arm,lo,hi,quota in (("fit",601,974,(16,16)),("canary",511,600,(7,16))):
        selected = {"order":[],"other":[]}
        for row in rows:
            if not lo<=row["task_id"]<=hi:
                continue
            candidate = fixture(row,blocked,tok)
            if candidate is None or candidate["function"] in {q["function"] for r in selected.values() for q in r}:
                continue
            bucket = candidate["category"]
            if len(selected[bucket]) < quota[bucket=="other"]:
                selected[bucket].append(candidate)
            if tuple(map(len,selected.values()))==quota:
                break
        if tuple(map(len,selected.values()))!=quota:
            raise ValueError(f"Insufficient predeclared guard tasks for {arm}: {tuple(map(len,selected.values()))}")
        output = [q for batch in selected.values() for q in batch]
        blocked["names"].update(q["function"] for q in output)
        path = WORK/f"{arm}_cases.json"
        write_json(path,output)
        specs[arm] = {"case_path":str(path),"sha256":sha(path),"counts":list(quota)}
    paths = (Path(__file__),CORPUS,PUBLIC,study.LOCK,sorting.CANDIDATE,sorting.CHECK)
    result = {"pins":{str(p):sha(p) for p in paths},"cases":specs,"batch":BATCH,"cap":CAP,
              "token":10839,"scope":"Standalone MBPP train histories for guard fitting and disjoint validation "
              "canaries. Existing HumanEval text and entry names only exclude overlapping fit prompts. "
              "Seven ordering cases passed canary preflight, before model execution."}
    write_json(LOCK,result)
    return result


def cases(locked,arm):
    spec = locked["cases"][arm]
    path = Path(spec["case_path"])
    verify(path,spec["sha256"])
    return study.READ(path)


class NativeTrace:
    def __init__(self,token):
        self.token = token
        self.states,self.winners,self.rivals,self.values = [],[],[],[]

    def collect(self,module,args,logits):
        state = args[0][:,-1,:]
        row = logits[:,-1,:]
        self.states.append(state.detach().clone())
        self.winners.append(row.argmax(-1))
        other = row.clone()
        other[:,self.token] = -torch.inf
        best = other.max(-1)
        self.rivals.append(best.indices)
        self.values.append(torch.stack((row[:,self.token],best.values),dim=-1))


@torch.inference_mode()
def generate(model,tok,records,settings,stops,collect=False):
    trace_rows,states,marks = [],[],[]
    pad = model.config.pad_token_id
    config = GenerationConfig(max_new_tokens=settings["cap"],do_sample=False,pad_token_id=pad,
                              eos_token_id=sorted(stops),use_cache=True)
    with olmo_layer_rope(model):
        for n in range(0,len(records),settings["batch"]):
            block = records[n:n+settings["batch"]]
            enc = [q["input_ids"] for q in block]
            width = max(map(len,enc))
            ids = [[pad]*(width-len(seq))+seq for seq in enc]
            mask = [[0]*(width-len(seq))+[1]*len(seq) for seq in enc]
            trace = NativeTrace(settings["token"]) if collect else None
            hook = model.lm_head.register_forward_hook(trace.collect) if collect else None
            try:
                result = model.generate(input_ids=torch.tensor(ids,device=model.device),
                                        attention_mask=torch.tensor(mask,device=model.device),
                                        generation_config=config).tolist()
            finally:
                if hook is not None:
                    hook.remove()
            if collect:
                x = torch.stack(trace.states,dim=1).cpu()
                a = torch.stack(trace.winners,dim=1).cpu().numpy()
                b = torch.stack(trace.rivals,dim=1).cpu().numpy()
                logits = torch.stack(trace.values,dim=1).float().cpu().numpy()
            for lane,(q,seq,expected) in enumerate(zip(block,result,ids,strict=True)):
                if seq[:width]!=expected:
                    raise ValueError("Padded MBPP prompt drift")
                generated = seq[width:]
                stop = next((j for j,t in enumerate(generated) if t in stops),None)
                text = tok.decode(generated[:stop],skip_special_tokens=False)
                verdict = generation.score(q,text)
                count = len(generated) if stop is None else stop+1
                if collect:
                    if generated[:count] != a[lane,:count].tolist():
                        raise ValueError("Captured BF16 native top choice and generated sequence differ")
                    states.append(x[lane,:count].contiguous().view(torch.int16).numpy())
                    marks.append(np.column_stack((a[lane,:count],b[lane,:count],logits[lane,:count])))
                trace_rows.append({"id":q["id"],"correct":bool(verdict["correct"]),
                                   "strict":bool(verdict["correct"]) and stop is not None,"tokens":generated[:count],
                                   "natural_eos":stop is not None,"category":q["category"]})
            print("native",len(trace_rows),sum(q["correct"] for q in trace_rows),flush=True)
    return trace_rows,states,marks


def capture(gpu):
    locked = freeze()
    records = cases(locked,"fit")
    plan = study.freeze()
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        net,tok = study.open_role(plan,"fixed_masked",device)
        rows,x,y = generate(net,tok,records,locked,plan["stops"],collect=True)
    binary = WORK/"fit_activations.npz"
    np.savez(binary,states=np.concatenate(x),marks=np.concatenate(y))
    write_json(REPORT/"fit_activations.json",{"pins":{str(LOCK):sha(LOCK),str(binary):sha(binary)},
                                             "gpu":gpu,"rows":rows,"positions":sum(len(q["tokens"]) for q in rows)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","collect"))
    cli.add_argument("--gpu",type=int,default=7)
    args=cli.parse_args()
    if args.stage=="freeze":
        print(freeze()["cases"],flush=True)
    else:
        capture(args.gpu)
