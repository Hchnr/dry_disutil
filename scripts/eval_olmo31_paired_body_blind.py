"""Independent blind code-only cohort for paired full prompts and signature completion."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import eval_olmo31_closed_loop_held as native
from scripts import olmo31_paired_body_blind_cases as author
from scripts import olmo31_paired_prompt_new_tasks as prior
from scripts.ifeval_run import sha, verify, write_json

REPORT=prior.REPORT.with_name("independent_blind_functions")
WORK=prior.WORK.with_name("independent_blind_functions")
LOCK,ROWS=REPORT/"protocol.json",WORK/"rows.json"
READ=native.official.READ
SAVE=native.official.linear.controls.panel.probe.safety.reserved.write_private
GROUPS={"code_signature":("code_completion",512),"code_full_a":("code_closed",1024),
        "code_full_b":("code_closed",1024)}
BASE={"math31":Path("data/models/olmo-math31"),"code31":Path("data/models/olmo-code31")}
PREVIOUS=prior.ROWS,native.ROWS,Path(
    "/tmp/dry_disutil_20261218/olmo31_ffn_tie_rounding/teacher_branch/code_writeback_confirmation/cases.json"
)


def verified(record):
    family,name,args,description,body,examples=record
    stub=f'def {name}({args}):\n    """{description}"""\n'
    tests=[f"assert {name}(*{params!r}) == {answer!r}" for params,answer in examples]
    whole=stub+body
    case={"id":f"paired-body-blind/{family}/{name}","family":family,"task":"humaneval",
          "question":stub,"tests":tests}
    if len(tests)<6 or len(set(tests))!=len(tests) or check(whole,tests)!="pass":
        raise ValueError(f"Independent reference failed isolated execution: {name}")
    if not native.official.judge("code_completion",case,body)["correct"]:
        raise ValueError(f"Reference failed the actual signature scorer: {name}")
    block="```python\n"+whole+"```"
    if not native.official.judge("code_closed",case,block)["correct"]:
        raise ValueError(f"Reference failed the actual full-program scorer: {name}")
    return name,case


def freeze():
    if LOCK.exists():
        p=READ(LOCK)
        for f,d in p["pins"].items():
            verify(f,d)
        verify(ROWS,p["rows_sha256"])
        return p
    # References and their test gold come entirely from the independent author.
    # Earlier evaluation inputs are used only to exclude duplicate names/inputs.
    with ThreadPoolExecutor(8) as validators:
        written=list(validators.map(verified,author.fixtures()))
    safe=native.official.linear.controls.panel.probe.safety.outside_scope
    if any(safe(q["question"]) for _,q in written):
        raise ValueError("Only ordinary independent pure-function tasks are in scope")
    keys=set()
    questions=set()
    ids=set()
    for f in PREVIOUS:
        for group,rows in READ(f).items():
            for q in rows:
                s=q["question"]
                if group.startswith("code"):
                    keys.update(re.findall(r"(?m)^def (\w+)\(",s))
                questions.add(native.official.stable_text(s))
                if "input_ids" in q:
                    ids.add(tuple(q["input_ids"]))
    rows={group:[] for group in GROUPS}
    tok=[Tokenizer.from_file(str(root/"tokenizer.json")) for root in BASE.values()]
    for name,q in written:
        stub=q["question"]
        if name in keys or native.official.stable_text(stub) in questions:
            raise ValueError(f"An existing evaluation signature overlaps this blind function {name}")
        templates={
            "code_signature":stub,
            "code_full_a":"Fill in the body and show the entire function. "
                          "Present the result as Python code between triple backticks.\n\n"+stub,
            "code_full_b":"A grader will run the code below after you finish it.\n\n"+stub
                          +"\nGive the finished definition as a single Markdown code block with language python.",
        }
        for group,text in templates.items():
            encoded=tok[0].encode(text,add_special_tokens=False).ids
            if not encoded or encoded!=tok[1].encode(text,add_special_tokens=False).ids or tuple(encoded) in ids:
                raise ValueError(f"Cross-tokenizer mismatch or exact old duplicate {name}/{group}")
            ids.add(tuple(encoded))
            rows[group].append(q | {"prompt":text,"input_ids":encoded})
    sizes={g:len(rows[g]) for g in GROUPS}
    if sizes!=dict.fromkeys(GROUPS,12):
        raise ValueError("Expected 12 distinct pure-function items in every format")
    shapes={}
    full_width=max(len(q["input_ids"]) for g in ("code_full_a","code_full_b") for q in rows[g])
    for group,(_,cap) in GROUPS.items():
        width=max(len(q["input_ids"]) for q in rows[group]) if group=="code_signature" else full_width
        width=(width+63)//64*64
        shapes[group]={"prompt_width":width,"cap":cap,"context":(width+cap+127)//128*128}
    prior_protocol=READ(native.LOCK)
    files=(Path(__file__),Path(author.__file__),Path(prior.__file__),Path(native.__file__),native.LOCK,*PREVIOUS,
           Path("src/drydistill/code_test.py"),Path("src/drydistill/_isolated_python.py"),
           Path("src/drydistill/generation.py"),Path("src/drydistill/olmo_fixed_shape_decode.py"))
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    SAVE(ROWS,rows)
    p={"pins":{str(f):sha(f) for f in files},"rows_sha256":sha(ROWS),"counts":sizes,
       "assertions":sum(len(r["tests"]) for r in rows["code_signature"]), "batch":8,
       "parameters":prior_protocol["parameters"],"stops":prior_protocol["stops"],"shape":shapes,
       "scope":"Independent author-only pure offline function tasks. Authoring did not read the fit or "
               "its source functions; earlier evaluation inputs were used only for exact content dedupe. "
               "All references pass executed assertions through both program scoring paths. The two full "
               "wordings exactly match the prior template. No blind output is opened for construction."}
    write_json(LOCK,p)
    print("sealed",sizes,p["assertions"],sha(LOCK),flush=True)
    return p


def register(role,path,p):
    target=Path(path).resolve()
    weights=sorted(target.glob("*.safetensors"))
    if not weights or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*",role):
        raise ValueError("Need a fixed role and standard local checkpoint")
    model={"path":str(target),"shards":{q.name:sha(q) for q in weights},
           "metadata":{n:sha(target/n) for n in ("config.json","tokenizer.json")}}
    receipt=REPORT/role/"model.json"
    receipt.parent.mkdir(exist_ok=True,parents=True)
    saved={"protocol_sha256":sha(LOCK),"model":model,"parameters":p["parameters"]}
    if receipt.exists() and READ(receipt)!=saved:
        raise ValueError("The physical checkpoint for this role has changed")
    if not receipt.exists():
        write_json(receipt,saved)
    return model


def read_packet(role,group,k):
    e=READ(REPORT/role/f"{group}_{k:02d}.json")
    verify(LOCK,e["protocol_sha256"])
    verify(e["raw"],e["sha256"])
    verify(REPORT/role/"model.json",e["model_receipt_sha256"])
    return READ(e["raw"])


@torch.inference_mode()
def run(role,path,device,formats):
    p=freeze()
    spec=register(role,path,p)
    folder=Path(spec["path"])
    tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    model=native.official.BASE.common.load_model(folder,device)
    if (sum(x.numel() for x in model.parameters())!=p["parameters"]
            or any(x.dtype!=torch.bfloat16 for x in model.parameters())):
        raise ValueError("Different native parameter budget or dtype")
    private=WORK/role
    private.mkdir(parents=True,exist_ok=True,mode=0o700)
    book=READ(ROWS)
    for group in formats:
        judge=GROUPS[group][0]
        shape=p|{"shape":{judge:p["shape"][group]}}
        for k in range(0,len(book[group]),p["batch"]):
            block=book[group][k:k+p["batch"]]
            if any(q["input_ids"]!=tok.encode(q["prompt"],add_special_tokens=False).ids for q in block):
                raise ValueError("Physical checkpoint token coordinates differ on the sealed inputs")
            name=f"{group}_{k:02d}.json"
            proof=REPORT/role/name
            if proof.exists():
                records=read_packet(role,group,k)
            else:
                records=native.packet(model,tok,block,shape,judge)
                raw=private/name
                SAVE(raw,records)
                write_json(proof,{"protocol_sha256":sha(LOCK),"model_receipt_sha256":sha(REPORT/role/"model.json"),
                                  "raw":str(raw),"sha256":sha(raw)})
            if sorted(q["id"] for q in records)!=sorted(q["id"] for q in block):
                raise ValueError("Incomplete or incorrectly paired packet")
            print(role,group,k,sum(q["correct"] for q in records),len(records),flush=True)


def report(roles):
    p=freeze()
    rec={}
    for r in roles:
        groups={}
        for g,count in p["counts"].items():
            data=[q for k in range(0,count,p["batch"]) for q in read_packet(r,g,k)]
            groups[g]={q["id"]:bool(q["correct"]) for q in data}
            if len(groups[g])!=count:
                raise ValueError("Invalid full-format paired output inventory")
        paired=sum(a and groups["code_full_b"][k] for k,a in groups["code_full_a"].items())
        rec[r]={"counts":{k:sum(v.values()) for k,v in groups.items()},"both_full":paired,"per_case":groups}
    write_json(REPORT/"comparison.json",{"protocol_sha256":sha(LOCK),"roles":rec})
    print({r:{x:y for x,y in v.items() if x!="per_case"} for r,v in rec.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    sub.add_parser("freeze")
    evaluate=sub.add_parser("run")
    evaluate.add_argument("--role",required=True)
    evaluate.add_argument("--checkpoint",required=True)
    evaluate.add_argument("--device",default="cuda:0")
    evaluate.add_argument("--formats",nargs="+",choices=GROUPS,default=list(GROUPS))
    combine=sub.add_parser("report")
    combine.add_argument("roles",nargs="+")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="run":
        run(args.role,args.checkpoint,args.device,args.formats)
    else:
        report(args.roles)
