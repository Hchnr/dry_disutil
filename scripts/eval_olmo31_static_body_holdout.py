"""Run exact free-generation scoring on the independent source-blind functions."""

import argparse
import fcntl
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import eval_olmo31_completion_phase as phase
from scripts import eval_olmo31_paired_body_blind as blind
from scripts import olmo31_static_body_holdout_cases as author
from scripts.ifeval_run import sha, verify, write_json

study = phase.study
REPORT = phase.REPORT / "static_body_transport" / "author_holdout"
WORK = phase.WORK / "static_body_transport" / REPORT.name
LOCK, ROWS = REPORT/"protocol.json", WORK/"rows.json"
ROLES = ("math_forward","math31","code31","forward","reverse")
VIEWS = {
    "artifact": None,
    "empty": None,
    "standalone": ("Write a working Python definition for the function specified below.",
                   "Return the implementation inside exactly one Python Markdown fence. Include the complete function."),
    "neutral_control": None,
}


def freeze():
    base, _ = phase.freeze()
    if LOCK.exists():
        saved = phase.READ(LOCK)
        for path,digest in saved["pins"].items():
            verify(path,digest)
        verify(ROWS,saved["rows_sha256"])
        return base | {"shape":saved["shape"]},saved
    refs = {"artifact":"new_artifact","empty":"exact_empty","neutral_control":"new_boundary"}
    templates = {k:phase.FAMILY[refs[k]] if k in refs else pair for k,pair in VIEWS.items()}
    with ThreadPoolExecutor(8) as pool:
        functions = [q for _,q in pool.map(blind.verified,author.fixtures())]
    known = phase.READ(phase.ROWS)
    prior_questions = [q["question"] for pts in known.values() for q in pts]
    prior_questions.extend(q["question"] for q in study.EVAL.prompts("official")["code_closed"])
    names = lambda rows: set(re.findall(r"(?m)^def (\w+)\(","\n".join(rows)))
    novel = names([q["question"] for q in functions])
    if len(novel) != 24 or novel.intersection(names(prior_questions)):
        raise ValueError("The independent function identities overlap the construction panel")
    root = Path(base["models"]["math_forward"]["path"])
    vocab = root/"tokenizer.json"
    tok = Tokenizer.from_file(str(vocab))
    rows = {}
    for view,(stem, ending) in templates.items():
        data = []
        for q in functions:
            prompt = stem+"\n\n"+q["question"]+"\n"+ending
            ids = tok.encode(prompt+study.BREAK,add_special_tokens=False).ids
            if ids[:-1] != tok.encode(prompt,add_special_tokens=False).ids:
                raise ValueError("Whitespace did not remain one independent token")
            data.append(q | {"input_ids":ids,"prompt":prompt+study.BREAK,"format":"fenced",
                             "target":base["targets"]["fenced"]})
        rows[view] = data
    width = (max(len(q["input_ids"]) for data in rows.values() for q in data)+63)//64*64
    cap = base["shape"]["fresh"]["cap"]
    shape = {"fresh":{"prompt_width":width,"cap":cap,"context":(width+cap+127)//128*128}}
    pins = (Path(__file__),Path(author.__file__),Path(blind.__file__),phase.LOCK,phase.ROWS,vocab,
            phase.REPORT/"static_body_transport"/"protocol.json")
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,mode=0o700,parents=True)
    phase.SAVE(ROWS,rows)
    plan = {"pins":{str(p):sha(p) for p in pins},"rows_sha256":sha(ROWS),"shape":shape,"roles":list(ROLES),
            "views":list(templates),"primary":list(templates)[:3],"width":len(functions),
            "assertions":sum(len(q["tests"]) for q in functions),"resamples":30000,"seed":92083,
            "scope":"Independent source-blind authors and no evaluation feedback for model creation. "
                    "Greedy unforced native BF16 output. Stronger-than-control evidence requires primary "
                    "execution, strict single-block format and natural EOS with positive paired bounds. "
                    "Report the fourth phrasing as a separate retained-quality control."}
    write_json(LOCK,plan)
    return base | {"shape":shape},plan


def model_spec(base, role):
    if role in study.ROLES:
        return base["models"][role]
    from scripts import export_olmo31_sparse_body_transport as export

    receipts = phase.READ(export.RECEIPT)
    return receipts["models"][role]


@torch.inference_mode()
def run(base, plan, role, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = model_spec(base,role)
    net,tok = study.load(base,spec,device)
    rows = phase.READ(ROWS)
    n = base["batch"]
    with decoder_layer_rope():
        dec = study.native_decoder(net,base,"fresh")
        for view in plan["views"]:
            f = REPORT/f"{role}_{view}.json"
            if f.exists():
                receipt = phase.READ(f)
                verify(LOCK,receipt["protocol_sha256"])
                verify(receipt["raw"],receipt["sha256"])
                if receipt["shards"] != spec["shards"]:
                    raise ValueError("The evaluation model changed")
                continue
            cases = rows[view]
            scores = [q for i in range(0,len(cases),n) for q in study.packet(dec,tok,cases[i:i+n],base,"fresh")]
            for q in scores:
                text = tok.decode(q["tokens"],skip_special_tokens=False)
                q["strict_format"] = phase.strict.matching_format("fenced",text)
            raw = WORK/f.name
            phase.SAVE(raw,scores)
            count = {"opening":sum(q["requested_opening"] for q in scores),
                     "execution":sum(q["correct"] for q in scores),"eos_execution":sum(q["strict"] for q in scores),
                     "joint":sum(q["strict"] and q["strict_format"] for q in scores)}
            write_json(f,{"protocol_sha256":sha(LOCK),"shards":spec["shards"],
                          "raw":str(raw),"sha256":sha(raw),"counts":count})
            print(role,view,count,flush=True)


def compare(plan,role_list):
    data,pins,resamples = {},{},{}
    for role in role_list:
        data[role] = {}
        for view in plan["views"]:
            f = REPORT/f"{role}_{view}.json"
            r = phase.READ(f)
            verify(LOCK,r["protocol_sha256"])
            verify(r["raw"],r["sha256"])
            pins[str(f)] = sha(f)
            data[role][view] = {q["id"]:q for q in phase.READ(r["raw"])}
    ids = sorted(data[role_list[0]][plan["views"][0]])
    if any(set(panel)!=set(ids) for a in data.values() for panel in a.values()):
        raise ValueError("Independent role outputs do not share the same 24 functions")
    draws = np.random.default_rng(plan["seed"]).integers(len(ids),size=(plan["resamples"],len(ids)))
    counts = {role:{view:{m:sum(q[f] for q in panel.values()) for m,f in
                         (("opening","requested_opening"),("execution","correct"),("eos_execution","strict"))}
                    | {"joint":sum(q["strict"] and q["strict_format"] for q in panel.values())}
                    for view,panel in panes.items()} for role,panes in data.items()}
    for cohort,views in (("primary",plan["primary"]),("control",[plan["views"][-1]])):
        by_role = {role:100*np.array([[row["strict"] and row["strict_format"] for row in
                                      (panels[v][k] for k in ids)] for v in views]).mean(0)
                   for role,panels in data.items()}
        scores = {role:row[draws].mean(1) for role,row in by_role.items()}
        lead = "forward" if "forward" in data else "math_forward"
        ref = {role:[role] for role in data if role != lead}
        if {"code31","math31"} <= data.keys():
            ref["strongest_complete"] = ["math31","code31"]
        resamples[cohort] = {}
        for against,keys in ref.items():
            delta = scores[lead]-np.maximum.reduce([scores[key] for key in keys])
            resamples[cohort][against] = {
                "difference_pp":float(by_role[lead].mean()-max(by_role[k].mean() for k in keys)),
                "ci95_pp":np.quantile(delta,[.025,.975]).tolist()}
    out = REPORT/("comparison.json" if "forward" in data else "baselines.json")
    write_json(out,{"protocol_sha256":sha(LOCK),"pins":pins,"counts":counts,"pairing":resamples})
    print(counts,resamples,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("freeze","report","baselines",*ROLES))
    cli.add_argument("--gpu",type=int,default=3)
    args = cli.parse_args()
    base,plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK),flush=True)
    elif args.role in ("report","baselines"):
        compare(plan,ROLES if args.role=="report" else ROLES[:3])
    else:
        lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            run(base,plan,args.role,args.gpu)
