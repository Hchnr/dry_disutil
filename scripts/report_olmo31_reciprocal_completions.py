"""Supplement a frozen experiment with actual EOS and box-format completion audits."""

import argparse
import csv
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from scripts import audit_math500_teacher_complementarity as exact
from scripts import olmo31_reciprocal_rope_gains as main
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

BOX = re.compile(r"\\boxed\{\s*\$?\s*(?P<number>[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:/[1-9]\d*)?)\s*\}")
DECORATION = re.compile(r"(?:\\\)|\\\]|\$|\*|\s|[.。!])")
SIMPLE_UNIT = re.compile(
    r"(?:square |cubic )?(?:dollars?|cents?|feet|foot|miles?|meters?|centimeters?|kilometers?|"
    r"yards?|inches|inch|seconds?|minutes?|hours?|days?|weeks?|months?|years?|grams?|"
    r"kilograms?|pounds?|liters?|gallons?|items?|units?|people|percent)",
    re.IGNORECASE,
)


def terminal_box(text):
    boxes=list(BOX.finditer(text))
    if boxes:
        mark=boxes[-1]
        tail=text[mark.end():]
        if not tail.strip() or (len(tail)<=40 and "\n" not in tail and
                               (not DECORATION.sub("",tail) or
                                SIMPLE_UNIT.fullmatch(tail.strip(" .!$*").removesuffix(r"\)").strip()))):
            return Fraction(mark["number"].replace(",",""))
    return None


def judgments(row, item, tokenizer):
    if row["task"]!="gsm_diag":
        return {"frozen":int(row["strict"]), "raw_eos":int(row["strict"]), "box_consensus":int(row["strict"])}
    eos=row["finish"]=="eos"
    raw_eos=bool(row["raw"] and eos)
    text=tokenizer.decode(row["generated"],skip_special_tokens=False)
    gold=Fraction(item["answer"].replace(",",""))
    prefix=exact.explicit_answer(text,eos)
    box=terminal_box(text)
    # A different explicit answer cannot be overruled by a boxed number.
    consensus=bool(raw_eos and (prefix==gold or (prefix is None and box==gold)))
    return {"frozen":int(row["strict"]), "raw_eos":int(raw_eos), "box_consensus":int(consensus)}


def summarize(plan, arms, proof_roles):
    cases={x["row"]["id"]:x["row"] for x in plan["cohort"]}
    tk=Tokenizer.from_file(plan["settings"]["tokenizer"])
    ds=("gsm_diag","mbpp_diag")
    values={k:{r:[] for r in ds} for k in ("frozen","raw_eos","box_consensus")}
    metadata={}
    for role in proof_roles:
        rs=arms[role]
        if [r["id"] for r in rs] != list(cases):
            raise ValueError("Not a paired order and exact cohort")
        metadata[role]={}
        complete=[judgments(r,cases[r["id"]],tk) for r in rs]
        for r,v in zip(rs,complete,strict=True):
            metadata[role][r["id"]]=v | {k:r[k] for k in ("task","finish","raw")} | {"new_tokens":len(r["generated"])}
        for group in ds:
            for name in values:
                values[name][group].append([v[name] for r,v in zip(rs,complete,strict=True) if r["task"]==group])
    numbers={}
    for name,cells in values.items():
        p,b=bootstrap({d:np.array(cells[d]) for d in ds},*plan["bootstrap"])
        mean,draw=p["specialty"],b["specialty"]
        lookup={r:i for i,r in enumerate(proof_roles)}
        ii,ic,im=map(lookup.__getitem__,("reciprocal","code31","math31"))
        pairs={r:paired(mean[ii]-mean[j],draw[ii]-draw[j]) for r,j in lookup.items() if j!=ii}
        pairs["stock_teacher_max"]=paired(mean[ii]-max(mean[ic],mean[im]),draw[ii]-np.maximum(draw[ic],draw[im]))
        numbers[name]={"raw_count":{d:{r:int(sum(x)) for r,x in zip(proof_roles,cells[d],strict=True)} for d in ds},
                       "paired_strict_mean":pairs}
    return numbers,metadata


def run():
    plan=main.checked()
    original=main.read(main.REPORT/"results.json")
    verify(main.PLAN,original["protocol_sha256"])
    arms={}
    for r,h in original["raw_hashes"].items():
        f=main.RAW/f"{r}.json"
        verify(f,h)
        arms[r]=main.read(f)["rows"]
    scores,metadata=summarize(plan,arms,main.ROLES)
    write_json(main.REPORT/"completion_audit.json",{"score_inputs_sha256":sha(main.REPORT/"results.json"),
               "scorer_sha256":sha(Path(__file__)),"protocol_sha256":sha(main.PLAN),
               "scope":"Post-hoc supplementary completion sensitivity using unchanged trajectories and execution. "
                       "raw_eos is raw correct and real EOS. box_consensus additionally needs the frozen explicit scorer "
                       "or a terminal numeric box with a bounded punctuation/unit tail. Promotion is still frozen.",
               "scores":scores})
    with (main.REPORT/"per_item.csv").open("w",newline="") as f:
        columns=("role","id","task","finish","raw","new_tokens","frozen","raw_eos","box_consensus")
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for role,ids in metadata.items():
            for key,item in ids.items():
                writer.writerow({"role":role,"id":key,**item})
    print(scores)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.parse_args()
    run()
