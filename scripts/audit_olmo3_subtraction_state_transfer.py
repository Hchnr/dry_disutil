"""Measure the true subtraction stage after both exact product subexpressions."""

import argparse
from pathlib import Path

from scripts import audit_olmo3_expression_arithmetic_transfer as expression
from scripts.ifeval_run import sha, verify, write_json


REPORT=expression.REPORT/"verified_subtraction_state"
WORK=expression.WORK/"verified_subtraction_state"
LOCK,OUT=REPORT/"protocol.json",REPORT/"paired.json"


def freeze():
    previous=expression.freeze()
    if LOCK.exists():
        plan=expression.NATIVE.old.READ(LOCK)
        for p,h in plan["pins"].items():
            verify(Path(p),h)
        return plan
    result=expression.NATIVE.old.READ(expression.OUT)
    verify(expression.LOCK,result["protocol_sha256"])
    if result["interventions"]:
        raise ValueError("The stage correction must be frozen before any trial outcome")
    vocab_paths=[Path(previous[k]["path"])/"tokenizer.json" for k in ("student","teacher")]
    rt,tt=[expression.NATIVE.old.Tokenizer.from_file(str(p)) for p in vocab_paths]
    cases=[]
    for row in previous["cases"]:
        if row["family"]!="product_difference":
            continue
        a,b,c,d=row["operands"]
        left,right=sum([a]*b),sum([c]*d)
        if left-right!=row["target"]["gold"]:
            raise ValueError("Incorrect verified intermediate arithmetic")
        prompt=row["question"]+f"{left} - {right} = "
        tokens=rt.encode(prompt,add_special_tokens=False).ids
        if tokens!=tt.encode(prompt,add_special_tokens=False).ids or any(
                rt.id_to_token(i)!=tt.id_to_token(i) for i in tokens):
            raise ValueError("Prompt meanings differ across roles")
        cases.append(row|{"input_ids":tokens,"question":prompt,"verified_products":[left,right]})
    plan=previous|{"cases":cases,
        "pins":previous["pins"]|{str(p):sha(p) for p in (Path(__file__),expression.LOCK,expression.OUT)},
        "scope":"Retain all 32 previously fixed product-difference calibration cases and the same downstream "
                "independent checkpoints, output budget, matched conditions and top-action gate. First expression "
                "screen elicited initial partial-product tokens, not a complete subtraction result. Supply both "
                "independently verified product values in the identical common prefix and leave the subtraction "
                "open. Only compare the next numeric action at this true arithmetic stage. No source case "
                "selection based on later free outputs, and no independent evaluation opened."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    print("frozen true subtraction states",len(cases),sha(LOCK),flush=True)
    return plan


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    a=p.parse_args()
    config=freeze()
    expression.REPORT,expression.WORK,expression.LOCK,expression.OUT=REPORT,WORK,LOCK,OUT
    if a.stage=="run":
        expression.run(config)
