"""Test alternative executable control-flow choices without loosening the native gate."""

from pathlib import Path
import re

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_reentry_control_forks as first
from scripts.ifeval_run import sha, write_json


study,prior,driver=first.study,first.prior,first.driver
LOCK,RESULT=(study.REPORT/f"{name}.json" for name in ("equivalent_protocol","equivalent_forks"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    config=study.freeze()
    natural=study.saved(study.BASE)
    cases=prior.READ(study.CAL)
    scanner=driver.scoring.source.panel.program_score
    tok=Tokenizer.from_file(str(Path(config["model"]["path"])/"tokenizer.json"))
    frozen=[]
    for i,case in enumerate(cases):
        if case["mode"]!="reentry" or any(natural[str(s)][i]["strict"] for s in (4,1)):
            continue
        other=cases[i^1]
        for token in ("continue","pass"):
            count={}
            for shape in (4,1):
                row=natural[str(shape)][i]
                if row["terminal"] not in config["stops"]:
                    continue
                raw=tok.decode(row["tokens"],skip_special_tokens=False)
                variants=list(first.patches(raw,"reentry"))
                for kind,replaced in variants:
                    if token=="pass":
                        before=raw.splitlines(keepends=True)
                        after=replaced.splitlines(keepends=True)
                        changed=next((j for j,(x,y) in enumerate(zip(before,after,strict=True)) if x!=y),None)
                        if changed is None or not re.match(r"\s*continue\s*$",after[changed]):
                            continue
                        after[changed]=after[changed].replace("continue","pass")
                        replaced="".join(after)
                    if not scanner(case,replaced)[0]:
                        continue
                    ids=first.semantic.retokenized_tail(tok,row["tokens"],replaced)
                    step=next((j for j,(a,b) in enumerate(zip(row["tokens"],ids)) if a!=b),None)
                    if step is None:
                        continue
                    a,b=row["tokens"][step],ids[step]
                    if tok.decode([b]).strip()!=token:
                        continue
                    start=i-i%shape
                    group=cases[start:start+shape]
                    alt=list(group)
                    alt[i-start]=other
                    count[shape]={"shape":shape,"group":group,"opposite":alt,"lane":i-start,"step":step,
                                  "prefixes":[driver.words(p)[:step] for p in natural[str(shape)][start:start+shape]],
                                  "native":a,"correct":b,"wrong":a,"static_mutation":kind+"->"+token}
                    break
            if len(count)==2:
                frozen.append({"id":case["id"],"pair":case["pair"],"mode":case["mode"],
                               "token_name":token,"shapes":count})
    paths=(Path(__file__),Path(first.__file__),study.LOCK,study.BASE,first.LOCK)
    result={"pins":{str(path):sha(path) for path in paths},"gpu":4,"alternatives":frozen,
            "scope":"Keep the original rank-eight and four-logit gate unchanged. On already frozen, naturally "
                    "incorrect reentry calibration cases, treat semantically valid pass or continue as distinct action "
                    "alternatives, even when the whole original code fails the opposite specification. Validate the "
                    "single local AST mutation in both true shapes first, then one real native action and optional "
                    "one-dose same-state failure foil. No prospective programs enter selection."}
    write_json(LOCK,result)
    print("frozen equivalent real actions",[(r["id"],r["token_name"],[g["step"] for g in r["shapes"].values()])
                                             for r in frozen],flush=True)
    return prior.pinned(LOCK)


@torch.inference_mode()
def run():
    plan=freeze()
    config=study.freeze()
    if RESULT.exists():
        return study.saved(RESULT)
    rows=[]
    if plan["alternatives"]:
        with prior.gpu_lease(plan["gpu"]) as device:
            torch.set_float32_matmul_precision("highest")
            net,tok=prior.model({"models":{study.graft.ROLE:config["model"]}},study.graft.ROLE,device)
            for item in plan["alternatives"]:
                result={}
                for shape,profile in item["shapes"].items():
                    result[shape]=first.exact_release(net,tok,config,profile)
                    q=result[shape]
                    print("actual equivalent",item["id"],item["token_name"],shape,q["competition"],
                          {k:(v["strict"],len(v.get("actions",[]))) for k,v in q.items() if k in ("release","foil")},flush=True)
                successful=all(r.get("release",{}).get("strict") and r["release"]["actions"] for r in result.values())
                foil=all(r.get("foil",{}).get("actions") and not r["foil"]["strict"] for r in result.values())
                rows.append({"id":item["id"],"pair":item["pair"],"mode":item["mode"],"token_name":item["token_name"],
                             "states":result,"teachers":{},"dual_strict":successful,"negative_control":foil})
    study.store(RESULT,{"rows":rows,"certified":[r["id"] for r in rows if r["dual_strict"] and r["negative_control"]]},
                (LOCK,Path(__file__)))
    return study.saved(RESULT)


if __name__=="__main__":
    run()
