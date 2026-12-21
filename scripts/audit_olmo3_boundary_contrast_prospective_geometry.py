"""Measure the already frozen physical contrast at newly revealed operation states."""

from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_boundary_contrast_prospective as check
from scripts.ifeval_run import sha, write_json


physical,experiment,prior=check.physical,check.experiment,check.prior
LOCK,OUT=(experiment.REPORT/f"{name}.json" for name in ("prospective_geometry_protocol","prospective_geometry"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    final=prior.pinned(check.PAIRED)
    if final["paired"]["all"]["n"]!=12:
        raise ValueError("Post-score diagnostics require the complete independent paired assessment")
    config=check.freeze()
    cases=prior.READ(experiment.HOLD)
    raw=experiment.rows(check.BASE)
    oracle=physical.signal.oracle
    verify_code=experiment.driver.scoring.source.panel.program_score
    tokenizer=Tokenizer.from_file(str(Path(config["roles"]["student"]["path"])/"tokenizer.json"))
    selected=[]
    for i,case in enumerate(cases):
        if case["stratum"]!="boundary" or case["side"]!="inclusive":
            continue
        other=cases[i^1]
        if case["function"]!=other["function"]:
            raise ValueError("The post-score semantic counterpart changed")
        for shape in (4,1):
            row=raw[str(shape)][i]
            if not row["strict"]:
                continue
            rendered=tokenizer.decode(row["tokens"],skip_special_tokens=False)
            if verify_code(other,rendered)[0]:
                continue
            for edit in physical.signal.toggles(rendered):
                if not verify_code(other,edit)[0] or verify_code(case,edit)[0]:
                    continue
                words=oracle.retokenized_tail(tokenizer,row["tokens"],edit)
                step=next((j for j,(a,b) in enumerate(zip(words,row["tokens"])) if a!=b),None)
                if step is None or set((words[step],row["tokens"][step]))!={366,2717}:
                    continue
                start=i-i%shape
                group=cases[start:start+shape]
                history=[experiment.driver.words(r)[:step] for r in raw[str(shape)][start:start+shape]]
                profiles={}
                for mode,prompt in (("inclusive",case),("strict",other)):
                    copy=list(group)
                    copy[i-start]=prompt
                    profiles[mode]={"shape":shape,"step":step,"lane":i-start,"group":copy,"prefixes":history}
                selected.append({"shape":shape,"id":case["id"],"profiles":profiles,
                                 "correct":{"inclusive":row["tokens"][step],"strict":words[step]}})
                break
    pins=(Path(__file__),check.LOCK,check.PAIRED,check.BASE,physical.MODEL,physical.FIT,physical.RELOAD)
    result={"pins":{str(path):sha(path) for path in pins},"profiles":selected,"gpu":4,
            "scope":"After completed prospective scoring, apply the source-frozen AST selection rule to actual native "
                    "inclusive paths. Reuse exactly the same body states, because physical audit proved all other "
                    "tensors equal. Compare own/counterfactual margins of the two physical readouts. No retrospective "
                    "fit, metric switching, or checkpoint selection."}
    write_json(LOCK,result)
    return result


@torch.inference_mode()
def run():
    selected=freeze()
    if OUT.exists():
        return prior.pinned(OUT)
    config=check.freeze()
    results=[]
    with prior.gpu_lease(selected["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok=prior.model({"models":{"student":config["roles"]["student"]}},"student",device)
        ids=torch.tensor([366,2717],device=device)
        old=net.lm_head.weight.index_select(0,ids).clone()
        new=prior.head_rows(config["roles"]["teacher_contrast"],[366,2717])
        for case in selected["profiles"]:
            row={"shape":case["shape"],"id":case["id"],"modes":{}}
            for mode,profile in case["profiles"].items():
                physical.install(net,ids,old)
                state=physical.geometry.capture(net,tok,config,profile)
                correct=case["correct"][mode]
                before=physical.geometry.top(state.head,correct)
                physical.install(net,ids,new)
                full=net.lm_head(state.hidden)[profile["lane"],-1].float()
                after=physical.geometry.top(full,correct)
                row["modes"][mode]={"before":before,"after":after,"gain":after["margin_over_other"]-before["margin_over_other"]}
            results.append(row)
            print(row["id"],row["shape"],{k:v["gain"] for k,v in row["modes"].items()},flush=True)
    summary={"pins":{str(LOCK):sha(LOCK)},"diagnostics":results}
    write_json(OUT,summary)
    return summary


if __name__=="__main__":
    run()
