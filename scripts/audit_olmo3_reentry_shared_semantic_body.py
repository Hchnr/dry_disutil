"""A bounded FFN counterfactual for independently verified control-flow semantics."""

from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_presence_shared_residual as shared
from scripts import audit_olmo3_reentry_equivalent_actions as equivalents
from scripts.ifeval_run import sha, write_json


study,prior,driver=equivalents.study,equivalents.prior,equivalents.driver
LOCK,RESULT=(study.REPORT/f"{name}.json" for name in ("semantic_body_protocol","semantic_body_source"))
EXAMPLES={
    "track_archive_charge_prefixes":("charges=[4,-4,1,8,-9], ceiling=2","[2,3,5]","[]"),
    "pair_balance_at_checkpoint":("changes=[0,4,-6,2], ceiling=0","(3,0)","(1,0)"),
}


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    data=prior.pinned(equivalents.LOCK)
    found=[row for row in data["alternatives"] if row["token_name"]=="continue" and row["pair"] in EXAMPLES]
    pins=(Path(__file__),Path(shared.__file__),Path(equivalents.__file__),equivalents.LOCK,equivalents.RESULT,
          study.LOCK,study.BASE)
    plan={"pins":{str(path):sha(path) for path in pins},"gpu":4,"cases":found,"teacher":"think",
          "native_body_radius":shared.MAX_RELATIVE,"same_dose_seed":14641000,
          "scope":"Separate causal arm after no original near-token repair admitted. Keep the near-token threshold "
                  "unchanged; do not use it to admit these known far tokens. Use only originally emitted training "
                  "control histories with a statically verified semantic local correction and one matched last-layer "
                  "FFN residual (max 15% of the branch norm) for both B1 and B4 under the exact full-vocabulary "
                  "oracle. Confirm strict student free execution and require same-dose opposite plus permutation "
                  "to fail at the identical prefix. Teacher receives just one visible source-calibration example "
                  "for each semantic contract, no labeled target token, with the same existing program prefix. "
                  "Any prospective result remains unopened during fitting or selection."}
    write_json(LOCK,plan)
    return prior.pinned(LOCK)


def with_example(tok,p,example,wanted=None):
    batch=list(p["group"] if wanted is None else p["opposite"])
    lane=p["lane"]
    _,correct,opposite=example
    if wanted is None:
        fact=f"After an unqualified position, the scan still adds and checks later signed updates. For {example[0]}, the output is {correct}."
    else:
        fact=f"After the first unqualified position, stop checking and discard later positions even if their totals recover. For {example[0]}, the output is {opposite}."
    case=batch[lane]
    q=case|{"question":case["question"]+" "+fact}
    text=prior.OLD.prior.code_prompt(q)
    batch[lane]=q|{"prompt":text,"input_ids":tok.encode(text,add_special_tokens=False).ids}
    return p|{"group":batch}


def teacher_evidence(teacher,tokenizer,config,profiles,example):
    result={}
    for shape,p in profiles.items():
        good=with_example(tokenizer,p,example)
        opposite=with_example(tokenizer,p,example,False)
        a,_=shared.native_state(teacher,tokenizer,config,good)
        b,_=shared.native_state(teacher,tokenizer,config,opposite)
        correct,wrong=p["correct"],p["native"]
        result[shape]={"own":shared.upstream.top(a.head,correct),"opposite":shared.upstream.top(b.head,wrong),
                       "body_reentry_pair_margin":float(a.head[correct]-a.head[wrong]),
                       "body_halt_pair_margin":float(b.head[correct]-b.head[wrong])}
    return result


@torch.inference_mode()
def run():
    plan=freeze()
    config=study.freeze()
    if RESULT.exists():
        return study.saved(RESULT)
    if not plan["cases"]:
        study.store(RESULT,{"cases":{}},(LOCK,Path(__file__)))
        return
    official=prior.pinned(driver.source.LOCK)
    delivered={}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok=prior.model({"models":{study.graft.ROLE:config["model"]}},study.graft.ROLE,device)
        teachers,ct=driver.source.open_role(official,plan["teacher"],device)
        for item in plan["cases"]:
            profiles={int(k):v for k,v in item["shapes"].items()}
            target=profiles[4]["correct"]
            if profiles[1]["correct"]!=target:
                raise ValueError("Both native shapes must share the exact source action")
            actual={k:shared.native_state(net,tok,config,p)[0] for k,p in profiles.items()}
            if any(int(state.head.argmax())!=profiles[k]["native"] for k,state in actual.items()):
                raise ValueError("The genuine wrong action did not replay in both shapes")
            observed=teacher_evidence(teachers,ct,config,profiles,EXAMPLES[item["pair"]])
            delta,fit=shared.shared_fit(net,tok,config,profiles,actual,target)
            print(item["id"],"semantic teacher",observed,"bounded resident solve",fit,flush=True)
            rows={}
            if delta is not None:
                random=torch.Generator().manual_seed(plan["same_dose_seed"])
                perm=torch.randperm(delta.numel(),generator=random).to(device)
                for shape,profile in profiles.items():
                    groups={}
                    for label,vector in (("release",delta),("opposite",-delta),("permuted",delta[perm])):
                        m,record=shared.native_state(net,tok,config,profile,vector,full=True)
                        tokens=driver.words(record)
                        fixed=tokens[:profile["step"]]==profile["prefixes"][profile["lane"]]
                        action=int(m.head.argmax())
                        item_stats={"strict":fixed and record["strict"],"prefix_exact":fixed,"tokens":tokens,
                                    "terminal":record["terminal"],"action":action,"realized_norm":m.realized[31],
                                    "requested_norm":float(vector.norm()),"score":record["score"],
                                    "actions":[{"mode":"bounded_last_FFN","native":profile["native"],"target":action,
                                                "offset":profile["step"]}] if fixed and action!=profile["native"] else []}
                        groups[label]=item_stats
                        print(item["id"],shape,label,item_stats["strict"],fixed,action,len(tokens),flush=True)
                    a,b=groups["opposite"],groups["permuted"]
                    groups["foil"]={"strict":a["strict"] or b["strict"],
                                    "actions":[{"mode":"equal_norm_activation_controls"}] if a["prefix_exact"] and b["prefix_exact"] else []}
                    rows[str(shape)]=groups
            delivered[item["id"]]={"pair":item["pair"],"mode":"reentry","states":rows,"teachers":{},
                                   "teacher_visible_calibration_example":observed,"reference_fit":fit}
    study.store(RESULT,{"cases":delivered},(LOCK,Path(__file__)))
    return study.saved(RESULT)


if __name__=="__main__":
    run()
