"""Use matched native logits and equal-dose foil for the certified code fork."""

from pathlib import Path

import torch

from scripts import eval_olmo3_presence_late_teacher as late
from scripts import eval_olmo3_presence_teacher_frontier as primary
from scripts.ifeval_run import sha, write_json
from unittest.mock import patch


prior, graft = primary.prior, primary.graft
LOCK, OUT = (primary.REPORT/f"{name}.json" for name in ("geometry_protocol","geometry_receipt"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    release = primary.saved(primary.RELEASE)
    native = primary.saved(primary.BASE)
    strict = sorted(release["paths"],key=lambda r:(r["id"],r["shape"]))
    if not strict:
        raise ValueError("The native geometry study requires actual strict continuation after a teacher action")
    case = strict[0]["id"]
    matched = [r for r in strict if r["id"]==case]
    if len(matched)!=2 or any(len(r["actions"])!=1 for r in matched):
        raise ValueError("The mechanism comparison requires exactly one observed action in each shape")
    lookup = {row["id"]:row for row in native["b4"]}
    deps = (Path(__file__),Path(primary.__file__),Path(late.__file__),primary.LOCK,primary.BASE,primary.TEACHER,primary.RELEASE)
    plan = {"pins":{str(p):sha(p) for p in deps},"paths":matched,"b4_native_baselines":lookup,
            "scope":"Deterministically take the first admitted single competitive teacher action in both shapes. "
                    "Reproduce the exact common pre-fork token IDs, including B4 sibling prefixes. Cross the two "
                    "actual BF16 hidden tensors with both complete native readout matrices, keeping each original stride. "
                    "A/A check full-logit exactness. Separately force the eligible best different action once, if "
                    "available, then same-model free continuation. Geometry is attribution on a frozen training case, "
                    "never a held-out test or evidence of generalization."}
    write_json(LOCK,plan)
    return plan


@torch.inference_mode()
def capture(net,tok,plan,groups,anchors,step):
    calls, states = [],[]

    def observe(_module,args,result):
        calls.append(1)
        if len(calls)!=step+1:
            return
        source = args[0]
        matched = torch.empty_strided(source.shape,source.stride(),device=source.device,dtype=source.dtype)
        matched.copy_(source)
        states.append((matched,result.detach().clone()))

    handle = net.lm_head.register_forward_hook(observe)
    try:
        primary.generate(net,tok,plan|{"cap":step+1},groups,anchors,scored=[])
    finally:
        handle.remove()
    if len(calls)!=step+1 or len(states)!=1:
        raise ValueError("Native replay did not visit its exact requested code state")
    return states[0]


@torch.inference_mode()
def run():
    data = freeze()
    if OUT.exists():
        return primary.saved(OUT)
    plan = primary.freeze()
    roles = (graft.ROLE,data["paths"][0]["teacher"])
    original = prior.pinned(primary.source.LOCK)
    rows = []
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        receiver, shared = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        donor, tokenizer = primary.source.open_role(original,roles[1],device)
        for case in data["paths"]:
            group = case["batch_cases"]
            lane = case["batch_ids"].index(case["id"])
            shape = case["shape"]
            event, = case["actions"]
            step = event["offset"]
            anchors = {i:row["tokens"][:step] for i,row in enumerate(
                [data["b4_native_baselines"][key] for key in case["batch_ids"]] if shape==4 else [case["baseline"]])}
            if any(len(prefix)!=step for prefix in anchors.values()):
                raise ValueError("A native sibling ends before the selected competitive step")
            for i,prefix in anchors.items():
                ids = group[i]["input_ids"]+prefix
                if shared.decode(ids,skip_special_tokens=False)!=tokenizer.decode(ids,skip_special_tokens=False):
                    raise ValueError("The selected common prefix does not share tokenizer bytes")
            a, la = capture(receiver,shared,plan,group,anchors,step)
            b, lb = capture(donor,tokenizer,plan,group,anchors,step)
            aa, bb = receiver.lm_head(a),donor.lm_head(b)
            errors = [int((actual!=expected).count_nonzero()) for actual,expected in ((aa,la),(bb,lb))]
            if any(errors):
                raise ValueError(f"Independent full-head A/A logits changed at the matched state: {errors}")
            wins = (event["target"],event["native"])
            metrics = {}
            for name,scores in (
                    ("student_W_student_h",aa),("student_W_teacher_h",receiver.lm_head(b)),
                    ("teacher_W_student_h",donor.lm_head(a)),("teacher_W_teacher_h",bb)):
                record = scores[lane,-1].float()
                metrics[name] = {"target":float(record[wins[0]]),"rival":float(record[wins[1]]),
                                 "margin":float(record[wins[0]]-record[wins[1]]),
                                 "vocabulary_winner":int(record.argmax())}
            with patch.object(primary,"Continue",late.Foil):
                alternatives,trial = primary.generate(receiver,shared,plan,group,
                    intervention=(lane,anchors[lane],{step:wins[0]},1),scored=[lane])
            result = {"id":case["id"],"shape":shape,"step":step,"batch":case["batch_ids"],"tokens":list(wins),
                      "A_A_mismatching_logits":errors,"hidden_cosine":float(torch.nn.functional.cosine_similarity(
                          a[lane,-1].float(),b[lane,-1].float(),dim=0)),"margins":metrics,
                      "foil_actions":trial.actions,"foil_blocker":trial.blocker,"foil_result":alternatives[lane]}
            rows.append(result)
            print(case["id"],shape,metrics,"foil",trial.actions,trial.blocker,alternatives[lane]["strict"],flush=True)
    return primary.publish(OUT,{"rows":rows})


if __name__=="__main__":
    run()
