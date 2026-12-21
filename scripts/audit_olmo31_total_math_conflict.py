"""Test the observed new schedule regression by switching just one physical row."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import eval_olmo31_native_math_holdout as series
from scripts import fit_olmo31_long_math_guard as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "shared_total_cause"
WORK = fit.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
TARGET, GROUP = "training_day_finish_difference", "math_reordered"
TOKEN, FIRST_DIVERGENCE = 2860, 264


def source_trace(protocol, role):
    prompts = series.read(series.ROWS)[GROUP]
    spec, model = series.model_for(protocol,role)
    found, = (i for i,x in enumerate(prompts) if x["id"]==TARGET)
    n = protocol["batch"]
    start = found//n*n
    check = [q["id"] for q in prompts[start:start+n]]
    traces = series.read_result(role,GROUP,start,model,check)
    record, = (x for x in traces if x["id"]==TARGET)
    receipt,_ = series.packet_paths(role,GROUP,start)
    return prompts[found],spec,record,receipt


def freeze():
    protocol = series.freeze()
    prompt, fresh, edited, r1 = source_trace(protocol,"long_guard")
    _, old, seed, r2 = source_trace(protocol,"two_anchor_guard")
    pos = FIRST_DIVERGENCE
    if (not seed["strict"] or edited["strict"] or seed["tokens"][:pos]!=edited["tokens"][:pos]
            or seed["tokens"][pos]!=TOKEN or edited["tokens"][pos]==TOKEN):
        raise ValueError("The observed shared-row fork changed")
    paths = (Path(__file__),series.LOCK,series.ROWS,r1,r2,fit.LOCK,fit.BUILD,fit.MODELS,fit.prior.BUNDLE,fit.BUNDLE)
    verify(fit.BUNDLE,fit.READ(fit.BUILD)["tensor_bundle_sha256"])
    verify(fit.prior.BUNDLE,fit.READ(fit.prior.OUT)["tensor_bundle_sha256"])
    plan = {"pins":{str(p):sha(p) for p in paths},"target":TARGET,"position":pos,"row":TOKEN,
            "arms":{"long_restore_total":fresh,"seed_only_total":old},
            "scope":"A single already observed independent arithmetic regression; use it only to test "
                    "whether the new additive total-row change is causal. Routing and all other rows "
                    "are frozen. Do not reuse this observation to qualify another model on the same case."}
    if LOCK.exists() and fit.READ(LOCK)!=plan:
        raise ValueError("The known diagnostic sources changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True,mode=0o700)
        write_json(LOCK,plan)
    return protocol,plan,prompt,seed,edited


@torch.inference_mode()
def run(protocol,plan,prompt,seed,edited,gpu):
    with safe_open(fit.prior.BUNDLE,framework="pt",device="cpu") as w:
        ids, old = w.get_tensor("row_ids"),w.get_tensor("guard")
    with safe_open(fit.BUNDLE,framework="pt",device="cpu") as w:
        if not torch.equal(ids,w.get_tensor("row_ids")):
            raise ValueError("Mismatched physical supports")
        new = w.get_tensor("long_guard")
    place, = (ids==TOKEN).nonzero().flatten().tolist()
    d = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(d)
    torch.backends.cuda.matmul.allow_tf32=False
    base = fit.parent.study.freeze()
    net,tok = fit.parent.study.load(base,plan["arms"]["long_restore_total"],d)
    hid = net.lm_head.weight
    indices = ids.to(d)
    if not torch.equal(hid[indices].cpu(),new):
        raise ValueError("The causal experiment did not begin at the actual frozen candidate")
    result,summary = {},{}
    for label in plan["arms"]:
        hid[indices] = new.to(d) if label=="long_restore_total" else old.to(d)
        hid[TOKEN] = old[place].to(d) if label=="long_restore_total" else new[place].to(d)
        q, = series.native.packet(net,tok,[prompt],protocol,GROUP)
        result[label] = q
        summary[label] = {"strict":q["strict"],"finish":q["finish"],"length":len(q["tokens"]),
                          "exact_seed":(q["tokens"],q["finish"])==(seed["tokens"],seed["finish"]),
                          "first_vs_seed":next((i for i,(a,b) in enumerate(zip(q["tokens"],seed["tokens"])) if a!=b),None),
                          "exact_long_guard":(q["tokens"],q["finish"])==(edited["tokens"],edited["finish"])}
    raw=WORK/"generation.json"
    fit.SAVE(raw,result)
    write_json(REPORT/"outcome.json",{"protocol_sha256":sha(LOCK),"raw":str(raw),"sha256":sha(raw),"arms":summary})
    print(summary,flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,default=0)
    args=cli.parse_args()
    data=freeze()
    lease=fit.parent.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        run(*data,args.gpu)
