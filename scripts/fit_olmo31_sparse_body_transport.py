"""Restrict same-history state transport to rows in actual code decisions."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts import fit_olmo31_static_body_transport as parent
from scripts.ifeval_run import sha, verify, write_json

phase, study, donor = parent.phase, parent.study, parent.donor
REPORT = parent.REPORT / "observed_competitors"
WORK = parent.WORK / REPORT.name
LOCK, RESULT = REPORT/"protocol.json", REPORT/"construction.json"
WEIGHTS = WORK/"readout_candidates.safetensors"


def freeze():
    base, original, decision, archived, priors = parent.freeze()
    old = parent.READ(parent.RESULT)
    verify(parent.LOCK,old["protocol_sha256"])
    if old["admitted"]:
        raise ValueError("The support experiment requires the rejected full readout")
    plan = original | {
        "pins":{str(p):sha(p) for p in (Path(__file__),parent.LOCK,parent.RESULT,phase.LOCK,phase.ROWS)},
        "scales":[.35,.65,1.,1.35],
        "support":"Union of donor preferred and base top-1 rows at naturally different same-history positions",
        "scope":"Unchanged paired-state map, selection and development gates. Write its response only on the "
                "vocabulary rows which truly contend at differing body actions. Do not use independent prompts "
                "or scoring in support selection.",
    }
    if LOCK.exists() and parent.READ(LOCK) != plan:
        raise ValueError("The restricted readout construction changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True,mode=0o700)
        write_json(LOCK,plan)
    return base,plan,decision,archived,priors


@torch.inference_mode()
def construct(base, plan, decision, archived, priors, device):
    if RESULT.exists():
        verify(LOCK,parent.READ(RESULT)["protocol_sha256"])
        return
    net,tok = study.load(base,plan["source"],device)
    views = parent.READ(phase.ROWS)
    items,pairs,protected,_ = parent.corpora(views,archived,decision,plan["body_positions"])
    records = parent.trace_cases(net,base["shape"]["fresh"],base["batch"],items)
    if any(records[b][1] != t for _,b,t in pairs):
        raise ValueError("Native alternate actions did not replay")
    x = torch.stack([records[a][0] for a,_,_ in pairs])
    y = torch.stack([records[b][0] for _,b,_ in pairs])
    support = sorted({k for a,_,t in pairs if records[a][1] != t for k in (t,records[a][1])})
    ix = torch.tensor(support,device=device)
    wanted = torch.tensor([t for _,_,t in pairs],device=device)
    first = [q for q in priors["math"]]
    depth = plan["math_positions"]
    width = (max(len(q["input_ids"]) for q in first)+63)//64*64
    math = [{"key":q["id"],"ids":q["input_ids"],"forced":None,"record":set(range(depth))} for q in first]
    native = parent.trace_cases(net,{"prompt_width":width,"context":(width+depth+127)//128*128},base["batch"],math)
    guard = torch.stack([records[k][0] for k in protected]+[a for a,_ in native.values()])
    broad = parent.opening.guard_text(net,priors["broad_guards"])[::4].contiguous()
    u,d,stats = parent.protected_transport(x,y,guard,broad,plan["ridge"],plan["broad_cost"])
    head = net.lm_head.weight.detach()
    initial = head[ix].clone()
    row_update = (initial.float() @ d.T) @ u.T
    original = parent.sample_logits(x,head)
    broad_before = parent.sample_logits(broad,head)
    guard_before = parent.sample_logits(guard,head).argmax(1)
    norm = sum(float(t.float().square().sum()) for t in head.split(2048))**.5
    stats |= {"pairs":len(pairs),"broad_positions":len(broad),"guard_states":len(guard),
              "unaltered_fit_agreement":int((original.argmax(1)==wanted).sum()),
              "rows":support}
    native_programs = archived | {v:donor.native(v)[1] for v in donor.VIEWS.values()}

    def weights(s):
        value = (initial.float()+s*row_update).to(initial.dtype)
        return value,float((value.float()-initial.float()).square().sum())

    trials, selected = [], None
    for s in plan["scales"]:
        rows,dose = weights(s)
        head[ix] = rows
        selected_agreement = int((parent.sample_logits(x,head).argmax(1)==wanted).sum())
        broad_now = parent.sample_logits(broad,head)
        protected_changes = int((parent.sample_logits(guard,head).argmax(1) != guard_before).sum())
        record = {"scale":s,"physical_squared_dose":dose,"relative_frobenius_dose":dose**.5/norm,
                  "protected_top1_changes":protected_changes,"fit_agreement":selected_agreement,
                  "broad_rel_logits_rms":float((broad_now-broad_before).norm()/broad_before.norm())}
        trials.append(record)
        print(record,flush=True)
        if (protected_changes or record["broad_rel_logits_rms"] > plan["broad_rms_limit"]
                or record["relative_frobenius_dose"] > plan["relative_dose_limit"]):
            continue
        found, table = parent.compare_rollout(net,tok,base,views,native_programs)
        raw = WORK/f"source_{s}.json"
        parent.SAVE(raw,found)
        record |= {"free_generation":table,"source_raw":str(raw),"source_raw_sha256":sha(raw)}
        print("rollout",s,table,flush=True)
        if (sum(len(table[v]["gain_ids"]) for v in donor.VIEWS) >= plan["minimum_gain"]
                and not any(v["loss_ids"] for v in table.values())
                and min(q["opening"] for q in table.values()) == parent.READ(phase.LOCK)["per_view"]):
            selected = s,dose,rows
            break

    report = {"protocol_sha256":sha(LOCK),"geometry":stats,"attempts":trials,"admitted":False}
    if selected is not None:
        scale,dose,forward = selected
        reverse_scale = scale
        reverse,negative = weights(-reverse_scale)
        for _ in range(4):
            if abs(negative/dose-1.) <= .001:
                break
            reverse_scale *= (dose/negative)**.5
            reverse,negative = weights(-reverse_scale)
        if abs(negative/dose-1.) > .005:
            raise ValueError("The negative control has a mismatched physical dose")
        save_file({"forward":forward.cpu(),"reverse":reverse.cpu(),"row_ids":ix.cpu()},
                  str(WEIGHTS),metadata={"protocol_sha256":sha(LOCK)})
        report |= {"admitted":True,"scale":scale,"negative_scale":reverse_scale,"negative_dose":negative,
                   "tensor_bundle":str(WEIGHTS),"tensor_bundle_sha256":sha(WEIGHTS)}
    write_json(RESULT,report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,default=2)
    args = cli.parse_args()
    base,plan,decision,archived,priors = freeze()
    lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        construct(base,plan,decision,archived,priors,device)
