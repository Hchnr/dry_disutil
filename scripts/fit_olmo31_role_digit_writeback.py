"""Fit a protected closed-form digit readout update from source-only role mismatches."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_role_pair_geometry as role
from scripts import fit_olmo31_unit_attention as history
from scripts.ifeval_run import sha, verify, write_json

REPORT = role.BASE.REPORT / "protected_role_digit_writeback"
WORK = role.BASE.WORK / "protected_role_digit_writeback"
LOCK, RESULTS, RELEASE = REPORT/"protocol.json", REPORT/"source_fit.json", WORK/"digit_rows.safetensors"
TARGETS = tuple(range(2,10))
FAMILIES = (
    ("clinic-passes","The check-in desk keeps a packet count for each shift.","packets",
     "How many packets were filed on the preliminary sheet, prior to the reconcile step?",
     "What count of packets should be carried forward on the reconciled sheet?",
     "State the packet count that the old list shows before the reconcile step."),
    ("beach-inventory","The seaside rental clerk counts folded shade umbrellas.","umbrellas",
     "What umbrella figure was written down at opening, without any later revision?",
     "How many umbrellas appear on the reviewed inventory now?",
     "Read the umbrella count from the unrevised entry."),
    ("theater-envelopes","An usher makes a running count of sealed ticket envelopes.","envelopes",
     "The auditor needs the starting figure. How many envelopes are on the draft entry?",
     "The auditor needs the corrected figure. How many envelopes are on the final entry?",
     "Report the envelope quantity before the change shown on the worksheet."),
    ("hill-club","A hill-walking club tracks permits on its desk log.","permits",
     "What permit count had been entered before the desk fixed the log?",
     "How many permits should the club recognize after the desk fixed the log?",
     "Find the permit figure the desk would have reported before correcting it."),
)


def order(text):
    return sha256(text.encode()).digest()


def freeze():
    if LOCK.exists():
        plan = role.data.read(LOCK)
        for path,digest in plan["pins"].items():
            verify(Path(path),digest)
        return plan
    old = role.freeze()
    prior = role.data.read(role.SOURCE_GATE)
    verify(role.LOCK,prior["protocol_sha256"])
    spec = old["models"]["fixed_masked"]
    vocab = Path(spec["path"])/"tokenizer.json"
    tok = Tokenizer.from_file(str(vocab))
    digits = {str(i):tok.encode(str(i),add_special_tokens=False).ids for i in TARGETS}
    separator = tok.encode(" ",add_special_tokens=False).ids
    if any(len(row)!=1 for row in digits.values()) or len(separator)!=1:
        raise ValueError("The fixed digit readout must use one token per candidate digit")
    code = history.prior.code
    code_plan = history.PILOT.READ(code.LOCK)
    code_records = code.cases(code_plan,"fit")
    archive = role.data.read(history.prior.CODE_ACTIVATIONS)
    old_code = {r["id"]:r for r in archive["rows"]}
    guard = [q for q in code_records if old_code[q["id"]]["correct"]][:8]
    neutral = []
    for q in guard:
        for i in (0,1,4,8):
            continuation = old_code[q["id"]]["tokens"][:i]
            if set(continuation)&set(old["stops"]):
                continue
            neutral.append({"id":f"{q['id']}/guard/{i}","input_ids":q["input_ids"]+continuation})
    pairs = []
    values = [(a,b) for a in TARGETS for b in TARGETS if b-a>=5]
    for family,context,unit,base_q,net_q,sham_q in FAMILIES:
        signed = sorted([(a,b) for a,b in values]+[(b,a) for a,b in values],
                        key=lambda pair:order(f"{family}/digits/v1/{pair}"))
        used = {False:0, True:0}
        for base,net in signed:
            positive = net>base
            if used[positive]>=4:
                continue
            i = sum(used.values())
            used[positive]+=1
            memo = [
                f"The draft has {base} {unit}.",
                f"A separate note records a change of {net-base:+d} {unit}.",
                f"The change check reads {base} {net-base:+d} = {net}.",
                f"The reconciled record has {net} {unit}.",
            ]
            if i%2:
                memo = [memo[3],memo[1],memo[2],memo[0]]
            row={"id":f"new-{family}-{i}","family":family,"base":base,"net":net,"role_inputs":{}}
            for name,question in zip(role.QUERIES,(base_q,net_q,sham_q),strict=True):
                value,foil = (net,base) if name=="net" else (base,net)
                prompt = f"{context} Answer the query using the exact worksheet entries.\nQuery: {question}\n"
                prompt += "\n".join(memo)+"\n\nUse one digit only.\nSelected ledger count:"
                raw = tok.encode(prompt,add_special_tokens=False).ids+separator
                if tok.encode(prompt+" "+str(value),add_special_tokens=False).ids!=raw+digits[str(value)]:
                    raise ValueError("The held digit is not a native continuation of the answer slot")
                row["role_inputs"][name] = {"question":question,"input_ids":raw,"target_id":digits[str(value)][0],
                                            "foil_id":digits[str(foil)][0]}
            pairs.append(row)
    fixtures=sorted(pairs,key=lambda q:order(f"role-digit-held-v1/{q['id']}"))
    if len(fixtures)!=32:
        raise ValueError("The fresh role cohort must contain 32 distinct ledger pairs")
    protocol = {"pins":{str(q):sha(q) for q in (Path(__file__),role.LOCK,role.SOURCE_GATE,vocab,
                                                code.LOCK,history.prior.CODE_ACTIVATIONS)},
                "models":{"fixed_masked":spec},"stops":old["stops"],"batch":6,"cap":64,
                "digits":{k:v[0] for k,v in digits.items()},
                "source":role.records(old,"source"),"code_guards":guard,"code_preface_guards":neutral,
                "held_pairs":fixtures,
                "fit":{"ridge_relative":0.0001,"margin_target":0.375,"digit_table_relative_norm_limit":0.02,
                       "bf16_control_norm_tolerance":0.02,"minimum_source_paired_gains":2,"svd_floor_relative":5e-6},
                "scope":"Use actual first native free digits for source eligibility, only incorrect original-value "
                        "questions whose model selects the amended foil. Fix only the eight digit rows of standard "
                        "BF16 lm_head.weight. Use fixed-source guard nullspace and a closed-form shared Gram ridge "
                        "map, with matched BF16 dose from a deterministic digit-target permutation. Preserve correct "
                        "math and functional code source outcomes before any held inference. Held ledger families, "
                        "answer-slot wording and unordered value pairs are new; absolute adjustments >=5 were absent "
                        "from the preceding 24-source/32-held role study. No EOS weight is changed."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,protocol)
    print("fresh numeric-role holdout frozen",len(fixtures),sha(LOCK),flush=True)
    return protocol


def first_action(model, rows, plan):
    width = max(len(row["input_ids"]) for row in rows)
    pad = model.config.pad_token_id
    input_ids = torch.tensor([[pad]*(width-len(q["input_ids"]))+q["input_ids"] for q in rows],device=model.device)
    attention = torch.tensor([[0]*(width-len(q["input_ids"]))+[1]*len(q["input_ids"]) for q in rows],device=model.device)
    seen = []
    def capture(_layer,args):
        seen.append(args[0][:,-1,:].detach().float())
    hook = model.lm_head.register_forward_pre_hook(capture)
    try:
        config = GenerationConfig(max_new_tokens=1,use_cache=True,do_sample=False,eos_token_id=plan["stops"],
                                  pad_token_id=pad,return_dict_in_generate=True,output_scores=True)
        result = model.generate(input_ids=input_ids,attention_mask=attention,generation_config=config)
    finally:
        hook.remove()
    if len(seen)!=1 or not torch.equal(result.sequences[:,:width],input_ids):
        raise ValueError("Native one-token layout changed")
    if not torch.equal(result.sequences[:,-1],result.scores[0].argmax(-1)):
        raise ValueError("Native greedy action drifted")
    return seen[0],result.scores[0].float()


def streamed_actions(model,rows,plan):
    features, scores = [], []
    with olmo_layer_rope(model):
        for i in range(0,len(rows),plan["batch"]):
            x,y=first_action(model,rows[i:i+plan["batch"]],plan)
            features.append(x)
            scores.append(y)
    return torch.cat(features),torch.cat(scores)


def natural(model,tok,rows,plan):
    out=[]
    with olmo_layer_rope(model):
        for start in range(0,len(rows),plan["batch"]):
            out.extend(role.TRIAL.run_batch(model,tok,rows[start:start+plan["batch"]],plan))
    return out


def protect_basis(guards,eps):
    normalized = guards/guards.norm(dim=1,keepdim=True).clamp_min(1e-12)
    e,v=torch.linalg.eigh(normalized@normalized.T)
    chosen=e>e[-1]*eps
    return (v[:,chosen].T@normalized)/e[chosen].sqrt()[:,None]


def solve(plan,rows,hidden,scores,guards,digit_ids,initial):
    cfg=plan["fit"]
    winner=scores.argmax(dim=-1)
    chosen=[i for i,q in enumerate(rows) if q["role"]!="net" and int(winner[i])==q["foil_id"]]
    if not chosen:
        raise ValueError("The calibrated native receiver had no amended-value mistakes")
    wall=protect_basis(torch.cat([hidden[[i for i in range(len(rows)) if i not in chosen]],guards]),
                       cfg["svd_floor_relative"])
    x=hidden[chosen]
    z=x-(x@wall.T)@wall
    y=torch.zeros((len(chosen),len(digit_ids)),device=hidden.device)
    indices={token:i for i,token in enumerate(digit_ids)}
    native=[]
    for i,j in enumerate(chosen):
        q=rows[j]
        a,b=q["target_id"],q["foil_id"]
        gap=float(scores[j,a]-scores[j,b])
        required=cfg["margin_target"]-gap
        y[i,indices[a]]=required/2
        y[i,indices[b]]=-required/2
        native.append({"id":q["id"],"native_margin":gap,"requested_gain":required})
    kernel=z@z.T
    damp=cfg["ridge_relative"]*kernel.diag().mean()
    move=(torch.linalg.solve(kernel+torch.eye(len(chosen),device=z.device)*damp,y).T@z)
    cap=initial.float().norm()*cfg["digit_table_relative_norm_limit"]
    move*=torch.clamp(cap/move.norm().clamp_min(1e-12),max=1.)
    controls=move.roll(shifts=len(digit_ids)//2,dims=0)
    true=(initial.float()+move).to(initial.dtype)
    desired=(true.float()-initial.float()).norm()
    lo,hi=0.,4.
    for _ in range(16):
        mid=(lo+hi)/2
        test=(initial.float()+mid*controls).to(initial.dtype)
        if (test.float()-initial.float()).norm()<desired:
            lo=mid
        else:
            hi=mid
    foil=(initial.float()+(lo+hi)/2*controls).to(initial.dtype)
    actual={name:float((value.float()-initial.float()).norm()/initial.float().norm())
            for name,value in (("true",true),("foil",foil))}
    if not actual["true"] or abs(actual["true"]-actual["foil"])/actual["true"]>cfg["bf16_control_norm_tolerance"]:
        raise ValueError(f"The foil physical BF16 amount is unmatched: {actual}")
    note={"source_actions":native,"guard_rank":wall.size(0),
          "projected_input_norm_fraction":(z.norm(dim=1)/x.norm(dim=1)).tolist(),
          "realized_relative_digit_norm":actual,
          "true_changed_weights":int((true!=initial).sum()),"foil_changed_weights":int((foil!=initial).sum())}
    return true,foil,note


def both(rows):
    views={}
    for row in rows:
        ident,phase=row["id"].rsplit("/",1)
        views.setdefault(ident,{})[phase]=row["strict"]
    return {p for p,r in views.items() if r["base"] and r["net"]}


@torch.inference_mode()
def fit(plan,gpu):
    if RESULTS.exists():
        result=role.data.read(RESULTS)
        verify(LOCK,result["protocol_sha256"])
        return result
    code=history.prior.code
    code_cfg=history.PILOT.READ(code.LOCK)
    rows=plan["source"]
    tokens=sorted(plan["digits"].values())
    with role.BASE.models.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        model,tok=role.BASE.models.open_role(plan,"fixed_masked",device)
        head=model.lm_head.weight
        if head.data_ptr()==model.get_input_embeddings().weight.data_ptr():
            raise ValueError("The native checkpoint ties input embeddings to output rows")
        positions=torch.tensor(tokens,device=device)
        initial=head.index_select(0,positions).detach().clone()
        hidden,logits=streamed_actions(model,rows,plan)
        guards,_=streamed_actions(model,plan["code_preface_guards"],plan)
        true,foil,diagnosis=solve(plan,rows,hidden,logits,guards,tokens,initial)
        print("closed form source geometry",diagnosis,flush=True)
        arms={}
        code_rows={}
        for name,table in (("fixed",initial),("target",true),("permuted",foil)):
            head.index_copy_(0,positions,table)
            arms[name]=natural(model,tok,rows,plan)
            print("native source roles",name,sum(r["strict"] for r in arms[name]),len(both(arms[name])),flush=True)
            code_rows[name],_,_=code.generate(model,tok,plan["code_guards"],code_cfg,plan["stops"])
            print("native source code",name,sum(r["correct"] for r in code_rows[name]),flush=True)
        head.index_copy_(0,positions,initial)
    base,target,decoy=map(both,(arms["fixed"],arms["target"],arms["permuted"]))
    matched_gains=target-base-decoy
    math_losses=[a["id"] for a,b in zip(arms["fixed"],arms["target"],strict=True) if a["strict"] and not b["strict"]]
    code_losses=[a["id"] for a,b in zip(code_rows["fixed"],code_rows["target"],strict=True) if a["correct"] and not b["correct"]]
    admitted=(len(matched_gains)>=plan["fit"]["minimum_source_paired_gains"] and not math_losses and not code_losses)
    result={"protocol_sha256":sha(LOCK),"gpu":gpu,"diagnosis":diagnosis,
            "native_paired_strict":{k:len(both(v)) for k,v in arms.items()},
            "matched_paired_gains":sorted(matched_gains),"original_strict_math_losses":math_losses,
            "original_functional_code_losses":code_losses,"eligible":admitted}
    trace_path=REPORT/"source_native.json"
    write_json(trace_path,{"math":arms,"code":code_rows})
    result["source_native_sha256"]=sha(trace_path)
    if admitted:
        save_file({"digit_ids":torch.tensor(tokens),"target_rows":true.cpu(),"permuted_rows":foil.cpu()},RELEASE)
        result["release_sha256"]=sha(RELEASE)
    write_json(RESULTS,result)
    print("source writeback admission",result,flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit"))
    parser.add_argument("--gpu",type=int,default=2)
    args=parser.parse_args()
    protocol=freeze()
    if args.stage=="fit":
        fit(protocol,args.gpu)
