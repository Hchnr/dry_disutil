"""Qualify an actual low-gain Q/K cut of the frozen Math3.1 forward artifact."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.query_compact import CompactProjection,query_weights,read_weights
from drydistill.width_search import load_variable
from scripts import compression_nll
from scripts import eval_olmo31_clause_math_row_transplant as row
from scripts import eval_olmo31_transplanted_row_math as public_math
from scripts.ifeval_run import sha,verify,write_json

import olmo7b_language_rms_corpus as train

old=train.inherited.old
REPORT=row.REPORT/"physical_qk_transfer"
WORK=row.WORK/"physical_qk_transfer"
LOCK=REPORT/"protocol.json"
CHOICES={"norm001":.001,"norm003":.003,"norm010":.010}
ROLE="math_forward_compact"
OUT=WORK/ROLE
MATH_GROUPS=("math_canonical","math_reordered")
CODE_GROUPS=("original_break","direct_break")
TEMPLATE=Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/construction.json")
SIDES=("q","k")
READ=row.READ


def freeze():
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    if LOCK.exists():
        p=READ(LOCK)
        for path,value in p["pins"].items():
            verify(Path(path),value)
        return p
    receipt=READ(row.BUILD)
    verify(row.LOCK,receipt["protocol_sha256"])
    transplant=READ(row.LOCK)
    spec=receipt["artifacts"]["math_forward"]
    vocabulary=READ(TEMPLATE)["model"]
    with patch.multiple(train,OUTPUT=REPORT/"qualification_corpus.json",SALT="math31-forward-lowgain-complete-plane-v1"):
        corpus=train.select()
    math=public_math.register()
    math_cases=public_math.evaluation.native.ROWS
    code_cases=row.official.ROWS
    source=Path(spec["path"])
    shape_ref=Path(vocabulary["path"])
    verify(shape_ref/"config.json",vocabulary["sha256"]["config.json"])
    verify(source/"tokenizer.json",transplant["math_sidecars"]["tokenizer.json"])
    if sha(shape_ref/"tokenizer.json")!=sha(source/"tokenizer.json"):
        raise ValueError("The approved template and Math3.1 are on different tokenizer axes")
    pinned=(Path(__file__),row.LOCK,row.BUILD,public_math.LOCK,public_math.evaluation.LOCK,
            math_cases,code_cases,REPORT/"qualification_corpus.json",TEMPLATE,shape_ref/"config.json",
            Path("src/drydistill/query_compact.py"),Path("src/drydistill/width_search.py"))
    p={"pins":{str(f):sha(f) for f in pinned},"source":spec,"source_metadata":transplant["math_sidecars"],
       "shape_reference":str(shape_ref/"config.json"),"gain_cap":1e-6,"choices":CHOICES,
       "corrected_row":transplant["row_id"],"fit":corpus["fit"],"check":corpus["check"],
       "qualification_bounds":list(old.FIT_GATES),"independent_bounds":list(old.CHECK_GATES),
       "math_cases":str(math_cases),"code_cases":str(code_cases),
       "math_shapes":{g:math["shape"]["official"][g] for g in MATH_GROUPS},
       "code_shape":transplant["shapes"]["official"]["official"],"stops":math["stops"],"batch":math["batch"],
       "public_bootstrap":30000,"public_seed":580231,"public_domain_lower_pp":-5.,
       "maximum_lost_code_openings":1,
       "design":"Choose only complete Q/K RoPE planes that the approved 6.146% canonical-base shape "
                "already omits, all four Math-forward gains below 1e-6, all four original BF16 row norms "
                "under one of three predetermined thresholds. In each layer take the lowest-norm multiple "
                "of eight planes to retain sixteen-row GEMM alignment. Retain one analytically calculated "
                "diagonal RMS energy row per compact side. Keep every other tensor, including the entire "
                "fitted Math3.1 head and tokenizer, bit-identical. The fresh paired document FIT chooses "
                "the maximum genuine parameter cut passing the original short-document NLL and KL limits. "
                "One frozen artifact may open new independent text, then the public paired math and code. "
                "Public words, B8 packet order, original Flash KV decoder and token budgets are preserved. "
                "Require paired 95% lower bounds at least -5 pp for strict math and code, and at most one "
                "lost originally successful code opening."}
    write_json(LOCK,p)
    return p


def weights_and_plans(model,p):
    config=READ(Path(p["shape_reference"]))
    banks={n:{} for n in p["choices"]}
    meta={n:[] for n in p["choices"]}
    for i,layer in enumerate(model.model.layers):
        a=layer.self_attn
        original=[(getattr(a,s+"_proj").weight,getattr(a,s+"_norm").weight) for s in SIDES]
        norms=torch.stack([w.float().norm(dim=-1).view(32,2,64) for w,_ in original])
        g=torch.stack([v.float().abs().view(32,2,64) for _,v in original]).amax((0,2))
        n=norms.amax((0,2))
        in_template=[]
        for key in ("compact_query","compact_key"):
            m=torch.ones(4096,dtype=torch.bool,device=model.device)
            m[config[key][i]["keep"]]=False
            in_template.append(m.reshape(32,2,64).all(1))
        valid=(g<p["gain_cap"])&in_template[0]&in_template[1]
        ordered=torch.argsort(n.flatten(),stable=True)
        for role,threshold in p["choices"].items():
            eligible=ordered[(valid&(n<=threshold)).flatten()[ordered]]
            planes=eligible[:len(eligible)//8*8]
            if not len(planes):
                continue
            keep_flat=torch.zeros(32*64,dtype=torch.bool,device=model.device)
            keep_flat[planes]=True
            mask=keep_flat.reshape(32,1,64).expand(32,2,64).reshape(-1)
            recipes={}
            local={}
            for j,(s,(w,gain)) in enumerate(zip(SIDES,original,strict=True)):
                narrow,ng,active=query_weights(w,gain,mask,1,0,diagonal=True)
                if len(active)%16 or narrow.dtype!=torch.bfloat16:
                    raise ValueError("Unexpected physically aligned Q/K geometry")
                recipes[s]=(narrow.contiguous(),ng.contiguous(),active)
                energy=norms[j].square().flatten()
                local[s]={"removed":int(mask.sum()),"physical_weight_rows":narrow.shape[0],
                          "native_linear_rows":len(active),"old_weight_rows":w.shape[0],
                          "square_energy_fraction":float(energy[mask].sum()/energy.sum())}
            banks[role][i]=recipes
            meta[role].append({"depth":i,"removed_planes":len(planes),"projections":local})
    return banks,meta


@contextmanager
def install(model,bank):
    with ExitStack() as stack:
        for i,group in bank.items():
            attn=model.model.layers[i].self_attn
            for side,(w,g,keep) in group.items():
                module=CompactProjection(w.shape[1],g.numel(),keep.tolist(),1,w.device,w.dtype,True)
                module.weight=torch.nn.Parameter(w,requires_grad=False)
                norm=getattr(attn,side+"_norm")
                stack.enter_context(patch.object(attn,side+"_proj",module))
                stack.enter_context(patch.object(norm,"weight",torch.nn.Parameter(g,requires_grad=False)))
        yield


def removed(bank):
    return sum((g.numel()-w.shape[0])*w.shape[1] for group in bank.values() for w,g,_ in group.values())


@torch.inference_mode()
def qualification(plan,device):
    path=Path(plan["source"]["path"])
    for name,digest in (plan["source"]["shards"]|plan["source_metadata"]).items():
        verify(path/name,digest)
    model=compression_nll.load_checkpoint(path,device)
    if sum(w.numel() for w in model.parameters())!=plan["source"]["parameters"]:
        raise ValueError("Unexpected dense forward count")
    banks,meta=weights_and_plans(model,plan)
    results={}
    with old.olmo_layer_rope(model):
        baseline,_=old.baseline(model,plan["fit"],False)
        for role,b in banks.items():
            with install(model,b):
                paired=old.measure(model,plan["fit"],baseline,{},{},{})
            q=old.summaries({role:paired},plan["qualification_bounds"])[role]
            results[role]=q|{"actual_parameters_removed":removed(b)}
            print("Math-forward structural qualification",role,removed(b),q["passed"],q["domains"],flush=True)
    yes=[role for role,r in results.items() if r["passed"]]
    winner=max(yes,key=lambda r:results[r]["actual_parameters_removed"]) if yes else next(iter(CHOICES))
    payload={"protocol_sha256":sha(LOCK),"selected_role":winner,"admitted_for_independent":bool(yes),
             "models":results,"weight_audit":meta}
    write_json(REPORT/"qualification.json",payload)
    bank={i:{s:tuple(v.cpu().contiguous() for v in t) for s,t in group.items()} for i,group in banks[winner].items()}
    return payload,bank


def materialize(plan, chosen):
    src=Path(plan["source"]["path"])
    partial=OUT.with_name(OUT.name+".partial")
    partial.mkdir()
    original=read_weights(src)
    data=dict(original)
    cfg=READ(src/"config.json")
    changed=set()
    for s,role in zip(SIDES,("compact_query","compact_key"),strict=True):
        spec=[None]*len(cfg["layer_types"])
        for i,group in chosen.items():
            w,g,keep=group[s]
            k=f"model.layers.{i}.self_attn.{s}"
            wkey,gkey=k+"_proj.weight",k+"_norm.weight"
            if not torch.equal(w[:-1].view(torch.int16),original[wkey][keep].view(torch.int16)):
                raise ValueError("Original Math3.1 active Q/K bits changed")
            data[wkey],data[gkey]=w,g
            spec[i]={"keep":keep.tolist(),"rank":1,"diagonal":True}
            changed.update((wkey,gkey))
        cfg[role]=spec
    for n in plan["source_metadata"]:
        if n not in ("config.json","model.safetensors.index.json"):
            (partial/n).hardlink_to((src/n).resolve())
    write_json(partial/"config.json",cfg)
    file=partial/"model.safetensors"
    save_file(data,file,metadata={"format":"pt"})
    with safe_open(file,framework="pt",device="cpu") as read:
        for n in read.keys():
            physical=read.get_tensor(n)
            if not torch.equal(physical.view(torch.int16),data[n].view(torch.int16)):
                raise ValueError(f"Physical Math3.1 checkpoint changed bits: {n}")
            if n not in changed and not torch.equal(physical.view(torch.int16),original[n].view(torch.int16)):
                raise ValueError(f"Math3.1 untouched tensor changed: {n}")
    total=sum(w.numel() for w in data.values())
    reduce=plan["source"]["parameters"]-total
    if reduce!=removed(chosen):
        raise ValueError("Parameter header does not match the actual cut")
    target=original["lm_head.weight"][plan["corrected_row"]].view(torch.int16).numpy().tobytes()
    from hashlib import sha256
    witness={"protocol_sha256":sha(LOCK),"checkpoint":str(OUT),"physical_parameters":total,
             "original_parameters":plan["source"]["parameters"],"parameters_removed":reduce,
             "changed_only_qk":sorted(changed),"untouched_tensor_count":len(data)-len(changed),
             "whole_output_head_bit_exact":True,"forward_row_id":plan["corrected_row"],
             "forward_row_sha256":sha256(target).hexdigest(),"model_sha256":sha(file),
             "tokenizer_sha256":sha(partial/"tokenizer.json")}
    write_json(partial/"mapping.json",witness)
    partial.rename(OUT)
    write_json(REPORT/"physical_audit.json",witness)
    return witness


@torch.inference_mode()
def independent(plan,report,artifact,device):
    src=Path(plan["source"]["path"])
    parent=compression_nll.load_checkpoint(src,device)
    candidate=load_variable(OUT,device)
    if sum(w.numel() for w in candidate.parameters())!=artifact["physical_parameters"]:
        raise ValueError("Cold physical parameter count differs")
    with old.olmo_layer_rope(parent),old.olmo_layer_rope(candidate):
        base,_=old.baseline(parent,plan["fit"],False)
        records=old.measure(candidate,plan["fit"],base,{},{},{})
        same=records==report["models"][report["selected_role"]]["documents"]
        write_json(REPORT/"cold_qualification.json",{"model_sha256":artifact["model_sha256"],
                   "documents":len(records),"cold_matches_prior_qualification":same,"scores":records})
        if not same:
            raise ValueError("Cold checkpoint does not reproduce qualification")
        if not report["admitted_for_independent"]:
            return False
        base,_=old.baseline(parent,plan["check"],False)
        comparisons=old.measure(candidate,plan["check"],base,{},{},{})
    result=old.summaries({"cold":comparisons},plan["independent_bounds"])["cold"]
    write_json(REPORT/"independent_text.json",result|{"model_sha256":artifact["model_sha256"]})
    print("Math-forward independent native text",result["passed"],result["domains"],flush=True)
    return result["passed"]


def code_reference(plan):
    values={}
    for group in CODE_GROUPS:
        f=row.REPORT/"official"/f"math_forward_official_{group}.json"
        p=READ(f)
        verify(row.LOCK,p["protocol_sha256"])
        verify(p["raw"],p["raw_sha256"])
        if p["checkpoint"]!=plan["source"]["shards"]:
            raise ValueError("Code dense reference has another physical identity")
        values[group]=READ(p["raw"])
    return values


@torch.inference_mode()
def suite(plan,partition,device):
    decision=READ(REPORT/"admission.json")
    if not decision["independent_pass"]:
        raise ValueError("Public math/code scoring requires the sealed independent text gate")
    artifact=READ(REPORT/"physical_audit.json")
    verify(OUT/"model.safetensors",artifact["model_sha256"])
    model=load_variable(OUT,device)
    tokenizer=Tokenizer.from_file(str(OUT/"tokenizer.json"))
    output={}
    if partition=="math":
        entries=READ(plan["math_cases"])
        reference={g:list(public_math.packets(public_math.register(),"math_forward",g).values()) for g in MATH_GROUPS}
        panels={g:entries[g] for g in MATH_GROUPS}
    else:
        reference=code_reference(plan)
        panels=READ(plan["code_cases"])["official"]
    api=public_math.evaluation.native
    for group,items in panels.items():
        judge="math_canonical" if partition=="math" else "code_closed"
        shape=plan["math_shapes"][group] if partition=="math" else plan["code_shape"]
        layout={"batch":plan["batch"],"stops":plan["stops"],"shape":{judge:shape}}
        original={v["id"]:v for v in reference[group]}
        pairs=[]
        for at in range(0,len(items),plan["batch"]):
            batch=items[at:at+plan["batch"]]
            if any(tokenizer.encode(q["prompt"],add_special_tokens=False).ids!=q["input_ids"] for q in batch):
                raise ValueError("The public tokenizer input changed")
            generated=api.packet(model,tokenizer,batch,layout,judge)
            pairs.extend({"old":original[item["id"]],"new":item} for item in generated)
            print("Math-forward cold public",partition,group,at,len(generated),flush=True)
        if len(pairs)!=len(items) or set(original)!={p["new"]["id"] for p in pairs}:
            raise ValueError("Incomplete same-question public score")
        output[group]=pairs
    target=WORK/f"public_{partition}_raw.json"
    public_math.evaluation.fit.CORE.old.SAVE(target,output)
    write_json(REPORT/f"public_{partition}_receipt.json",{"protocol_sha256":sha(LOCK),
               "model_sha256":artifact["model_sha256"],"raw":str(target),"raw_sha256":sha(target),
               "groups":{g:len(v) for g,v in output.items()}})


def final(plan):
    stats={}
    artifact=READ(REPORT/"physical_audit.json")
    rng=np.random.default_rng(plan["public_seed"])
    for domain,groups in (("math",MATH_GROUPS),("code",CODE_GROUPS)):
        r=READ(REPORT/f"public_{domain}_receipt.json")
        verify(LOCK,r["protocol_sha256"])
        verify(r["raw"],r["raw_sha256"])
        if r["model_sha256"]!=artifact["model_sha256"]:
            raise ValueError("Public task changed physical artifact")
        measurements=READ(r["raw"])
        pairs={g:{p["new"]["id"]:p for p in measurements[g]} for g in groups}
        keys=list(pairs[groups[0]])
        if set(keys)!=set(pairs[groups[1]]):
            raise ValueError("Underlying public task IDs differ across wordings")
        den=[]
        form={}
        opening_losses=0
        for g in groups:
            a=[pairs[g][k]["old"] for k in keys]
            b=[pairs[g][k]["new"] for k in keys]
            difference=np.array([int(y["strict"])-int(x["strict"]) for x,y in zip(a,b,strict=True)])
            den.append(difference)
            fence=lambda x:bool(x["tokens"] and x["tokens"][0]==plan["corrected_row"])
            opening_losses+=sum(fence(x) and not fence(y) for x,y in zip(a,b,strict=True))
            def prefix(q,r):
                return next((i for i,(x,y) in enumerate(zip(q,r)) if x!=y),min(len(q),len(r)))
            diverged=[prefix(x["tokens"],y["tokens"]) for x,y in zip(a,b,strict=True) if x["tokens"]!=y["tokens"]]
            form[g]={"questions":len(keys),"dense_strict":sum(x["strict"] for x in a),
                     "compact_strict":sum(x["strict"] for x in b),
                     "dense_correct":sum(x["correct"] for x in a),"compact_correct":sum(x["correct"] for x in b),
                     "same_tokens_and_stop":sum(x["tokens"]==y["tokens"] and x["finish"]==y["finish"]
                                                for x,y in zip(a,b,strict=True)),
                     "early_first_token_forks":sum(i==0 for i in diverged),
                     "first_fork_median":float(np.median(diverged)) if diverged else None,
                     "dense_fence_open":sum(fence(x) for x in a),"compact_fence_open":sum(fence(x) for x in b)}
        effect=np.mean(np.stack(den),axis=0)*100
        indices=rng.integers(0,len(keys),size=(plan["public_bootstrap"],len(keys)))
        ci=np.quantile(effect[indices].mean(1),(.025,.975)).tolist()
        gate=ci[0]>=plan["public_domain_lower_pp"] and (domain!="code" or opening_losses<=plan["maximum_lost_code_openings"])
        stats[domain]={"wordings":form,"strict_difference_pp":float(effect.mean()),"ci95":ci,
                       "code_opening_losses":opening_losses if domain=="code" else None,"passed":gate}
    write_json(REPORT/"public_quality.json",{"model_sha256":artifact["model_sha256"],"domains":stats,
               "qualified_public":all(v["passed"] for v in stats.values())})
    print(stats,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","build","math","code","report"))
    cli.add_argument("--device",type=int,choices=(4,5),default=4)
    args=cli.parse_args()
    plan=freeze()
    if args.stage=="freeze":
        print(sha(LOCK),flush=True)
    elif args.stage=="report":
        final(plan)
    else:
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        device=torch.device("cuda",args.device)
        torch.cuda.set_device(device)
        lease=old.archive.base.ROOT.parent/f"cuda{args.device}.lease"
        with lease.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.stage=="build":
                profile,bank=qualification(plan,device)
                gc.collect()
                torch.cuda.empty_cache()
                artifact=materialize(plan,bank)
                admitted=independent(plan,profile,artifact,device)
                write_json(REPORT/"admission.json",{"model_sha256":artifact["model_sha256"],
                           "qualification_pass":profile["admitted_for_independent"],"independent_pass":admitted,
                           "selected_role":profile["selected_role"],"physical_parameters":artifact["physical_parameters"]})
            else:
                suite(plan,args.stage,device)
