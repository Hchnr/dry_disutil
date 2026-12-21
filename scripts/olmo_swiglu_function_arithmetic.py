"""Fold the full nonlinear Math–Base FFN response into a native Code student."""

import argparse
import json
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, ffn_keys
from drydistill.generation import prompt
from drydistill.olmo_rope import olmo_layer_rope
from safetensors import safe_open
from safetensors.torch import save_file
from scripts import audit_math500_teacher_complementarity as m500
from scripts import olmo_code_execution_forks as evals
from scripts import olmo_code_revision_branch_preference as physical
from scripts import olmo_math_code_domain_covariance as scorer
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json


REPORT = REPORTS / "olmo_swiglu_function_arithmetic"
WORK = Path("results/ifeval_fusion/olmo_swiglu_function_arithmetic")
CACHE = Path("/tmp/dry_disutil_20261218/olmo_swiglu_function_arithmetic")
PLAN, FIT = REPORT/"plan.json", REPORT/"fit.json"
AUDIT = REPORT/"independent_function_audit.json"
BASE = Path("data/models/olmo-base")
MODELS = {"code31":m500.MODELS["code31"],"math31":m500.MODELS["math31"],
          "repair":CACHE/"repair","control":CACHE/"control"}
LAYERS=tuple(range(16,32))
KEYS={(layer,k):name for layer in LAYERS for k,name in enumerate(ffn_keys(layer))}
ALPHA=0.625
ORDER=12
SEED=20261219

PROGRAMS=(
    ("diagonal_span(grid)", "Sum entries on the main diagonal in a possibly ragged list of rows. Skip a row when it lacks its own diagonal index.", "sum(row[i] for i,row in enumerate(grid) if i<len(row))", ("[[1,2],[3,4],[],[1,2,3,8]]",13),("[]",0),("[[],[9,5]]",5)),
    ("paired_boundaries(points,k)", "Partition a sorted list whenever the next value exceeds the previous value by more than k. Return the first and last value of each part as tuples.", "[(points[a],points[b-1]) for h in ([0]+[i for i in range(1,len(points)) if points[i]-points[i-1]>k]+[len(points)],) for a,b in zip(h,h[1:]) if a<b]", ("[1,3,5,9,17,17],2",[(1,5),(9,9),(17,17)]),("[],2",[]),("[1,1],0",[(1,1)])),
    ("highest_unique_index(xs)", "Return the zero-based index of the greatest value that occurs exactly once. Return minus one if none exists.", "next((xs.index(x) for x in sorted(set(xs),reverse=True) if xs.count(x)==1),-1)", ("[6,9,9,4]",0),("[1,1]",-1),("[9]",0)),
    ("quota_steps(amount,limits)", "Spend the remaining nonnegative amount along the list of nonnegative limits. Return the amount spent at each step; each step can spend at most its limit.", "[min(lim,max(0,amount-sum(limits[:i]))) for i,lim in enumerate(limits)]", ("8,[3,7,1]",[3,5,0]),("0,[2,7]",[0,0]),("3,[]",[])),
    ("midpoint_difference(a,b)", "For two equally long integer lists return the sum of absolute differences between a[i] and b[i] restricted to indices odd in zero-based numbering.", "sum(abs(x-y) for x,y in zip(a[1::2],b[1::2]))", ("[7,5,4,2],[2,0,3,8]",11),("[],[]",0),("[1],[4]",0)),
    ("quote_depths(text)", "Return the maximum nesting depth of balanced parentheses in text. Ignore nonparenthesis characters.", "max([0]+[s.count('(')-s.count(')') for i in range(1,len(text)+1) for s in [text[:i]]])", ("'a((b)c)(d)'",2),("'plain'",0),("'()(()(()))'",3)),
    ("gap_weighted_sum(xs,cap)", "Add differences of consecutive integers after replacing each difference above cap by cap and each difference below negative cap by negative cap.", "sum(max(-cap,min(cap,b-a)) for a,b in zip(xs,xs[1:]))", ("[4,9,2,4],3",2),("[],1",0),("[1,3,9],0",0)),
    ("packed_inventory(xs)", "Return sorted pairs of an integer and its multiplicity, retaining only integers that occur at least twice.", "[(v,xs.count(v)) for v in sorted(set(xs)) if xs.count(v)>=2]", ("[5,2,5,1,2,2]",[(2,3),(5,2)]),("[4]",[]),("[]",[])),
    ("cutoff_digit_blocks(text)", "Return the sum of all maximal ASCII decimal digit blocks shorter than three characters. Ignore all other blocks and characters.", "sum(int(v) for v in __import__('re').findall(r'[0-9]+',text) if len(v)<3)", ("'x12y123z3'",15),("'001a07'",7),("'word'",0)),
    ("equal_partition_sum(values,k)", "Return True if every full group of k consecutive values taken from the start has the same sum. Ignore the incomplete final group.", "len({sum(values[i:i+k]) for i in range(0,len(values)-k+1,k)})<=1", ("[1,4,2,3,99],2",True),("[1,4,2,7],2",False),("[],1",True)),
    ("day_span_by_key(events)", "Return the greatest day minus least day for each key appearing in key-day pairs, using zero for a key with one distinct day.", "{k:max(d for a,d in events if a==k)-min(d for a,d in events if a==k) for k in {x for x,_ in events}}", ("[('a',8),('b',4),('a',2)]",{"a":6,"b":0}),("[]",{}),("[('a',-3),('a',-5)]",{"a":2})),
    ("enclosed_sections(values)", "Count positions i with a strictly lower value at both immediately adjacent positions. End positions cannot count.", "sum(a<b and c<b for a,b,c in zip(values,values[1:],values[2:]))", ("[1,5,2,4,0]",2),("[1,1,1]",0),("[]",0)),
    ("threshold_bins(bins,low,high)", "Return the indices whose integer bin totals lie within the inclusive bounds. A bin total is the sum of its list.", "[i for i,row in enumerate(bins) if low<=sum(row)<=high]", ("[[1,4],[],[10],[-2,3]],0,5",[0,1,3]),("[[1],[]],0,0",[1]),("[],0,1",[])),
    ("harbor_risings(xs)", "Return the number of pairs i < j with xs[j] greater than xs[i], counting each index pair once.", "sum(x<y for i,x in enumerate(xs) for y in xs[i+1:])", ("[4,1,2,5]",4),("[1,1,1]",0),("[]",0)),
    ("even_weighted_text(names)", "Take names at even zero-based positions, repeat each according to the length of its name, and return the concatenation.", "''.join(x*len(x) for x in names[::2])", ("['ab','s','x','q']","ababx"),("[]",""),("['','a','bb']","bbbb")),
    ("distance_to_interval(x,lo,hi)", "Return the smallest absolute difference between integer x and an integer in the closed interval. Endpoints lo and hi satisfy lo <= hi.", "max(lo-x,x-hi,0)", ("4,2,5",0),("-4,1,7",5),("11,2,10",1)),
)


def read(path):
    return json.loads(path.read_text())


def freeze():
    if PLAN.exists():
        return checked()
    source=scorer.PLAN
    previous=read(source)
    settings=previous["settings"]
    tok=Tokenizer.from_file(settings["tokenizer"])
    math_tok=Tokenizer.from_file(str(MODELS["math31"]/"tokenizer.json"))
    blocked,documents=pools.banned_rows()
    others=sorted(REPORTS.glob("*/plan.json"))
    for path in others:
        blocked.extend(pools.row_fields(read(path)))
    refs=pools.take("swiglu-arithmetic-blind-code",evals.authored(PROGRAMS,"swiglu-blind"),16,blocked,check_ref=True)
    blocked.extend(x["question"] for x in refs)
    verify(m500.DATA,m500.DATA_SHA256)
    pool=[]
    for line in m500.DATA.read_text().splitlines():
        data=json.loads(line)
        answer=data["answer"].strip()
        boxed=m500.REFERENCE_BOX.match(data["solution"],data["solution"].rfind(r"\boxed{"))
        if data["level"] in (3,4,5) and m500.LABEL.fullmatch(answer) and boxed and Fraction(
                boxed.group("value").replace(",",""))==Fraction(answer.replace(",","")):
            pool.append({"id":data["unique_id"],"task":"gsm_diag","question":data["problem"],"answer":answer})
    mathematics=pools.take("swiglu-arithmetic-blind-math",pool,24,blocked)
    holdout=evals.pack_code(refs,settings,tok)
    for row in mathematics:
        text,_=prompt(row,settings)
        holdout.append({"row":row,"input":tok.encode(text,add_special_tokens=False).ids,"limit":1536})
    for case in holdout:
        formatted,_=prompt(case["row"],settings)
        other=math_tok.encode(formatted,add_special_tokens=False).ids
        if other!=case["input"] or set(previous["reserved_aliases"]).intersection(other):
            raise ValueError("A teacher tokenizer changes the canonical blind input")
    refs=[Path(__file__),Path(evals.__file__),Path(physical.__file__),Path(scorer.__file__),source,m500.DATA,
          BASE/"source.json",*(MODELS[k]/"source.json" for k in ("code31","math31")),
          *(MODELS[k]/"tokenizer.json" for k in ("code31","math31")),Path("src/drydistill/generation.py"),
          Path("src/drydistill/code_test.py"),Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/olmo_decode.py"),
          *documents,*others]
    plan={"files":{str(file):sha(file) for file in sorted(set(refs))},
          "blind":holdout,"settings":settings,"reserved_aliases":previous["reserved_aliases"],
          "layers":list(LAYERS),"alpha":ALPHA,"quadrature_order_two_gates":ORDER,
          "audit_only":{domain:group["check"] for domain,group in previous["captures"].items()},
          "construction":"No text, model forward pass or backward. Fold the per-channel function target F_code + alpha*(F_math - F_base) under x ~ iid N(0,1). Gate and up installed in actual BF16 from naive arithmetic before solving the nonlinear moment of down.",
          "control":"Same gate/up tensors. Down along plain Math-base additive difference, orbiting between neighboring actual BF16 scale endpoints if necessary, to match actual squared displacement separately for every layer.",
          "admission":"Patient paired specialty advantage over within-resample best teacher and point over same-dose physical control, plus retain Code3.1 code mean. No cohort used for shape, source choice or dose."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,plan)
    print(sha(PLAN),len(holdout),flush=True)
    return plan


def checked():
    plan=read(PLAN)
    for path,digest in plan["files"].items():
        verify(Path(path),digest)
    return plan


def quadrature(device):
    z,w=np.polynomial.hermite.hermgauss(ORDER)
    z=torch.as_tensor(z*2**.5,device=device)
    w=torch.as_tensor(w/np.sqrt(np.pi),device=device)
    a,b=torch.meshgrid(z,z,indexing="ij")
    return a.reshape(1,-1),b.reshape(1,-1),(w[:,None]*w[None,:]).reshape(1,-1)


def cross(gate_a,up_a,gate_b,up_b,nodes):
    z1,z2,w=nodes
    result=[]
    for i in range(0,len(gate_a),512):
        a,ua,b,ub=(t[i:i+512].double() for t in (gate_a,up_a,gate_b,up_b))
        norm=torch.linalg.vector_norm(a,dim=1,keepdim=True)
        v=a/norm
        along=(b*v).sum(1,keepdim=True)
        perp=b-along*v
        magnitude=torch.linalg.vector_norm(perp,dim=1,keepdim=True)
        u=perp/magnitude.clamp_min(1e-12)
        u=torch.where(magnitude>1e-12,u,0.)
        p,q=((t*v).sum(1,keepdim=True) for t in (ua,ub))
        r,s=((t*u).sum(1,keepdim=True) for t in (ua,ub))
        cov=(ua*ub).sum(1,keepdim=True)-p*q-r*s
        conditioned=(p*z1+r*z2)*(q*z1+s*z2)+cov
        g=F.silu(norm*z1)*F.silu(along*z1+magnitude*z2)
        result.append((conditioned*g*w).sum(1))
    return torch.cat(result)


def interpolate(w,delta,target,layer):
    low,high=0.,1.

    def measure(scale):
        value=(w+scale*delta).bfloat16()
        energy=(value.float()-w).square()
        return value,energy.sum(dtype=torch.float64).item()

    if not torch.count_nonzero(delta) or target<=0:
        raise ValueError("No donor direction or physical target for dose match")
    while measure(high)[1]<target:
        high*=2
        if high>1024:
            raise ValueError("Failed to bracket the fixed dose")
    for _ in range(26):
        m=(low+high)/2
        if measure(m)[1]<target:
            low=m
        else:
            high=m
    a,ea=measure(low)
    b,eb=measure(high)
    if min(abs(ea/target-1),abs(eb/target-1))<1e-6:
        return (a,ea,low,0) if abs(ea-target)<abs(eb-target) else (b,eb,high,0)
    v=w.flatten()
    a,b=a.flatten(),b.flatten()
    diff=(a!=b).nonzero().flatten()
    rand=torch.Generator(device=w.device).manual_seed(SEED+layer)
    order=diff[torch.randperm(len(diff),device=w.device,generator=rand)]
    add=(b[order].float()-v[order]).double().square()-(a[order].float()-v[order]).double().square()
    summed=torch.cat((add.new_zeros(1),add.cumsum(0)))
    n=int((summed-(target-ea)).abs().argmin())
    use=order[:n]
    a[use]=b[use]
    y=a.reshape_as(w)
    energy=(y.float()-w).square().sum(dtype=torch.float64).item()
    if abs(energy/target-1)>1e-5:
        raise ValueError("Reported physical Down doses did not match")
    return y,energy,(low+high)/2,n


def squarenorm(t):
    return float(t.square().sum(dtype=torch.float64))


@torch.inference_mode()
def construct():
    plan=checked()
    if FIT.exists():
        raise FileExistsError(FIT)
    dev="cuda:5"
    bases=[Weights(path) for path in (MODELS["code31"],MODELS["math31"],BASE)]
    for source in bases:
        for leaf,digest in source.source["weights"].items():
            verify(source.path/leaf,digest)
    tensors={role:{} for role in ("repair","control")}
    measurements={}
    nodes=quadrature(dev)
    for layer in LAYERS:
        code,math,base=[tuple(source.tensor(name,dev) for name in ffn_keys(layer)) for source in bases]
        g,u=[(c.float()+ALPHA*(m.float()-b.float())).bfloat16() for c,m,b in zip(code[:2],math[:2],base[:2],strict=True)]
        sq=cross(g,u,g,u,nodes).clamp_min(1e-24)
        weights=[cross(g,u,y[0],y[1],nodes)/sq for y in (code,math,base)]
        c,m,b=(t[-1].float() for t in (code,math,base))
        best=c*weights[0].float()+ALPHA*(m*weights[1].float()-b*weights[2].float())
        fit_down=best.bfloat16()
        fit_dose=squarenorm(fit_down.float()-c)
        control_down,control_dose,control_scale,rounded=interpolate(c,m-b,fit_dose,layer)
        g_dose,u_dose=(squarenorm(y.float()-c0.float()) for y,c0 in zip((g,u),code[:2],strict=True))
        optimum_gap=float(((control_down.float()-best).square()*sq).sum(dtype=torch.float64)-
                          ((fit_down.float()-best).square()*sq).sum(dtype=torch.float64))
        measurements[layer]={"gate_dose":g_dose,"up_dose":u_dose,"down_fit_dose":fit_dose,
                             "down_control_dose":control_dose,"rounding_endpoint_coordinates":rounded,
                             "control_scale":control_scale,"exact_expected_channel_loss_reduction":optimum_gap,
                             "raw_plan_donor_squared":[squarenorm(m0.float()-b0.float()) for m0,b0 in zip(math,base,strict=True)],
                             "down_channels_with_quantized_difference":int((fit_down!=control_down).any(0).sum()),
                             "down_physical_endpoint_difference":squarenorm(fit_down.float()-control_down.float())}
        for role,d in (("repair",fit_down),("control",control_down)):
            for index,x in enumerate((g,u,d)):
                tensors[role][KEYS[layer,index]]=x.cpu()
        print(layer,fit_dose,control_dose,control_scale,rounded,optimum_gap,flush=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    edits={}
    for role,data in tensors.items():
        out=CACHE/f"{role}_down.safetensors"
        save_file(data,out)
        edits[role]={"sha256":sha(out),"bf16_squared_displacement":sum(
            v["gate_dose"]+v["up_dose"]+v["down_fit_dose" if role=="repair" else "down_control_dose"]
            for v in measurements.values())}
    result={"plan_sha256":sha(PLAN),"edits":edits,"layers":measurements,"data_input_tokens":0,
            "model_forward_calls":0,"backward_calls":0}
    write_json(FIT,result)
    print(sha(FIT),edits,flush=True)


def export():
    physical.REPORT,physical.CACHE,physical.PLAN,physical.FIT,physical.KEYS=REPORT,CACHE,PLAN,FIT,KEYS
    physical.export()


@torch.inference_mode()
def audit():
    plan=checked()
    fit=read(FIT)
    verify(PLAN,fit["plan_sha256"])
    net=scorer.archives.model("code31")
    device=net.device
    matrices=[Weights(folder) for folder in (MODELS["code31"],MODELS["math31"],BASE)]
    active={}
    sample={l:{"math":[],"code":[]} for l in LAYERS}

    def hook(layer):
        def record(_m,args):
            sample[layer][active["domain"]].append(args[0][0,active["positions"]].clone())
        return record

    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(net))
        for layer in LAYERS:
            stack.callback(net.model.layers[layer].mlp.register_forward_pre_hook(hook(layer)).remove)
        for domain,rows in plan["audit_only"].items():
            for row in rows:
                active.update(domain=domain,positions=row["positions"])
                net.model(torch.tensor([row["input"]],device=device),use_cache=False)
    comparisons={}

    def response(x,weights):
        gg,uu,dd=weights
        return F.linear(F.silu(F.linear(x,gg))*F.linear(x,uu),dd)

    with ExitStack() as stack:
        stores={}
        for role in ("repair","control"):
            file=CACHE/f"{role}_down.safetensors"
            verify(file,fit["edits"][role]["sha256"])
            stores[role]=stack.enter_context(safe_open(file,framework="pt",device="cpu"))
        for l,group in sample.items():
            states={d:torch.cat(x) for d,x in group.items()}
            ws=[tuple(m.tensor(k,device) for k in ffn_keys(l)) for m in matrices]
            edits={role:tuple(f.get_tensor(k).to(device) for k in ffn_keys(l)) for role,f in stores.items()}
            pnorm=net.model.layers[l].post_feedforward_layernorm
            details={}
            for domain,x in states.items():
                code,math,base=[response(x,w).float() for w in ws]
                target=code+ALPHA*(math-base)
                bnorm=pnorm(code.bfloat16()).float()
                tnorm=pnorm(target.bfloat16()).float()
                e,ne=squarenorm(target-code),squarenorm(tnorm-bnorm)
                entries={}
                for role,w in edits.items():
                    actual=response(x,w)
                    entries[role]={"pre_rms_relative_err":squarenorm(actual.float()-target)/e,
                                   "post_rms_relative_err":squarenorm(pnorm(actual).float()-tnorm)/ne}
                details[domain]={"pre_rms_reference_energy":e,"post_rms_reference_energy":ne,"measured":entries}
            comparisons[l]=details
    write_json(AUDIT,{"plan_sha256":sha(PLAN),"fit_sha256":sha(FIT),"independent_input_tokens":{d:sum(len(x["input"]) for x in r)
              for d,r in plan["audit_only"].items()},"measured":comparisons})
    print(sha(AUDIT),flush=True)


def bind():
    evals.REPORT,evals.WORK,evals.CACHE,evals.PLAN,evals.FIT,evals.MODELS=REPORT,WORK,CACHE,PLAN,FIT,MODELS
    scorer.REPORT,scorer.WORK,scorer.CACHE,scorer.PLAN,scorer.FIT,scorer.MODEL=REPORT,WORK,CACHE,PLAN,FIT,MODELS


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","fit","export","audit","blind","score"))
    p.add_argument("--role",choices=tuple(MODELS))
    a=p.parse_args()
    if a.action=="freeze":
        freeze()
    elif a.action=="fit":
        construct()
    elif a.action=="export":
        export()
    elif a.action=="audit":
        audit()
    elif a.action=="score":
        bind()
        scorer.summarize()
    elif a.role:
        bind()
        evals.run("blind",a.role)
    else:
        p.error("blind requires a role")
