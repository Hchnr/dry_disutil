"""Fit a Math-base delta along localized conditions on frozen full trajectories."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from drydistill.fusion_export import Weights
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo_code_execution_forks as blind
from scripts import olmo_code_revision_branch_preference as physical
from scripts import olmo_math_code_middle_transport as archives
from scripts.ifeval_run import REPORTS, sha, verify, write_json


REPORT = REPORTS / "olmo_math_code_domain_covariance"
WORK = Path("results/ifeval_fusion/olmo_math_code_domain_covariance")
CACHE = Path("/tmp/dry_disutil_20261218/olmo_math_code_domain_covariance")
PLAN, FIT = REPORT / "plan.json", REPORT / "fit.json"
PRISTINE = REPORTS / "olmo_code_execution_forks/plan.json"
PRISTINE_EXTRA = PRISTINE.parent / "support_replication/plan.json"
BASE = Path("data/models/olmo-base")
MODEL = {"code31":archives.MODELS["code31"],"math31":archives.MODELS["math31"],
         "repair":CACHE/"repair","control":CACHE/"control"}
LAYERS = (7,11,15,19,23,27)
GROUPS = ("self_attn.o_proj","mlp.down_proj")
KEYS = {(i,n):f"model.layers.{i}.{n}.weight" for i in LAYERS for n in GROUPS}
RANK = 64
DOMAIN_PENALTY = 4.
RIDGE = .10
REFERENCE_SCALE = .75
STRIDE_SAMPLE = 16
N_FIT = 16
N_CHECK = 8
SEED = 20261219


def read(path):
    return json.loads(path.read_text())


def anchored_rows(case,raw):
    prefix, continuation = case["input"], raw["generated"]
    if len(continuation)<STRIDE_SAMPLE:
        raise ValueError("A full successful teacher continuation is unexpectedly short")
    positions=np.linspace(len(prefix)-1,len(prefix)+len(continuation)-1,STRIDE_SAMPLE,dtype=int).tolist()
    return {"id":case["row"]["id"],"question":case["row"]["question"],
            "input":prefix+continuation,"positions":positions,"generated":len(continuation),
            "prompt_tokens":len(prefix),"stop":raw["finish"]}


def collect():
    history,files,_=archives.sources()
    pristine=read(PRISTINE)
    groups = {"math": [],"code":[]}
    forms=archives.pools.diag.words
    banned={forms(c["row"]["question"]) for c in pristine["blind"]}
    aliases=set(pristine["reserved_aliases"])
    used=set()
    for order,case,code,math_row in history:
        task=case["row"]["task"]
        group,raw = ("math",math_row) if task=="gsm_diag" else ("code",code)
        if task not in ("gsm_diag","mbpp_diag") or not raw["correct"] or (
                group=="math" and raw["finish"]!="eos") or raw["finish"]=="length":
            continue
        key=forms(case["row"]["question"])
        if key in banned or (group,key) in used or len(raw["generated"])<STRIDE_SAMPLE or aliases.intersection(
                case["input"]+raw["generated"]):
            continue
        used.add((group,key))
        groups[group].append(anchored_rows(case,raw) | {"capture_source":f"archive:{order}"})
    teach=Path("results/ifeval_fusion/olmo_code_execution_forks")
    for plan,folder in ((PRISTINE,teach),(PRISTINE_EXTRA,teach/"support_replication")):
        code_path=folder/"train_code31.json"
        raw=archives.records(code_path,plan,MODEL["code31"]/"source.json","plan_sha256","checkpoint_sha256")
        for case in read(plan)["training_cases"]:
            r=raw[case["row"]["id"]]
            key=forms(case["row"]["question"])
            if not r["correct"] or r["finish"]=="length" or len(r["generated"])<STRIDE_SAMPLE or (
                    "code",key) in used or key in banned or aliases.intersection(case["input"]+r["generated"]):
                continue
            used.add(("code",key))
            groups["code"].append(anchored_rows(case,r) | {"capture_source":str(plan)})
        files.extend((plan,code_path))
    for group,rows in groups.items():
        rows.sort(key=lambda x:archives.hash_key(f"domain-covariance-{group}",x["id"]))
        if len(rows)<N_FIT+N_CHECK:
            raise ValueError(f"Only {len(rows)} verified disjoint {group} trajectories available")
    result={name:{key:rows[lo:hi] for key,lo,hi in (("fit",0,N_FIT),("check",N_FIT,N_FIT+N_CHECK))}
            for name,rows in groups.items()}
    return pristine,result,files


def freeze():
    if PLAN.exists():
        return checked()
    old,captures,files=collect()
    for r in ("math31","code31","repair","control"):
        for f in (blind.WORK/f"blind_{r}.json",blind.WORK/"support_replication"/f"blind_{r}.json"):
            if f.exists():
                raise ValueError("Frozen joint blind cohort has already been generated")
    refs=[Path(__file__),BASE/"source.json",Path(blind.__file__),Path(physical.__file__),Path(archives.__file__),
          Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/generation.py"),
          Path("src/drydistill/code_test.py"),PRISTINE,*files]
    plan={"files":{str(x):sha(x) for x in sorted(set(refs))},"captures":captures,"blind":old["blind"],
          "settings":old["settings"],"reserved_aliases":old["reserved_aliases"],"support_layers":list(LAYERS),
          "projections":list(GROUPS),"source_delta":"Math3.1 minus common OLMo3 Base, additive over Code3.1",
          "rank":RANK,"code_response_penalty":DOMAIN_PENALTY,"relative_ridge":RIDGE,
          "physical_dose_reference":REFERENCE_SCALE,"positions_per_complete_trajectory":STRIDE_SAMPLE,
          "control":"Identical rank and fit rows. Put first eight mathematics plus first eight code trajectories in positive pseudo-domain, remaining half of each in the protected pseudo-domain. Match actual BF16 squared dose per projection.",
          "admission":"Combined strict math and equally weighted program formats above candidate control and both teachers; paired lower 95 percent over best resampled teacher positive, and executed Code.3.1 aggregate maintained.",
          "blind_source":"56 never-scored official scalar math and authored program items from an earlier gated experiment, no edit or holdout selection"}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,plan)
    print(sha(PLAN),{k:{s:len(v) for s,v in t.items()} for k,t in captures.items()},len(plan["blind"]),flush=True)
    return plan


def checked():
    x=read(PLAN)
    for path,digest in x["files"].items():
        verify(Path(path),digest)
    return x


@torch.inference_mode()
def features(net,plan):
    feats={k:{f"{d}_{s}":[] for d in ("math","code") for s in ("fit","check")} for k in KEYS}
    live={}

    def capture(key):
        def hook(_module,args):
            feats[key][live["cohort"]].append(args[0][0,live["positions"]].clone())
        return hook

    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(net))
        for layer,group in KEYS:
            matrix=net.model.layers[layer].get_submodule(group)
            stack.callback(matrix.register_forward_pre_hook(capture((layer,group))).remove)
        for domain,sets in plan["captures"].items():
            for split,rows in sets.items():
                for row in rows:
                    live.update(cohort=f"{domain}_{split}",positions=row["positions"])
                    net.model(torch.tensor([row["input"]],device=net.device),use_cache=False)
    return {key:{name:torch.stack(samples).float() for name,samples in values.items()} for key,values in feats.items()}


def conditional_delta(donor,math_rows,code_rows):
    a=math_rows.flatten(0,1)
    b=code_rows.flatten(0,1)
    x=torch.cat((a/math.sqrt(len(a)),b*math.sqrt(DOMAIN_PENALTY/len(b))))
    y=torch.nn.functional.linear(x[:len(a)],donor)
    u,s,_=torch.linalg.svd(y,full_matrices=False)
    keep=u[:,:RANK]
    y=(keep@keep.T)@y
    gram=x@x.T
    gram.diagonal().add_(RIDGE*gram.diagonal().mean())
    dual=torch.linalg.solve(gram,x)
    return y.T@dual[:len(a)],float(s[:RANK].square().sum()/s.square().sum())


def written(weight,direction,scale):
    actual=(weight+direction*scale).bfloat16()
    diff=actual.float()-weight
    return actual,float(diff.square().sum(dtype=torch.float64)),diff


def match(weight,direction,reference):
    if reference<=0 or not torch.isfinite(direction).all() or not torch.count_nonzero(direction):
        raise ValueError("The physical reference or candidate dose is empty")
    high=1.
    while written(weight,direction,high)[1]<reference:
        high*=2.
        if high>1024.:
            raise ValueError("No finite scale reaches the frozen physical dose")
    low=0.
    best=None
    for _ in range(23):
        middle=(low+high)/2
        value=written(weight,direction,middle)
        if best is None or abs(value[1]-reference)<abs(best[1]-reference):
            best=value+(middle,)
        if value[1]<reference:
            low=middle
        else:
            high=middle
    return best


def loss(rows,reference,actual,positive):
    state=rows.flatten(0,1)
    source=torch.nn.functional.linear(state,reference)
    response=torch.nn.functional.linear(state,actual)
    error=response-source if positive else response
    return {"ratio":float(error.square().sum()/source.square().sum()),"source_energy":float(source.square().sum()),
            "actual_response_energy":float(response.square().sum())}


@torch.inference_mode()
def fit():
    plan=checked()
    if FIT.exists():
        raise FileExistsError(FIT)
    net=archives.model("code31")
    mats=features(net,plan)
    base,math_model=(Weights(folder) for folder in (BASE,MODEL["math31"]))
    for model in (base,math_model):
        for file,digest in model.source["weights"].items():
            verify(model.path/file,digest)
    out={name:{} for name in ("repair","control")}
    details={}
    for (layer,kind),key in KEYS.items():
        matrix=net.model.layers[layer].get_submodule(kind).weight
        source=math_model.tensor(key,net.device).float()-base.tensor(key,net.device).float()
        actual=matrix.float()
        canonical=written(actual,source,REFERENCE_SCALE)[1]
        values=mats.pop((layer,kind))
        m,c=(values[f"{d}_fit"] for d in ("math","code"))
        a,b=(torch.cat((m[j:j+N_FIT//2],c[j:j+N_FIT//2])) for j in (0,N_FIT//2))
        data={"repair":(m,c),"control":(a,b)}
        entry={"reference_bf16_squared":canonical,"features":{}, "reference_squared":float(source.square().sum(dtype=torch.float64))}
        for role,(x,y) in data.items():
            direction,energy=conditional_delta(source,x,y)
            weights,dose,shift,scale=match(actual,direction,canonical)
            if abs(dose/canonical-1)>.0005:
                raise ValueError(f"True bfloat16 dose didn't match on {key}")
            out[role][key]=weights.cpu()
            entry["features"][role]={"actual_dose_squared":dose,"math_response_rank_coverage":energy,"dose_scale":scale,
                "math_fit":loss(m,source,shift,True),"code_fit":loss(c,source,shift,False),
                "math_check":loss(values["math_check"],source,shift,True),
                "code_check":loss(values["code_check"],source,shift,False)}
        details[key]=entry
        print(layer,kind,canonical,[(k,v["math_check"]["ratio"],v["code_check"]["ratio"])
                                    for k,v in entry["features"].items()],flush=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    edits={}
    for role,tensors in out.items():
        tensor_path=CACHE/f"{role}_down.safetensors"
        save_file(tensors,tensor_path)
        edits[role]={"sha256":sha(tensor_path),"bf16_squared_displacement":sum(
            e["features"][role]["actual_dose_squared"] for e in details.values())}
    counts={d:{s:sum(len(x["input"]) for x in seq) for s,seq in groups.items()} for d,groups in plan["captures"].items()}
    payload={"plan_sha256":sha(PLAN),"edits":edits,"per_projection":details,"input_positions":counts,
             "teacher_new_generation_tokens":0,"backward_calls":0,"capture_calls":2*(N_FIT+N_CHECK)}
    write_json(FIT,payload)
    print(sha(FIT),counts,edits,flush=True)


def export():
    physical.REPORT,physical.CACHE,physical.PLAN,physical.FIT,physical.KEYS = REPORT,CACHE,PLAN,FIT,KEYS
    physical.export()


def bind():
    blind.REPORT,blind.WORK,blind.CACHE,blind.PLAN,blind.FIT,blind.MODELS = REPORT,WORK,CACHE,PLAN,FIT,MODEL


def summarize():
    plan=checked()
    bind()
    names=tuple(MODEL)
    arms={r:blind.recorded("blind",r) for r in names}
    ids={group:[c["row"]["id"] for c in plan["blind"] if c["row"].get("form","math")==group]
         for group in ("math","natural","signed")}
    arr={}
    for grp,keys in ids.items():
        metric="strict" if grp=="math" else "correct"
        arr[grp]=np.asarray([[a[i][metric] for i in keys] for a in arms.values()],dtype=float)
    arr["raw_math"]=np.asarray([[a[i]["correct"] for i in ids["math"]] for a in arms.values()],dtype=float)
    code_mixed=(arr["natural"]+arr["signed"])/2
    p,v=bootstrap({"math":arr["math"],"code_mean":code_mixed},10_000,SEED)
    p["primary"],v["primary"]=p.pop("specialty"),v.pop("specialty")
    for m in ("natural","signed","raw_math"):
        fs,ds=bootstrap({m:arr[m]},10_000,SEED)
        p[m],v[m]=fs[m],ds[m]
    results={}
    for metric,points in p.items():
        sims=v[metric]
        pair=lambda point,draws:{"pp":float(point),"ci":np.quantile(draws,[.025,.975]).tolist()}
        results[metric]={r:pair(points[2]-points[i],sims[2]-sims[i]) for i,r in enumerate(names) if i!=2}
        results[metric]["best_teacher"]=pair(points[2]-points[:2].max(),sims[2]-sims[:2].max(0))
    counts={m:dict(zip(names,a.sum(1).astype(int).tolist(),strict=True)) for m,a in arr.items()}
    out={"plan_sha256":sha(PLAN),"fit_sha256":sha(FIT),"records":{r:sha(blind.raw("blind",r)) for r in names},
         "counts":counts,"rates":{m:dict(zip(names,value.tolist(),strict=True)) for m,value in p.items()},
         "paired":results,"admitted":results["primary"]["best_teacher"]["ci"][0]>0 and
         results["primary"]["control"]["pp"]>0 and p["code_mean"][2]>=p["code_mean"][0]}
    write_json(REPORT/"scores.json",out)
    print(out,flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("action",choices=("freeze","fit","export","blind","score"))
    a.add_argument("--role",choices=tuple(MODEL))
    args=a.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="fit":
        fit()
    elif args.action=="export":
        export()
    elif args.action=="score":
        summarize()
    elif args.role:
        bind()
        blind.run("blind",args.role)
    else:
        a.error("blind needs a role")
