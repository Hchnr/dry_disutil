"""Test teacher reciprocal FFN differences before the compact pupil's first faulty action."""

from pathlib import Path

import torch

from scripts import audit_olmo3_presence_upstream_causal as branch
from scripts import audit_olmo3_state_control_examples as examples
from scripts import audit_olmo3_state_control_forks as native
from scripts.ifeval_run import sha, write_json


study,prior,driver=native.study,native.prior,native.driver
LOCK=study.receipt("prebranch_protocol")
OUT=study.receipt("prebranch_causal")
LAYER=28
RADIUS=.15


def profile(cases,baseline,i,shape,words):
    initial=driver.words(baseline[str(shape)][i])
    split=next((q for q,(a,b) in enumerate(zip(initial,words)) if a!=b),None)
    if split is None or split<8:
        return None
    lane=i%shape
    top=i-lane
    return {"step":split,"lane":lane,"group":cases[top:top+shape],"native":initial[split],"correct":words[split],
            "prefixes":[driver.words(r)[:split] for r in baseline[str(shape)][top:top+shape]]}


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    plan=study.freeze()
    ordinary=study.saved(native.DONORS)["eligible"]
    conditioned=study.saved(examples.DONOR)
    baseline=study.saved(study.receipt("student"))
    rows=prior.READ(study.CAL)
    train_grid=[]
    confirmed=set(study.saved(native.OUT)["qualified"])|set(study.saved(examples.OUT)["qualified"])
    for i,q in enumerate(rows):
        if q["id"] in confirmed:
            continue
        choices=[r|{"demonstration":False} for r in ordinary.get(q["id"],[]) if r["teacher"]=="code31"]
        choices.extend(r|{"demonstration":True} for r in conditioned if r["id"]==q["id"] and r["strict"])
        if not choices:
            continue
        options=[]
        for r in choices:
            definitions={s:profile(rows,baseline,i,s,r["tokens"]) for s in (4,1)}
            if any(p is None or p["correct"] in plan["stops"] for p in definitions.values()):
                continue
            a,b=definitions.values()
            if (a["native"],a["correct"])!=(b["native"],b["correct"]):
                continue
            options.append((min(p["step"] for p in definitions.values()),int(r["demonstration"]),r,definitions))
        if options:
            _,_,r,defs=max(options,key=lambda x:(x[0],-x[1]))
            train_grid.append({"id":q["id"],"family":q["family"],"i":i,"teacher_demonstration":r["demonstration"],
                               "profiles":{str(k):v for k,v in defs.items()},"opposite":rows[i^1]})
    deps=(Path(__file__),Path(branch.__file__),study.LOCK,native.DONORS,native.OUT,examples.DONOR,examples.OUT,
          study.receipt("student"))
    params={"pins":{str(x):sha(x) for x in deps},"grid":train_grid[:3],"gpu":4,"layer":LAYER,
            "radius":RADIUS,"seed":285293,"policy":"Frozen candidate maximum shared natural prefix among actual strict "
                     "source paths. Before the first native disagreement, compare Code3.1 own and inverse state with the "
                     "same real pupil tokens. Use one B1/B4-shared last-position vector at layer 28, limited to 15% "
                     "of the smaller pupil branch norm. Prohibit any output-token force. Compare equal norm sign reversal "
                     "and coordinate permutation, and check semantic reciprocal program assertions."}
    write_json(LOCK,params)
    return params


def capture(model,tok,plan,p,delta=None,full=False):
    parents=None if full else dict(enumerate(p["prefixes"]))
    treatment={} if delta is None else {LAYER:delta}
    return branch.run_branch(model,tok,plan,p["group"],p["lane"],p["step"],[LAYER],treatment,parents,full)


def teacher_batch(tok,p,opposite=None,demo=False):
    group=list(p["group"])
    i=p["lane"]
    q=group[i] if opposite is None else opposite
    if demo:
        q=q|{"question":q["question"]+" Example behavior: "+q["tests"][0].removeprefix("assert ")+"."}
    prompt=prior.OLD.prior.code_prompt(q)
    group[i]=q|{"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids}
    return p|{"group":group}


@torch.inference_mode()
def run():
    if OUT.exists():
        return study.saved(OUT)
    lock=freeze()
    p=study.freeze()
    cases=prior.READ(study.CAL)
    qualified={}
    results=[]
    if lock["grid"]:
        with prior.gpu_lease(lock["gpu"]) as device:
            torch.set_float32_matmul_precision("highest")
            teacher,ttok=driver.source.open_role(prior.pinned(driver.source.LOCK),"code31",device)
            net,tok=prior.model({"models":{"pupil":p["model"]}},"pupil",device)
            for item in lock["grid"]:
                contexts={}
                directions=[]
                pupil={}
                for shape,q in item["profiles"].items():
                    options=[teacher_batch(ttok,q,a,item["teacher_demonstration"]) for a in (None,item["opposite"])]
                    own,inverse=[capture(teacher,ttok,p,profile)[0] for profile in options]
                    pupil[shape]=capture(net,tok,p,q)[0]
                    w,c=q["native"],q["correct"]
                    contexts[shape]={"pupil":branch.top(pupil[shape].head,c),"teacher_own":branch.top(own.head,c),
                                     "teacher_inverse":branch.top(inverse.head,c),
                                     "own_pair_margin":float(own.head[c]-own.head[w]),
                                     "inverse_pair_margin":float(inverse.head[c]-inverse.head[w])}
                    directions.append(own.vectors[LAYER]-inverse.vectors[LAYER])
                raw=torch.stack(directions).mean(0)
                cap=RADIUS*min(float(z.vectors[LAYER].norm()) for z in pupil.values())
                if not torch.isfinite(raw).all() or float(raw.norm())==0:
                    continue
                dose=min(cap,float(raw.norm()))
                vec=raw*(dose/float(raw.norm()))
                rng=torch.Generator().manual_seed(lock["seed"])
                perm=torch.randperm(vec.numel(),generator=rng).to(device)
                states={}
                for shape,q in item["profiles"].items():
                    rows={}
                    for label,delta in (("release",vec),("opposite",-vec),("permuted",vec[perm])):
                        obs,r=capture(net,tok,p,q,delta,full=True)
                        exact=driver.words(r)[:q["step"]]==q["prefixes"][q["lane"]]
                        target=int(obs.head.argmax())
                        rows[label]={"strict":r["strict"] and exact,"semantic_own_only":exact and native.semantic(tok,cases,item["i"],r),
                                     "tokens":driver.words(r),"terminal":r["terminal"],"actual_norm":obs.realized[LAYER],
                                     "first_action":target,"same_native_prefix":exact,
                                     "actions":[{"native":q["native"],"target":target,"offset":q["step"]}]
                                     if exact and target==q["correct"] else []}
                    rows["foil"]={"strict":rows["opposite"]["strict"] or rows["permuted"]["strict"],
                                  "same_dose":all(rows[k]["same_native_prefix"] and abs(rows[k]["actual_norm"]-dose)<.02
                                                  for k in ("opposite","permuted"))}
                    states[shape]=rows
                good=all(s["release"]["actions"] for s in states.values()) and native.accepted(states)
                result={"id":item["id"],"family":item["family"],"teacher":"code31","anchor":"layer_28_contrast",
                        "contexts":contexts,"norm":dose,"states":states,"qualified":good}
                results.append(result)
                if good:
                    qualified[item["id"]]=result
                print("prebranch",item["id"],contexts, dose,
                      {s:{a:(rows[a]["first_action"],rows[a]["strict"]) for a in ("release","opposite","permuted")}
                       for s,rows in states.items()},flush=True)
    study.store("prebranch_causal",{"qualified":qualified,"trials":results},(LOCK,Path(__file__)))
    return study.saved(OUT)


if __name__=="__main__":
    run()
