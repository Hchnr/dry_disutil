"""Physical maximin alternative to the raw-loss whole-teacher tangent."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.optimize import minimize

from scripts import eval_olmo31_fusion_independent_domains as sealed
from scripts import eval_olmo31_global_teacher_tangent as score
from scripts import olmo31_global_teacher_tangent as tangent
from scripts.ifeval_run import sha, verify, write_json

REPORT = tangent.REPORT / "maximin"
LOCK = REPORT / "protocol.json"
EVAL = REPORT / "evaluation_protocol.json"
CHECK = REPORT / "checkpoint.json"
RAW = tangent.WORK / "maximin_native"
ROLE = "maximin"


def freeze():
    if LOCK.exists():
        plan = tangent.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    parent = tangent.freeze()
    parts = [tangent.REPORT / f"jacobian_part_{part}.json" for part in range(2)]
    captures = [tangent.read(p) for p in parts]
    for i, r in enumerate(captures):
        verify(tangent.LOCK,r["protocol_sha256"])
        if r["rank"] != i or r["workers"] != 2 or r["mass"] != captures[0]["mass"]:
            raise ValueError("Unpaired source derivative captures")
    refs = (Path(__file__), tangent.LOCK, sealed.LOCK, *parts)
    protocol = {"pins": {str(p): sha(p) for p in refs}, "capture_paths": [str(p) for p in parts],
                "frozen_anchor": parent["models"]["fixed_masked"], "protected_penalty": .3,
                "role": ROLE,
                "scope": "The raw-loss objective predicts opposing mean effects in the two source domains. "
                         "Use the identical whole-model 16-coordinate teacher directions and training folds. "
                         "Maximize worst normalized domain improvement while enforcing no average loss on "
                         "each protection domain. Limit real BF16 squared weight displacement to the original "
                         "directed model's budget. No outcome from any independent arm enters this mapping."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, protocol)
    print("maximin protocol",sha(LOCK),flush=True)
    return protocol


def solve(rows, mass, reference, penalty):
    fit = [q for q in rows if q["fold"] == "train"]

    def cohort(kind, domain):
        return np.array([q["gradient"] for q in fit if q["kind"] == kind and q["domain"] == domain])

    def unit(a):
        return a / max(np.linalg.norm(a),1e-12)

    domains = ("math", "code")
    target = np.array([unit(cohort("promotion",d).mean(0)) for d in domains])
    guard = np.array([unit(cohort("protection",d).mean(0)) for d in domains])
    protected = np.array([unit(x) for d in domains for x in cohort("protection",d)])
    n = len(mass)
    radius = float(np.dot(mass,reference**2))

    def goal(a):
        drift = positive(a)
        return float(-a[-1]+.5*penalty*np.mean(drift**2)), np.r_[penalty*(drift@protected)/len(drift),-1.]

    def positive(a):
        return np.maximum(protected@a[:-1],0.)

    def coefficients(a):
        return np.r_[-target@a[:-1]-a[-1], -guard@a[:-1], radius-np.dot(mass,a[:-1]**2)]

    def jacobian(a):
        return np.vstack((np.c_[-target,-np.ones(2)], np.c_[-guard,np.zeros(2)],np.r_[-2*mass*a[:-1],0.]))

    limits = [(-.5,.25 if i>=8 and key.endswith("ffn_output") else .5) for i,key in enumerate(tangent.LABELS)]
    out = minimize(goal,np.zeros(n+1),jac=True,method="SLSQP",bounds=limits+[(0,2)],
                   constraints={"type":"ineq","fun":coefficients,"jac":jacobian},
                   options={"ftol":1e-11,"maxiter":600})
    if not out.success or min(coefficients(out.x)) < -1e-8 or out.x[-1] < 1e-5:
        raise ValueError(f"No usable common teacher-fusion descent: {out.message}")
    return out.x[:-1], float(out.x[-1])


@torch.no_grad()
def build(gpu):
    if CHECK.is_file():
        return tangent.read(CHECK)
    protocol, parent = freeze(), tangent.freeze()
    records = [tangent.read(Path(p)) for p in protocol["capture_paths"]]
    rows = sum((r["rows"] for r in records),[])
    if {x["id"] for x in rows} != {x["id"] for x in parent["cases"]} or len(rows)!=len(parent["cases"]):
        raise ValueError("Partial calibration data")
    mass = np.array(records[0]["mass"])
    ref = tangent.solve(rows,mass,parent)
    nominal, minimum = solve(rows,mass,ref,protocol["protected_penalty"])
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    model = tangent.load(protocol["frozen_anchor"],device)
    weights, verify_mass, _ = tangent.directions(parent,device)
    if not np.array_equal(verify_mass,mass):
        raise ValueError("Teacher geometry changed")
    base, _ = tangent.physical(model,weights,ref)
    budget = base[0].sum()
    floor, cap = 0., min(1.5,min((.25/v if i>=8 and key.endswith("ffn_output") and v > 0 else .5/abs(v))
                                 for i,(key,v) in enumerate(zip(tangent.LABELS,nominal,strict=True)) if abs(v)>1e-10))
    chosen = None
    for i in range(13):
        scale = cap if i == 0 else (floor+cap)/2
        physical,_ = tangent.physical(model,weights,nominal*scale)
        if physical[0].sum() <= budget:
            chosen = scale, physical
            if i == 0 or (budget-physical[0].sum())/budget < .0005:
                break
            floor = scale
        else:
            cap = scale
    if chosen is None:
        raise ValueError("No BF16 write fits the comparison budget")
    scale, stats = chosen
    actual, changed = tangent.physical(model,weights,nominal*scale,take=True)
    if not np.array_equal(actual,stats):
        raise ValueError("Numerical realization changed at the same BF16 dose")
    model_record = tangent.materialize(ROLE,model,protocol["frozen_anchor"],changed)
    fitted = {}
    fractions = stats[1]/mass
    for fold in ("train","calibration"):
        for domain in ("math","code"):
            for kind in ("promotion","protection"):
                pool = [q for q in rows if (q["fold"],q["domain"],q["kind"])==(fold,domain,kind)]
                fitted[f"{fold}/{domain}/{kind}"] = float(np.mean([q["gradient"]@fractions for q in pool]))
    out = {"protocol_sha256":sha(LOCK),"model":model_record,"expected_normalized_minimum":minimum,
           "directional_projection":fractions.tolist(),"nominal":(nominal*scale).tolist(),
           "group_sse":stats[0].tolist(),"total_sse":float(stats[0].sum()),"reference_sse":float(budget),
           "changed":int(stats[2].sum()),"approx_nll_drift":fitted}
    write_json(CHECK,out)
    print("maximin physical",out["total_sse"],out["reference_sse"],minimum,fitted,flush=True)
    return out


def run(gpu):
    mapping = build(gpu)
    original = sealed.checked()
    if EVAL.exists():
        plan = tangent.read(EVAL)
        verify(CHECK,plan["maximin"]["checkpoint_sha256"])
    else:
        plan = original | {"models":original["models"] | {ROLE:mapping["model"]},
                          "maximin":{"checkpoint_sha256":sha(CHECK),"protocol_sha256":sha(LOCK),
                                     "paired_original_sha256":sha(sealed.LOCK)}}
        write_json(EVAL,plan)
    with patch.multiple(sealed,LOCK=EVAL,RESULTS=RAW,checked=lambda:plan):
        sealed.run(ROLE,f"cuda:{gpu}")


def report():
    plan = tangent.read(EVAL)
    verify(CHECK,plan["maximin"]["checkpoint_sha256"])
    verify(LOCK,plan["maximin"]["protocol_sha256"])
    verify(sealed.LOCK,plan["maximin"]["paired_original_sha256"])
    original = sealed.checked()
    alternatives = score.freeze()
    roles = (*score.ROLES,ROLE)
    data = {}
    refs = {}
    for role in roles:
        data[role] = {}
        for domain in sealed.CAPS:
            protocol, directory, p = ((EVAL,RAW,plan) if role==ROLE else
                                      (score.LOCK,score.OUT,alternatives) if role in tangent.ARMS else
                                      (sealed.LOCK,sealed.RESULTS,original))
            with patch.multiple(sealed, LOCK=protocol, RESULTS=directory):
                rows, mark = sealed.scored(p,role,domain)
            data[role][domain] = rows
            refs[str(directory/f"{role}_{domain}.json")] = mark
    rng = np.random.default_rng(score.SEED)
    result = {}
    for metric, stricter in (("primary",False),("strict",True)):
        args = {}
        for domain in ("math","code"):
            ids = [q["id"] for q in data[roles[0]][domain]]
            if any([q["id"] for q in data[r][domain]]!=ids for r in roles):
                raise ValueError(f"Unpaired maximum tracks at {domain}")
            shape = (score.DRAWS,len(ids))
            picked = rng.integers(len(ids),size=shape)
            values = np.array([[q["primary"] and (not stricter or q["finish"]=="eos")
                                for q in data[r][domain]] for r in roles],dtype=float)
            args[domain] = values,picked
        views={d:(a.mean(axis=1),a[:,chosen].mean(axis=2)) for d,(a,chosen) in args.items()}
        views["joint"]=tuple((m+c)/2 for m,c in zip(views["math"],views["code"],strict=True))
        result[metric]={}
        for domain,(point,draw) in views.items():
            deltas = {}
            comparators = {"fixed":(point[0],draw[0]),"best_teacher":(max(point[1:3]),draw[1:3].max(0)),
                           "raw_tangent":(point[3],draw[3]), "raw_reverse":(point[4],draw[4])}
            for k,(baseline,samples) in comparators.items():
                d=point[-1]-baseline
                ci=np.quantile(draw[-1]-samples,[.025,.975])
                deltas[k]={"difference_pp":float(100*d),"interval95_pp":(100*ci).tolist()}
            result[metric][domain]={"score_pct":{r:float(100*v) for r,v in zip(roles,point,strict=True)},
                                    "maximin_minus":deltas}
    write_json(REPORT/"paired.json",{"protocol_sha256":sha(EVAL),"pins":refs,"results":result})
    print(result,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run","report"))
    cli.add_argument("--gpu",choices=(2,3),type=int,default=3)
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "report":
        report()
    else:
        with (tangent.TMP/f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.use_deterministic_algorithms(True)
            torch.set_float32_matmul_precision("highest")
            run(args.gpu)
