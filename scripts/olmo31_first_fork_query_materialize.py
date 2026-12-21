"""Fold verified first-action rescues into a single native query projection."""

import argparse
import csv
import shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.fusion_export import Weights
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_first_fork_query_gate as gate
from scripts import olmo31_execution_delta_restore as evaluation
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo_swiglu_function_arithmetic import interpolate
from scripts.report_math_code_channel_formal import paired


CONFIG = gate.REPORT / "materialization_protocol.json"
FIT = gate.REPORT / "fit.json"
ROLES = ("code31", "math31", "restore", "uniform")
CAP, RIDGE = .85, .08


def freeze():
    if CONFIG.exists():
        p = gate.read(CONFIG)
        for f,s in p["sources"].items():
            verify(Path(f),s)
        return p
    gate.checked()
    refs = [Path(__file__),gate.PLAN,Path(gate.__file__),Path(evaluation.__file__),Path("scripts/olmo_swiglu_function_arithmetic.py")]
    p = {"sources":{str(f):sha(f) for f in refs},"edited_tensor":gate.KEY,"norm_cap":CAP,"ridge_factor":RIDGE,
         "target":"Native verified rescue action minus replay original action logit. Shift is clamp(0.20 - original margin, min=.25, max=1.50). Solve a dual Gram ridge of gradient outer products at exactly the last query of each shared prefix. Put the query input directions in the orthogonal complement of all prospectively selected exact code and continued math guard feature rows.",
         "control":"Cycle the output-side query gradient vectors by one witness, keep same guarded input support and objective row magnitudes. Match real BF16 squared displacement of the originally frozen Q tensor. No update to any safety tokens or output-specific rows.",
         "export_gate":"Use fixed native BF16 replay: candidate changes greedy token to the verified alternate on at least two causal witnesses, beats matched control count, and produces no nonfinite logits. Do not change layer, budget, or target if under gate.",
         "fresh_gate":"Strict explicit correct with actual EOS and programs passing the frozen executor. Require positive paired lower 95 percent bound vs maximum original teacher, positive point vs matched control, and Code3.1 program accuracy or better. Original project qualification remains separate."}
    write_json(CONFIG,p)
    print("materialization locked",sha(CONFIG),flush=True)
    return p


def guard_basis(model, module, groups):
    rows = []
    with torch.inference_mode(), olmo_layer_rope(model):
        for items in groups.values():
            for record in items:
                def take(_module,args):
                    rows.append(args[0][0,record["positions"]].float().clone())
                handle = module.register_forward_pre_hook(take)
                try:
                    model.model(torch.tensor([record["ids"]],device=model.device),use_cache=False)
                finally:
                    handle.remove()
    joined = torch.cat(rows)
    _,s,v = torch.linalg.svd(joined,full_matrices=False)
    return v[s > 1e-5*s[0]].clone()


def derivative(model,module,cas,a,b):
    held = {}

    def take(_module,args,output):
        held["x"] = args[0][0,-1].detach().float()
        held["q"] = output.detach().requires_grad_(True)
        return held["q"]

    handle = module.register_forward_hook(take)
    try:
        with olmo_layer_rope(model):
            z = model(torch.tensor([cas["ids"]],device=model.device),use_cache=False,logits_to_keep=1).logits[0,0].float()
        margin = z[a]-z[b]
        g, = torch.autograd.grad(margin,held["q"])
    finally:
        handle.remove()
    return held["x"],g[0,-1].detach().float(),float(margin.detach())


def least_change(x,g,target):
    gram = (x@x.T)*(g@g.T)
    gram.diagonal().add_(RIDGE*gram.diagonal().mean())
    coeff = torch.linalg.solve(gram,target)
    out = g.T@(coeff[:,None]*x)
    magnitude = float(out.norm())
    if magnitude <= 0 or not torch.isfinite(out).all():
        raise ValueError("No finite causal Q direction")
    return out*min(1., CAP/magnitude)


@torch.inference_mode()
def witness(model,cases,changes):
    results=[]
    with olmo_layer_rope(model):
        for record,alt,old in changes:
            logits = model(torch.tensor([cases[record]["ids"]],device=model.device),use_cache=False,logits_to_keep=1).logits[0,0].float()
            results.append({"id":record,"selected_alt":int(logits.argmax())==alt,
                            "alternate_minus_original_logit":float(logits[alt]-logits[old]),"finite":bool(logits.isfinite().all())})
    return results


def fit():
    freeze()
    p = gate.checked()
    decision = gate.read(gate.GATE)
    verify(gate.PLAN,decision["plan_sha256"])
    verify(gate.RAW/"gate_trajectories.json",decision["trajectory_sha256"])
    if not decision["constructible"] or len(decision["witness_ids"])<gate.MIN_WITNESSES:
        raise ValueError("The archived first-action causal gate did not qualify a weight edit")
    model = gate.load_path.load("code31").requires_grad_(False)
    q = model.model.layers[gate.DEPTH].self_attn.q_proj
    basis = guard_basis(model,q,p["guards"])
    # A regular clone leaves the saved inference-only basis outside autograd's inputs.
    basis = basis.clone()
    cases = {r["row"]["id"]:r for r in p["archive_fit_cases"]}
    selected = set(decision["witness_ids"])
    proposals = [(r["id"],r["first_alternate"],r["first_original"]) for r in decision["rows"] if r["id"] in selected]
    features = [derivative(model,q,cases[k],a,b) for k,a,b in proposals]
    x = torch.stack([a for a,_,_ in features]); g = torch.stack([b for _,b,_ in features])
    x = x - (x@basis.T)@basis
    y = torch.tensor([m for _,_,m in features],device=x.device)
    y = (.2 - y).clamp(.25,1.5)
    anchor = q.weight.detach().clone()
    A = least_change(x,g,y)
    B = least_change(x,g.roll(1,0),y)
    fixed = (anchor.float()+A).bfloat16()
    dose = (fixed.float()-anchor.float()).square().sum(dtype=torch.float64).item()
    other,dose_control,scale,edges = interpolate(anchor.float(),B,dose,gate.DEPTH)
    if abs(dose_control/dose-1)>1e-5:
        raise ValueError("The actual query control does not match the candidate's BF16 dose")
    audit = {"plan_sha256":sha(gate.PLAN),"gate_sha256":sha(gate.GATE),"materialization_sha256":sha(CONFIG),
             "edited_tensor":gate.KEY,"witnesses":{},"guard_rank":len(basis),"vjp":len(proposals),"files":{},
             "physical_dose":{"restore":dose,"uniform":dose_control,"control_scale":scale,"control_jumps":edges}}
    gate.CACHE.mkdir(parents=True,exist_ok=True)
    for role,value in (("code31",anchor),("restore",fixed),("uniform",other)):
        with torch.no_grad():
            q.weight.copy_(value)
        audit["witnesses"][role] = witness(model,cases,proposals)
        if role!="code31":
            dest = gate.CACHE/f"{role}.pt"
            torch.save(value.cpu(),dest)
            audit["files"][role] = sha(dest)
    target_hits = sum(r["selected_alt"] for r in audit["witnesses"]["restore"])
    control_hits = sum(r["selected_alt"] for r in audit["witnesses"]["uniform"])
    audit["constructible"] = target_hits>=2 and target_hits>control_hits and all(r["finite"] for g in audit["witnesses"].values() for r in g)
    write_json(FIT,audit)
    print("actual native witness flips",target_hits,control_hits,"export",audit["constructible"],flush=True)


def export():
    p, result = gate.checked(),gate.read(FIT)
    verify(gate.PLAN,result["plan_sha256"])
    verify(CONFIG,result["materialization_sha256"])
    if not result["constructible"]:
        raise ValueError("True fixed-prefix replay did not qualify the BF16 edit for export")
    source = evaluation.folder("code31")
    catalog = Weights(source)
    with ExitStack() as stack:
        files = {n:stack.enter_context(safe_open(source/n,framework="pt",device="cpu")) for n in catalog.source["weights"]}
        stock = {k:files[n].get_tensor(k) for k,n in catalog.mapping.items()}
        if sum(x.numel() for x in stock.values())!=p["parameters"]:
            raise ValueError("Unexpected original model parameter count")
        for role in ROLES[2:]:
            folder = gate.CACHE/role
            folder.mkdir(exist_ok=True,parents=True)
            for fname in ("config.json","generation_config.json","tokenizer.json","tokenizer_config.json","chat_template.jinja"):
                shutil.copy2(source/fname,folder/fname)
            edit = gate.CACHE/f"{role}.pt"
            verify(edit,result["files"][role])
            content = stock|{gate.KEY:torch.load(edit,weights_only=True,map_location="cpu")}
            out = folder/"model.safetensors"
            save_file(content,out,metadata={"format":"pt"})
            with safe_open(out,framework="pt",device="cpu") as f:
                if any(not torch.equal(f.get_tensor(k).view(torch.int16),v.view(torch.int16)) for k,v in content.items()):
                    raise ValueError("A written tensor differs from the registered stock-plus-Q inventory")
            write_json(gate.REPORT/f"{role}.json",{"plan_sha256":sha(gate.PLAN),"fit_sha256":sha(FIT),"weights_sha256":sha(out),
                       "parameters":p["parameters"],"changed_tensor":gate.KEY,"tensor_count":len(content)})


def run(role):
    p=gate.checked()
    if not gate.read(FIT)["constructible"]:
        raise ValueError("Unqualified materialization")
    with patch.multiple(evaluation,LOCK=gate.PLAN,WORK=gate.RAW,REPORT=gate.REPORT,ART=gate.CACHE,freeze=lambda:p):
        evaluation.run("blind",role,"cuda:5")


def score():
    p=gate.checked()
    with patch.multiple(evaluation,LOCK=gate.PLAN,WORK=gate.RAW,REPORT=gate.REPORT,ART=gate.CACHE,freeze=lambda:p):
        rows={r:evaluation.checked_rows("blind",r) for r in ROLES}
    cohort={r["row"]["id"]:r["row"]["task"] for r in p["blind"]}
    if any(set(x)!=set(cohort) for x in rows.values()):
        raise ValueError("Different independent prompts across roles")
    data={}
    for metric in ("strict","raw"):
        values={task:np.asarray([[int(v[k]["finish"]=="eos" and v[k]["explicit_correct"])
                                  if metric=="strict" and t=="gsm_diag" else v[k]["correct"] for k,t in cohort.items() if t==task]
                                 for v in rows.values()]) for task in ("gsm_diag","mbpp_diag")}
        x,b=bootstrap(values,*p["bootstrap"])
        y,z=x["specialty"],b["specialty"]
        data[metric]={"counts":{k:dict(zip(ROLES,map(int,v.sum(1)),strict=True)) for k,v in values.items()},
                      "macro":dict(zip(ROLES,y.tolist(),strict=True)),"vs_best_teacher":paired(y[2]-y[:2].max(),z[2]-z[:2].max(0)),
                      "vs_control":paired(y[2]-y[3],z[2]-z[3])}
    strict=data["strict"]
    qualified = (strict["vs_best_teacher"]["paired_95_pp"][0]>0 and strict["vs_control"]["estimate_pp"]>0
                 and strict["counts"]["mbpp_diag"]["restore"]>=strict["counts"]["mbpp_diag"]["code31"])
    with (gate.REPORT/"per_item.csv").open("w",newline="") as fh:
        w=csv.writer(fh)
        w.writerow(["id","task",*(f"{r}_{k}" for r in ROLES for k in ("correct","strict","finish"))])
        for k,t in cohort.items():
            w.writerow([k,t,*(z for values in rows.values() for q in [values[k]] for z in (q["correct"],int(q["explicit_correct"] and q["finish"]=="eos") if t=="gsm_diag" else q["correct"],q["finish"]))])
    write_json(gate.REPORT/"scores.json",{"plan_sha256":sha(gate.PLAN),"pairing":data,"qualified":qualified,
        "records":{r:sha(gate.RAW/f"blind_{r}.json") for r in ROLES}})
    print(data,qualified,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","fit","export","blind","score"))
    cli.add_argument("--role",choices=ROLES)
    args=cli.parse_args()
    if args.action=="blind" and args.role:
        run(args.role)
    elif args.action!="blind":
        {"freeze":freeze,"fit":fit,"export":export,"score":score}[args.action]()
    else:
        cli.error("blind requires --role")
