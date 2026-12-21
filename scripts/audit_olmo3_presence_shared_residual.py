"""Replay two teacher actions through a bounded native residual and same-dose controls."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from scripts import audit_olmo3_presence_local_teacher_actions as local
from scripts import audit_olmo3_presence_upstream_causal as upstream
from scripts import eval_olmo3_presence_teacher_frontier as source
from scripts.ifeval_run import sha, verify, write_json


prior,graft = source.prior,source.graft
REPORT,WORK = upstream.REPORT,upstream.WORK
LOCK,OUT = (REPORT/f"{name}.json" for name in ("shared_residual_protocol","shared_residual_outcome"))
TARGET_MARGIN, MAX_RELATIVE, MAX_ROUNDS = 0.125,0.15,5


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    alternate = prior.pinned(local.OUT)
    verify(Path(alternate["raw"]),alternate["raw_sha256"])
    second = prior.READ(alternate["raw"])["paths"]
    local_plan = prior.pinned(local.LOCK)
    first = upstream.freeze()
    examples = {}
    for p in first["profiles"]:
        baseline = p["baseline"]
        n = p["actions"][0]["offset"]
        examples.setdefault(p["id"],[]).append({
            "shape":p["shape"],"step":n,"target":p["actions"][0]["target"],"foil":7524,
            "group":p["batch_cases"],"baseline":baseline,"lane":p["batch_ids"].index(p["id"]),
            "prefixes":[r["tokens"][:n] for r in ([first["b4_baselines"][key] for key in p["batch_ids"]]
                                                   if p["shape"]==4 else [baseline])]})
    for p in second:
        item = next(r for r in local_plan["candidates"] if r["id"]==p["id"] and
                    r["offset"]==len(p["prefix"]) and r["target"]==p["actions"][0]["target"])
        n = len(p["prefix"])
        baseline = item[f"b{p['shape']}"]
        records = [r["baseline"] for r in item["b4_group"]] if p["shape"]==4 else [baseline]
        examples.setdefault(p["id"],[]).append({
            "shape":p["shape"],"step":n,"target":p["actions"][0]["target"],"foil":p["foil_actions"][0]["target"],
            "group":p["batch_cases"],"baseline":baseline,"lane":p["batch_ids"].index(p["id"]),
            "prefixes":[r["tokens"][:n] for r in records]})
    if len(examples)!=2 or any(sorted(row["shape"] for row in profiles)!=[1,4] for profiles in examples.values()):
        raise ValueError("The matched residual study needs two genuinely distinct strict dual-shape releases")
    dependencies = (Path(__file__),Path(upstream.__file__),Path(local.__file__),local.OUT,local.LOCK,upstream.LOCK,
                    source.LOCK,source.RELEASE,graft.MODEL)
    record = {"pins":{str(path):sha(path) for path in dependencies},"examples":examples,"gpu":4,"fixed_layer":31,
              "target_margin":TARGET_MARGIN,"shared_norm_cap_relative":MAX_RELATIVE,"rounds":MAX_ROUNDS,
              "scramble_seed":11217554,
              "scope":"Separate positive-control construction. Use only already verified teacher next actions on two "
                      "training tasks. Compute the minimum shared residual displacement in the student's last FFN "
                      "branch using student norm/readout geometry and full-vocabulary active competitor feedback. "
                      "Bound it to 15 percent of the smaller native branch norm across true B1/B4. Hold the exact same "
                      "tensor perturbation in both shapes; no token forcing, head changes or model weight changes. "
                      "Compare reversed, permuted and native strongest-foil-targeted residual directions at the "
                      "same L2 dose, then unrestricted native generation. Teacher supplies the observed decision "
                      "and not the residual direction. No novel prospective cases scored."}
    write_json(LOCK,record)
    return record


def native_state(net,tok,plan,profile,patch_vector=None,full=False):
    step,lane = profile["step"],profile["lane"]
    anchors = dict(enumerate(profile["prefixes"]))
    return upstream.run_branch(net,tok,plan,profile["group"],lane,step,[31],
                               {} if patch_vector is None else {31:patch_vector},None if full else anchors,full=full)


def margin(scores,target):
    other = scores.clone()
    other[target] = -torch.inf
    rival = int(other.argmax())
    return float(scores[target]-scores[rival]),rival


def gradient(net,residual,target,rival):
    vector = (net.lm_head.weight[target].float()-net.lm_head.weight[rival].float())*net.model.norm.weight.float()
    inv = torch.rsqrt(residual.square().mean()+net.model.norm.variance_epsilon)
    return vector*inv-residual*(torch.dot(vector,residual)/residual.numel())*inv.pow(3)


def minimum_norm(A,y):
    gram = A@A.T
    gram.flat[::len(gram)+1] += 1e-9
    result = minimize(lambda z:(0.5*z@gram@z-y@z,gram@z-y), np.zeros(len(y)),jac=True,
                      bounds=[(0,None)]*len(y),method="L-BFGS-B",
                      options={"maxiter":1000,"ftol":1e-14,"gtol":1e-8})
    delta = result.x@A
    return delta,float(np.max(np.maximum(y-A@delta,0.0)))


def shared_fit(net,tok,plan,registered,baselines,target):
    active = {}
    for shape,profile in registered.items():
        before = baselines[shape]
        competitors = [k for k in torch.topk(before.head,9).indices.tolist() if k!=target][:8]
        for rival in competitors:
            grad = gradient(net,before.residual,target,rival).double().cpu().numpy()
            floor = TARGET_MARGIN+float(before.head[rival]-before.head[target])
            active[(shape,rival)] = [grad,floor]
    limit = MAX_RELATIVE*min(float(state.vectors[31].norm()) for state in baselines.values())
    records = []
    for number in range(MAX_ROUNDS):
        delta, residual = minimum_norm(np.stack([v[0] for v in active.values()]),np.array([v[1] for v in active.values()]))
        magnitude = float(np.linalg.norm(delta))
        if residual>0.001 or magnitude>limit:
            return None,records+[{"round":number,"bounded":False,"estimated_norm":magnitude,
                                  "norm_cap":limit,"solve_residual":residual}]
        change = torch.tensor(delta,dtype=torch.float32,device=net.device)
        states = {shape:native_state(net,tok,plan,profile,change)[0] for shape,profile in registered.items()}
        values = {shape:margin(w.head,target) for shape,w in states.items()}
        records.append({"round":number,"bounded":True,"estimated_norm":magnitude,"norm_cap":limit,"active":len(active),
                        "scores":{shape:upstream.top(w.head,target)|{"margin_vs_rival":values[shape][0],
                                   "rival":values[shape][1],"realized":w.realized[31]} for shape,w in states.items()}})
        if all(m>=TARGET_MARGIN for m,_ in values.values()):
            return change,records
        for shape,(value,rival) in values.items():
            if value>=TARGET_MARGIN:
                continue
            before = baselines[shape]
            grad = gradient(net,before.residual,target,rival).double().cpu().numpy()
            old_floor = active.get((shape,rival),(None,float("-inf")))[1]
            active[(shape,rival)] = [grad,max(old_floor+0.015625,float(grad@delta)+TARGET_MARGIN-value+0.03125)]
    return None,records


@torch.inference_mode()
def run():
    config = freeze()
    if OUT.exists():
        receipt = prior.pinned(OUT)
        verify(Path(receipt["raw"]),receipt["raw_sha256"])
        return receipt
    plan = source.freeze()
    records = []
    with prior.gpu_lease(config["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        for key,profiles in config["examples"].items():
            registered = {r["shape"]:r for r in profiles}
            baseline = {shape:native_state(net,tok,plan,profile)[0] for shape,profile in registered.items()}
            target,foil = profiles[0]["target"],profiles[0]["foil"]
            delta,solver = shared_fit(net,tok,plan,registered,baseline,target)
            record = {"id":key,"teacher_token":target,"foil_token":foil,"solver":solver,"releases":[]}
            print(key,"teacher token residual",solver,flush=True)
            if delta is not None:
                foil_vector,foil_solver = shared_fit(net,tok,plan,registered,baseline,foil)
                record["foil_solver"] = foil_solver
                generator = torch.Generator().manual_seed(config["scramble_seed"])
                permutation = torch.randperm(delta.numel(),generator=generator).to(device)
                controls = {"teacher_action_residual":delta,"opposite":-delta,"permuted":delta[permutation]}
                if foil_vector is not None and float(foil_vector.norm())>0:
                    controls["strongest_foil_residual"] = foil_vector*(delta.norm()/foil_vector.norm())
                for name,vector in controls.items():
                    for shape,profile in registered.items():
                        watch,row = native_state(net,tok,plan,profile,vector,full=True)
                        n,lane = profile["step"],profile["lane"]
                        tokens = source.words(row)
                        matched = tokens[:n]==profile["prefixes"][lane]
                        release = {"role":name,"shape":shape,"prefix_exact":matched,"strict":matched and row["strict"],
                                   "natural_eos":row["terminal"],"tokens":tokens,"score":row["score"],
                                   "l2":float(vector.norm()),"realized_l2":watch.realized[31],
                                   "relative":watch.realized[31]/float(baseline[shape].vectors[31].norm()),
                                   "target":upstream.top(watch.head,target),"foil":upstream.top(watch.head,foil)}
                        record["releases"].append(release)
                        print("released activation",key,name,shape,release["strict"],matched,len(tokens),
                              release["relative"],release["target"]["argmax"],flush=True)
            records.append(record)
            raw = WORK/"shared_residual.raw.json"
            source.scoring.source.fixed.reserved.write_private(raw,{"records":records})
            measured = {r["id"]:[x["shape"] for x in r["releases"] if x["role"]=="teacher_action_residual" and x["strict"]]
                        for r in records}
            write_json(OUT,{"pins":{str(LOCK):sha(LOCK)},"raw":str(raw),"raw_sha256":sha(raw),"strict_shapes":measured})
    return prior.pinned(OUT)


if __name__=="__main__":
    run()
