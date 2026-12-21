"""Restore a tight Q/K budget with exact incremental attention-KL scores."""

import argparse
from dataclasses import dataclass
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_qk_readout_budget as original
from scripts.ifeval_run import sha, verify, write_json


core = original.transfer
REPORT = original.REPORT.with_name("physical_compression_transfer_stagewise_qk")
WORK = original.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
ROLES = ("nested_kl_10240", "stagewise_kl_10240")
BUDGET = 10240
ROUNDS = (2560, 2560, 2560, 2560)
SHORTLIST = 6


def freeze():
    if LOCK.exists():
        plan = core.panel.read(LOCK)
        for name,digest in plan["pins"].items():
            verify(Path(name),digest)
        return plan
    upstream = original.freeze()
    previous = original.REPORT / "masks_frozen_before_check.json"
    verify(original.LOCK,core.panel.read(previous)["protocol_sha256"])
    folder = Path(upstream["compact"]["path"])
    hidden = core.panel.read(folder/"config.json")["hidden_size"]
    paths = [Path(__file__),Path(original.__file__),Path(core.__file__),original.LOCK,core.LOCK,
             previous,Path("src/drydistill/query_compact.py"),Path("src/drydistill/olmo_rope.py")]
    plan = upstream | {"pins":{str(f):sha(f) for f in paths},"row_budget":BUDGET,"rounds":ROUNDS,
            "shortlist_per_head":SHORTLIST,"source_ranked_masks":str(previous),
            "compressed_parameters":upstream["compact"]["parameters"]+hidden*BUDGET,
            "design":"Fixed 10,240 recovered Q/K rows in both artifacts. Nested reuses the ranking of the "
                     "old KL masks as a data-matched control. The new rule captures the same six fitting trajectories "
                     "on the same native compressed student. At each stage, shortlist the strongest remaining "
                     "planes by the analytic KL derivative and add the least-cost eligible plane to make exact "
                     "integer recovery feasible. On the shortlist use the exact change in teacher-attention KL "
                     "under the full softmax normalizer. Restore at most one plane per head per stage and update "
                     "the replayed attention logits without a new model forward. Both math and code receive equal "
                     "weights. Preserve the old half-omitted-row limit per layer. Finally refit physical RMS rows. "
                     "The same two disjoint archived histories are check-only. No new samples, teacher inference "
                     "or gradient updates. Old exposed generation and matched prose are diagnostics."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    return plan


@dataclass
class Replay:
    exact: tuple
    inherited: tuple
    probability: torch.Tensor
    logits: torch.Tensor
    scaling: float


@torch.inference_mode()
def capture(model, case, payload, masks):
    n = len(case["input_ids"])
    device = model.device
    indices = torch.tensor(case["query_positions"],device=device)
    allowed = torch.arange(n,device=device)[None,:] <= indices[:,None]
    heads = model.config.num_attention_heads
    width = model.config.hidden_size//heads
    eps = model.config.rms_norm_eps
    layers, hooks = {}, []

    def visit(module,_args,kwargs):
        index = module.layer_idx
        hidden = kwargs["hidden_states"]
        cosine,sine = kwargs["position_embeddings"]
        q,k = (F.linear(hidden,w).float() for w in payload[index][::2])
        q,k = [(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*g).bfloat16()
               for x,g in zip((q,k),payload[index][1::2],strict=True)]
        q,k = (u.reshape(1,n,heads,width).transpose(1,2) for u in (q,k))
        full = apply_rotary_pos_emb(q,k,cosine,sine)
        low = apply_rotary_pos_emb(q*masks[index][0].view(1,heads,1,width),
                                   k*masks[index][1].view(1,heads,1,width),cosine,sine)
        exact, inherited = ((a[0,:,indices].contiguous(),b[0].contiguous()) for a,b in (full,low))
        def logits(pair):
            a,b = pair
            return ((a.float() @ b.float().transpose(1,2))*module.scaling).masked_fill(~allowed,float("-inf"))
        layers[index] = Replay(exact,inherited,logits(exact).softmax(-1),logits(inherited),module.scaling)

    with olmo_layer_rope(model):
        try:
            for layer in model.model.layers:
                hooks.append(layer.self_attn.register_forward_pre_hook(visit,with_kwargs=True))
            model.model(input_ids=torch.tensor(case["input_ids"],device=device)[None,:],use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
    return [layers[i] for i in range(model.config.num_hidden_layers)]


def plane_differences(state, selected):
    def per_plane(pair):
        q,k = pair
        dims = q.shape[-1]
        heads = torch.arange(q.shape[0],device=q.device)[:,None]
        def choose(x):
            v = x.reshape(x.shape[0],x.shape[1],2,dims//2).permute(0,3,1,2)
            return v[heads,selected].float()
        q,k = choose(q),choose(k)
        return q @ k.transpose(-1,-2)
    return state.scaling*(per_plane(state.exact)-per_plane(state.inherited))


def exact_gains(state, selected):
    delta = plane_differences(state,selected)
    base = state.logits.log_softmax(-1)
    change = (base[:,None]+delta).logsumexp(-1) - (state.probability[:,None]*delta).sum(-1)
    return -change.mean(-1)/state.logits.shape[0]


def first_order(state):
    gradient = state.logits.softmax(-1)-state.probability
    q,k = [tuple(a.float() for a in pair) for pair in (state.exact,state.inherited)]
    reduction = original.direction_gain(gradient, q, k)
    return reduction*state.scaling/(state.logits.shape[0]*state.logits.shape[1])


def robust(a):
    return (a.mean(0)+a.min(0))*0.5


def group_cost(masks, heads):
    return np.stack([sum((~m).view(heads,2,-1).sum(1) for m in layer).cpu().numpy() for layer in masks])


def nest(plan):
    ordered = core.panel.read(Path(plan["source_ranked_masks"]))["roles"]["kl_budget"]
    remaining = plan["row_budget"]
    selected = []
    for group in ordered:
        if group["rows"] <= remaining:
            selected.append(group)
            remaining -= group["rows"]
            if remaining == 0:
                return selected
    raise ValueError("The original ordered masks cannot provide the exact nested budget")


def score_stage(states, cases, remaining, head_count):
    def by_domain(metrics):
        return torch.stack([torch.stack([m for m,r in zip(metrics,cases,strict=True) if r["domain"]==d]).mean(0)
                            for d in core.DOMAINS]).cpu().numpy()

    choices = []
    for layer_id,layer in enumerate(states):
        prices = remaining[layer_id]
        local = by_domain([first_order(s) for s in layer])
        worth = np.where(prices>0,robust(local)/np.maximum(prices,1),-np.inf)
        shortlist = np.argsort(-worth,axis=-1,kind="stable")[:,:SHORTLIST]
        cheapest = np.where(prices>0,prices,5)
        min_price = cheapest.min(-1,keepdims=True)
        last = np.argmax(np.where(cheapest==min_price,worth,-np.inf),axis=1)
        shortlist = np.column_stack((shortlist,last))
        selected = torch.tensor(shortlist,device=layer[0].logits.device)
        exact = by_domain([exact_gains(s,selected) for s in layer])
        for h in range(head_count):
            for j,p in enumerate(shortlist[h]):
                price = prices[h,p]
                if price > 0:
                    score = float(robust(exact[:,h,j])/price)
                    choices.append({"layer":layer_id,"head":h,"plane":int(p),"rows":int(price),
                                    "priority":score,"exact_domain_gain":exact[:,h,j].tolist()})
    return sorted(choices,key=lambda x:(-x["priority"],x["layer"],x["head"],x["plane"]))


def accept_stage(ordered, limits, target):
    keep, buckets = [], set()
    available = limits.copy()
    for item in ordered:
        layer,head,cost = item["layer"],item["head"],item["rows"]
        if (layer,head) in buckets or cost>target or cost>available[layer]:
            continue
        keep.append(item)
        buckets.add((layer,head))
        target -= cost
        available[layer] -= cost
        if target==0:
            return keep
    # A last-row remainder can sometimes be supplied by an alternate atom in a used head.
    for i, item in enumerate(keep):
        layer,head,cost = item["layer"],item["head"],item["rows"]
        if target > available[layer]:
            continue
        for candidate in ordered:
            if (candidate["layer"],candidate["head"],candidate["rows"]) == (layer,head,cost+target):
                keep[i] = candidate
                return keep
    raise ValueError(f"Stage could not fill the exact remaining {target} rows")


def replay_update(layer, groups, heads):
    if not groups:
        return
    device = layer[0].logits.device
    indices = torch.tensor([x["head"] for x in groups],device=device)
    chosen = torch.zeros((heads,1),device=device,dtype=torch.long)
    chosen[indices,0] = torch.tensor([x["plane"] for x in groups],device=device)
    for state in layer:
        delta = plane_differences(state,chosen)[:,0]
        state.logits[indices] += delta[indices]


@torch.inference_mode()
def choose(model, plan, payload, inherited):
    heads = model.config.num_attention_heads
    fit = [r for r in plan["histories"] if r["role"]=="fit"]
    check = [r for r in plan["histories"] if r["role"]=="check"]
    prior = nest(plan)
    measured = []
    for case in fit:
        measured.append(capture(model,case,payload,inherited))
        print("captured actual compressed hidden states",case["id"],len(case["input_ids"]),flush=True)
    states = list(zip(*measured,strict=True))
    costs = group_cost(inherited,heads)
    remaining = costs.copy()
    limits = costs.sum((1,2))//2
    selected, stages = [], []
    for stage_size in plan["rounds"]:
        choices = score_stage(states,fit,remaining,heads)
        chosen = accept_stage(choices,limits,stage_size)
        stage = {"rows":sum(r["rows"] for r in chosen),"planes":len(chosen),
                 "per_domain_summed_exact_gain":np.stack([r["exact_domain_gain"] for r in chosen]).sum(0).tolist()}
        for i,layer in enumerate(states):
            replay_update(layer,[r for r in chosen if r["layer"]==i],heads)
        for r in chosen:
            remaining[r["layer"],r["head"],r["plane"]] = 0
            limits[r["layer"]] -= r["rows"]
        selected.extend(chosen)
        stages.append(stage)
        print("exact softmax increment",len(stages),stage,flush=True)
    choices = dict(zip(ROLES,(prior,selected),strict=True))
    write_json(REPORT/"masks_frozen_before_check.json",{
        "protocol_sha256":sha(LOCK),"roles":choices,"stages":stages,
        "per_layer_costs":{r:[sum(x["rows"] for x in ys if x["layer"]==i) for i in range(len(inherited))]
                           for r,ys in choices.items()},
    })
    alternatives = {r:original.restored_masks(inherited,rows,heads) for r,rows in choices.items()}
    for role,masks in alternatives.items():
        recovered = sum(int((v&~u).count_nonzero()) for pair,m in zip(inherited,masks,strict=True)
                        for u,v in zip(pair,m,strict=True))
        if recovered!=plan["row_budget"]:
            raise ValueError(f"{role} recovered {recovered} rows")
    del states, measured
    results = {r["id"]:{"domain":r["domain"],"metrics":original.replay(model,r,payload,inherited,alternatives)}
               for r in check}
    write_json(REPORT/"probe_check.json",{"protocol_sha256":sha(LOCK),
               "masks_sha256":sha(REPORT/"masks_frozen_before_check.json"),"histories":results})
    return alternatives,sum(len(r["input_ids"]) for r in plan["histories"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("build","evaluate","freeze"))
    cli.add_argument("--gpu",type=int,default=0)
    cli.add_argument("--role",choices=ROLES)
    args=cli.parse_args()
    p=freeze()
    print("Frozen stagewise Q/K budget",sha(LOCK),p["compressed_parameters"],flush=True)
    if args.operation!="freeze":
        with (core.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            dev=torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(dev)
            torch.set_float32_matmul_precision("highest")
            if args.operation=="build":
                with patch.multiple(original,REPORT=REPORT,WORK=WORK,LOCK=LOCK,ROLES=ROLES,frozen_scores=choose):
                    original.build(p,dev)
            else:
                with patch.multiple(core,REPORT=REPORT,WORK=WORK,LOCK=LOCK):
                    core.evaluate(p,args.role,dev)
