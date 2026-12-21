"""Select recovered rotary planes by their effect on the native attention readout."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights
from scripts import olmo3_compress_fused_teacher as transfer
from scripts.ifeval_run import sha, verify, write_json


REPORT = transfer.REPORT.with_name("physical_compression_transfer_readout_budget")
WORK = transfer.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
ARCHIVE = transfer.panel.REPORT / "native_attention_code_null" / "protocol.json"
ROLES = ("readout_budget", "kl_budget")
METHOD = ("readout", "kl")
ROW_BUDGET = 20480
QUERIES = 28


def freeze():
    if LOCK.exists():
        plan = transfer.panel.read(LOCK)
        for name,digest in plan["pins"].items():
            verify(Path(name),digest)
        return plan
    original = transfer.freeze()
    receipt = transfer.REPORT / "transferred_support.json"
    compact = transfer.panel.read(receipt)
    verify(transfer.LOCK,compact["protocol_sha256"])
    archive = transfer.panel.read(ARCHIVE)
    histories = []
    for domain in transfer.DOMAINS:
        cohort = sorted((r for r in archive["histories"] if r["domain"]==domain), key=lambda r:r["id"])
        if len(cohort) != 4:
            raise ValueError("Expected exactly four fixed historical trajectories per domain")
        for i,row in enumerate(cohort):
            ids = row["input_ids"]+row["teacher_tokens"]
            prompt = len(row["input_ids"])
            positions = np.linspace(max(prompt-1,16), len(ids)-1, QUERIES, dtype=int).tolist()
            histories.append({"id":row["id"],"domain":domain,"input_ids":ids,
                              "prompt_tokens":prompt,"query_positions":sorted(set(positions)),
                              "role":"fit" if i < 3 else "check"})
    cfg = transfer.panel.read(Path(compact["path"])/"config.json")
    expected = compact["parameters"]+cfg["hidden_size"]*ROW_BUDGET
    paths = [Path(__file__),Path(transfer.__file__),transfer.LOCK,receipt,ARCHIVE,
             Path("src/drydistill/query_compact.py"),Path("src/drydistill/olmo_rope.py"),
             Path(compact["path"])/"config.json"]
    plan = {"pins":{str(p):sha(p) for p in paths},"compact":compact,"dense":original["fused"],
            "dense_parameters":original["uncompressed_parameters"],"compressed_parameters":expected,
            "histories":histories,"row_budget":ROW_BUDGET,"selection_seed":61220,
            "scoring":"At the actual inherited compact hidden states, replay exact dense Q/K with full RMS "
                      "denominator and original RoPE. Approximate the improvement of restoring one complete rotary "
                      "plane with the first-order change in attention-output reconstruction through native V/O. "
                      "Compare with the first-order change in KL of attention probabilities on these same states. "
                      "Normalize by per-document dense output energy or number of head-query pairs respectively; "
                      "give math and code equal weight using half of their mean and half of their minimum. "
                      "The same costed whole-plane allocator restores exactly the fixed global row budget, capped "
                      "at half the omitted rows in any layer. Score only six fit histories to select both masks. "
                      "Two historical held trajectories measure nonlinear exact softmax effects at the same states "
                      "and are not used for selection. Refit native RMS tail weights and physically export both "
                      "equal-parameter models. No new teacher inference, gradient optimization, or new holdout use."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    return plan


def layer_payload(readers, cfg, device):
    original = []
    masks = []
    for i in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{i}.self_attn"
        keys = [f"{prefix}.{s}_{q}.weight" for s in ("q","k") for q in ("proj","norm")]
        original.append(tuple(readers[k].get_tensor(k).to(device) for k in keys))
        layer_mask = []
        for s in ("q","k"):
            shape = cfg[PROJECTION_CONFIGS[s]][i]
            active = torch.zeros(cfg["hidden_size"],dtype=torch.bool,device=device)
            active[shape["keep"]] = True
            layer_mask.append(active)
        masks.append(layer_mask)
    return original,masks


def output_vector(probability, value, weight):
    part = (probability @ value).transpose(0,1).contiguous()
    return F.linear(part.reshape(part.shape[0],-1),weight)


def direction_gain(gradient, dense, active):
    q,k = dense
    a,b = active
    g_dense = ((gradient @ k)*q).sum(dim=1)
    g_active = ((gradient @ b)*a).sum(dim=1)
    a,b = (g_dense-g_active).chunk(2,dim=-1)
    return -(a+b)


def readout_derivative(probability, reference, value, weight):
    error = output_vector(probability-reference,value,weight)
    head_grad = F.linear(error,weight.T).view(error.shape[0],value.shape[0],value.shape[-1]).transpose(0,1)
    inner = head_grad @ value.transpose(1,2)
    return probability*(inner-(probability*inner).sum(-1,keepdim=True))


@torch.inference_mode()
def replay(model, row, weights, inherited, proposals=None):
    device = model.device
    config = model.config
    count = len(row["input_ids"])
    positions = torch.tensor(row["query_positions"],device=device)
    matrix = torch.arange(count,device=device)
    allowed = matrix[None,:] <= positions[:,None]
    heads = config.num_attention_heads
    width = config.hidden_size // heads
    order = {}
    handles = []

    def capture(module, _args, kwargs):
        index = module.layer_idx
        hidden = kwargs["hidden_states"]
        cosine,sine = kwargs["position_embeddings"]
        payload = weights[index]
        q,k = (F.linear(hidden,w).float() for w in payload[::2])
        q,k = [(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+config.rms_norm_eps)*g).bfloat16()
               for x,g in zip((q,k),payload[1::2],strict=True)]
        unrotated = tuple(x.reshape(1,count,heads,width).transpose(1,2) for x in (q,k))

        def rotate(active=None):
            coords = unrotated if active is None else tuple(
                x*m.view(1,heads,1,width) for x,m in zip(unrotated,active,strict=True))
            a,b = apply_rotary_pos_emb(*coords,cosine,sine)
            return a[0,:,positions].float(),b[0].float()

        def probabilities(pair):
            query,key = pair
            logits = (query @ key.transpose(1,2))*module.scaling
            return logits.masked_fill(~allowed[None,:,:],float("-inf")).softmax(-1)

        full,compact = rotate(),rotate(inherited[index])
        target,baseline = probabilities(full),probabilities(compact)
        value = module.v_proj(hidden).view(count,heads,width).transpose(0,1).float()
        weight = module.o_proj.weight.float()
        expected = output_vector(target,value,weight)
        scale = expected.square().sum().clamp_min(1e-6)
        if proposals is None:
            grad = readout_derivative(baseline,target,value,weight)/scale
            order[index] = tuple((direction_gain(g,full,compact)*module.scaling).cpu() for g in
                                 (grad,(baseline-target)/(heads*len(positions))))
        else:
            def metrics(prob):
                loss = (output_vector(prob,value,weight)-expected).square().sum()/scale
                safe = prob.clamp_min(1e-30)
                kl = (target*(target.clamp_min(1e-30).log()-safe.log())).sum(-1).mean()
                return float(loss),float(kl)
            order[index] = {"initial":metrics(baseline)}
            for role,chosen in proposals.items():
                order[index][role] = metrics(probabilities(rotate(chosen[index])))

    with olmo_layer_rope(model):
        try:
            for layer in model.model.layers:
                handles.append(layer.self_attn.register_forward_pre_hook(capture,with_kwargs=True))
            model.model(input_ids=torch.tensor(row["input_ids"],device=device)[None,:],use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
    if set(order) != set(range(config.num_hidden_layers)):
        raise ValueError("Missing native layer captures")
    return [order[i] for i in range(config.num_hidden_layers)]


def select(by_domain, cost, budget):
    combined = 0.5*by_domain.mean(0) + 0.5*by_domain.min(0)
    locations = np.argwhere(cost>0)
    candidates = [(float(combined[i,h,p]/cost[i,h,p]), int(i),int(h),int(p)) for i,h,p in locations]
    limit = cost.sum((1,2))//2
    consumed = np.zeros(len(limit),dtype=int)
    choices = []
    for value,layer,head,plane in sorted(candidates,key=lambda r:(-r[0],*r[1:])):
        price = int(cost[layer,head,plane])
        if price > budget or consumed[layer]+price > limit[layer]:
            continue
        budget -= price
        consumed[layer] += price
        choices.append({"layer":layer,"head":head,"plane":plane,"rows":price,"priority":value,
                        "domain_score":by_domain[:,layer,head,plane].tolist()})
        if not budget:
            return choices
    raise ValueError(f"Physical whole-plane budget not filled exactly: {budget} rows missing")


def restored_masks(inherited,choices,nheads):
    new = [[x.clone() for x in layer] for layer in inherited]
    width = inherited[0][0].numel()//nheads
    for row in choices:
        idx = width*row["head"] + row["plane"]
        for active in new[row["layer"]]:
            active[[idx,idx+width//2]] = True
    return new


def frozen_scores(model, plan, payload, inherited):
    cfg = model.config
    heads = cfg.num_attention_heads
    dim = cfg.hidden_size//heads
    cost = np.stack([sum((~m).reshape(heads,2,dim//2).sum(1) for m in pair).cpu().numpy()
                     for pair in inherited])
    train = {}
    fitting = [r for r in plan["histories"] if r["role"]=="fit"]
    validation = [r for r in plan["histories"] if r["role"]=="check"]
    for case in fitting:
        value = replay(model,case,payload,inherited)
        train[case["id"]] = np.stack([torch.stack(layer).numpy() for layer in value])
        print("native fit replay",case["domain"],case["id"],len(case["input_ids"]),flush=True)
    domain_values = np.stack([np.stack([train[r["id"]] for r in fitting if r["domain"]==d]).mean(0)
                              for d in transfer.DOMAINS])
    chosen = {role:select(domain_values[:,:,j],cost,plan["row_budget"]) for j,role in enumerate(ROLES)}
    choices = {"protocol_sha256":sha(LOCK),"roles":chosen,
               "per_layer_costs":{role:[sum(r["rows"] for r in choices if r["layer"]==i) for i in range(len(inherited))]
                                  for role,choices in chosen.items()},
               "number_fit_input_tokens":sum(len(r["input_ids"]) for r in fitting)}
    write_json(REPORT/"masks_frozen_before_check.json",choices)
    alternatives = {role:restored_masks(inherited,items,heads) for role,items in chosen.items()}
    for role,masks in alternatives.items():
        size = sum(int((v&~u).count_nonzero()) for pair,m in zip(inherited,masks,strict=True)
                   for u,v in zip(pair,m,strict=True))
        if size != plan["row_budget"]:
            raise ValueError(f"Unexpected restored rows for {role}: {size}")
    check = {r["id"]:{"domain":r["domain"],"metrics":replay(model,r,payload,inherited,alternatives)}
             for r in validation}
    write_json(REPORT/"probe_check.json",{"protocol_sha256":sha(LOCK),"masks_sha256":sha(REPORT/"masks_frozen_before_check.json"),
               "number_check_input_tokens":sum(len(r["input_ids"]) for r in validation),"histories":check})
    return alternatives, sum(len(r["input_ids"]) for r in plan["histories"])


@torch.inference_mode()
def build(plan, device):
    if any((REPORT/f"{r}.json").exists() for r in ROLES):
        raise FileExistsError("Physical replay already present")
    since = monotonic()
    compact = Path(plan["compact"]["path"])
    dense = Path(plan["dense"]["path"])
    for name,digest in plan["compact"]["files"].items():
        verify(compact/name,digest)
    cfg = transfer.panel.read(compact/"config.json")
    with ExitStack() as stack:
        r = transfer.readers(stack,dense,plan["dense"]["shards"])
        payload,inherited = layer_payload(r,cfg,device)
    model = transfer.load_paired_parent_vocab(compact,device)
    alternatives,token_count = frozen_scores(model,plan,payload,inherited)
    del model
    common = load_file(compact/"model.safetensors")
    aux = [load_file(compact/n) for n in transfer.AUX]
    for role,masks in alternatives.items():
        spec = transfer.panel.read(compact/"config.json")
        mapping = transfer.panel.read(compact/"mapping.json")
        new = dict(common)
        changes = []
        for layer,(wq,gq,wk,gk) in enumerate(payload):
            for j,(side,w,g) in enumerate(zip(("q","k"),(wq,wk),(gq,gk),strict=True)):
                kept = masks[layer][j]
                if torch.equal(kept,inherited[layer][j]):
                    continue
                before = spec[PROJECTION_CONFIGS[side]][layer]
                weight,gain,coords = query_weights(w,g,~kept,before["rank"],
                                                   plan["selection_seed"]+2*layer+j,before["diagonal"])
                prefix = f"model.layers.{layer}.self_attn.{side}"
                a,b = f"{prefix}_proj.weight",f"{prefix}_norm.weight"
                new[a],new[b] = weight.cpu(),gain.cpu()
                spec[PROJECTION_CONFIGS[side]][layer] = before | {"keep":coords.tolist()}
                changes += [a,b]
        expected = plan["compressed_parameters"]
        mapping["parameters"] = sum(w.numel() for w in new.values())
        mapping["effective_parameters"] = expected
        metadata = {"new_text_tokens":0,"calibration_archived_tokens":token_count,"model_forwards":8,
                    "changed_tensors":changes,"selection_statistic":role,"fit_seconds_before_export":monotonic()-since,
                    "selected_masks_sha256":sha(REPORT/"masks_frozen_before_check.json"),
                    "same_state_check_sha256":sha(REPORT/"probe_check.json")}
        with patch.multiple(transfer,REPORT=REPORT,WORK=WORK,LOCK=LOCK):
            transfer.record_package(role,new,aux,spec,mapping,dense,metadata,plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("freeze","build","evaluate"))
    parser.add_argument("--role",choices=ROLES)
    parser.add_argument("--gpu",type=int,default=0)
    args = parser.parse_args()
    p = freeze()
    print("Locked rotary-plane readout calibration",sha(LOCK),p["compressed_parameters"],flush=True)
    if args.operation != "freeze":
        with (transfer.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            if args.operation == "build":
                build(p,gpu)
            else:
                if args.role is None:
                    parser.error("Specify an evaluation role")
                with patch.multiple(transfer,REPORT=REPORT,WORK=WORK,LOCK=LOCK):
                    transfer.evaluate(p,args.role,gpu)
