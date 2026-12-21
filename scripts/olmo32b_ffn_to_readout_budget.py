"""Keep the qualified output head and pay for it with low-risk physical FFN channels."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import gc
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import olmo32b_rare_output_joint_complement as joint
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn


base, shared, first, anchors = joint.base, joint.shared, joint.first, joint.anchors
REPORT = anchors.REPORT / "ffn_to_rank1515_budget_exchange"
OUT = anchors.OUT / "ffn_to_rank1515_budget_exchange"
ROLE = "ffn_compensated_rank1515"
PARENT = joint.OUT / joint.ROLES[0]
PARENT_REPORT = joint.REPORT / joint.ROLES[0]
UNIFORM_REPORT = anchors.REPORT / "conditional_basis_1024" / "common_pca"
WIDTH, BLOCK, PACKETS, MAX_PACKETS, DONORS, SAMPLE_STRIDE = 5120, 16, 28, 2, 96, 64
RIDGE = .001
TARGET = 30_802_189_568


def freeze(devices):
    shape = base.read(PARENT / "overlay.json")
    source = base.read(PARENT / first.accepted.MANIFEST)
    eligible = base.read(PARENT_REPORT/"original_utility/quality_gate_decisions.json")[joint.ROLES[0]]
    original = base.read(joint.REPORT/"protocol.json")
    other = base.read(UNIFORM_REPORT/"admission.json")
    if (eligible["qualification"]!="pass" or original["rank"]!=1515 or
            source["physical_parameters"]-3*WIDTH*BLOCK*PACKETS!=TARGET or
            not TARGET<30_802_534_656 or other["admitted"] or len(shape["ffn_widths"])!=64 or
            any(w%BLOCK for w in shape["ffn_widths"])):
        raise ValueError("The qualified head, frontier budget, body shape or stored comparator changed")
    refs = {Path(__file__),Path(anchors.__file__),Path(first.__file__),Path(joint.__file__),
            PARENT/first.accepted.MANIFEST,PARENT/"overlay.json",PARENT/first.INDEX,PARENT/"tokenizer.json",
            PARENT_REPORT/"original_utility/quality_gate_decisions.json",joint.REPORT/"protocol.json",
            UNIFORM_REPORT/"admission.json",shared.REPORT/"protocol.json",
            first.accepted.GLOBAL/"protocol.json",first.accepted.GLOBAL/"teacher/fresh_c4.jsonl",
            *(UNIFORM_REPORT/"development"/f"{task}.jsonl" for task in shared.TASKS),UNIFORM_REPORT/"fresh_c4.jsonl"}
    plan = {"devices":list(map(str,devices)),"fit":original["fit"],"check":original["check"],
            "body_parameters_before":source["physical_parameters"],"parameters":TARGET,"ffn_packets":PACKETS,
            "packet_channels":BLOCK,"max_packets_per_layer":MAX_PACKETS,"rank":1515,"donors":DONORS,
            "stride":SAMPLE_STRIDE,"ridge":RIDGE,"role":ROLE,"head_and_input_fixed":True,
            "score": "Native FFN postnorm diagonal proxy, max across the two FIT domains: E[h_j²/rms(y)²] "
                     "times squared norm of the gain-weighted down column. Choose nonoverlapping packets of 16 "
                     "from each sorted layer, rank all packets globally, at most two per layer.",
            "fold": "Choose 96 retained donors using maximum absolute uncentered activation correlation to removed "
                    "rows in old FIT every 64th position. Fit equal-domain ridge on full native FIT activations "
                    "weighted by inverse down-output RMS. Apply one BF16 rounding to the retained down columns. "
                    "Use the fold on a layer only if its actual rounded local postnorm perturbation improves over "
                    "direct physical removal in both independent training CHECK domains.",
            "admission": "Only the frozen compensated physical candidate is scored. Require existing three development "
                         "upper bounds, native greedy parity, then all original independent text and formal general gates. "
                         "Do not use any scored text in mask, fold, safety guard or hyperparameter construction.",
            "source_sha256":{str(p):shared.sha256(p) for p in sorted(refs)}}
    mark = REPORT/"protocol.json"
    if mark.exists():
        if base.read(mark)!=plan:
            raise ValueError("The sealed structural plan changed")
    else:
        shared.save(mark,plan)
    return plan


def observe(model, domains, layers, callback):
    for domain, rows in domains.items():
        with ExitStack() as scope:
            for i in layers:
                layer = model.model.layers[i]
                def hook(_module, args, output, i=i, layer=layer):
                    h = args[0].reshape(-1,args[0].shape[-1])
                    y = output.reshape(-1,output.shape[-1])
                    r2 = y.float().square().mean(-1,keepdim=True)+layer.post_feedforward_layernorm.variance_epsilon
                    callback(domain,i,h,y,r2)
                scope.callback(layer.mlp.down_proj.register_forward_hook(hook).remove)
            first.capture(model,{domain:rows})


def choose(model, plan):
    sums, counts, sketches = {}, defaultdict(int), defaultdict(list)
    def record(domain,i,h,y,r2):
        key = (domain,i)
        current = (h.float().square()/r2).sum(0)
        sums[key] = current if key not in sums else sums[key]+current
        counts[key] += len(h)
        sketches[key].append((h[::SAMPLE_STRIDE].float()*r2[::SAMPLE_STRIDE].rsqrt()).to("cpu",torch.bfloat16))

    observe(model,plan["fit"],range(64),record)
    packets = []
    for i, layer in enumerate(model.model.layers):
        down = layer.mlp.down_proj.weight
        gain = layer.post_feedforward_layernorm.weight.float()
        column_energy = (down.float()*gain[:,None]).square().sum(0)
        risk = torch.stack([sums[domain,i]/counts[domain,i] for domain in plan["fit"]]).amax(0)*column_energy
        order = risk.argsort(stable=True)[:BLOCK*MAX_PACKETS]
        for group in order.split(BLOCK):
            packets.append((float(risk[group].sum()),i,group.cpu()))
    selected = defaultdict(list)
    for score,i,ids in sorted(packets,key=lambda x:(x[0],x[1]))[:PACKETS]:
        selected[i].append((score,ids))
    resources = {}
    for i, groups in selected.items():
        drop = torch.cat([x[1] for x in groups]).sort().values
        rows = []
        for domain in plan["fit"]:
            domain_values = torch.cat(sketches[domain,i]).float()
            rows.append(domain_values / len(domain_values)**.5)
        sketch = torch.cat(rows)
        norms = sketch.square().sum(0).clamp_min(1e-20).sqrt()
        similarity = (sketch[:,drop].T @ sketch).abs()/(norms[drop,None]*norms[None,:])
        rank = similarity.amax(0)
        rank[drop] = -1
        donor = rank.argsort(descending=True,stable=True)[:DONORS].sort().values
        resources[i] = {"drop":drop,"donor":donor,"packet_risks":[x[0] for x in groups]}
    return resources, {domain: counts[domain,0] for domain in plan["fit"]}


def regress(model, plan, resources):
    moments, totals = {}, defaultdict(int)
    for i, row in resources.items():
        device = model.model.layers[i].mlp.down_proj.weight.device
        row["drop"],row["donor"] = row["drop"].to(device),row["donor"].to(device)

    def record(domain,i,h,y,r2):
        row = resources[i]
        scale = r2.rsqrt()
        donor, removed = (h.index_select(-1,row[key]).float()*scale for key in ("donor","drop"))
        matrices = (donor.T @ donor, donor.T @ removed)
        key = (domain,i)
        if key not in moments:
            moments[key] = matrices
        else:
            moments[key] = tuple(a+b for a,b in zip(moments[key],matrices,strict=True))
        totals[key] += len(h)

    observe(model,plan["fit"],resources,record)
    for i,row in resources.items():
        estimates = [[m/totals[domain,i] for m in moments[domain,i]] for domain in plan["fit"]]
        normal,rhs = (torch.stack(s).mean(0) for s in zip(*estimates,strict=True))
        normal.diagonal().add_(RIDGE*normal.diagonal().mean().clamp_min(1e-15))
        coefficients = torch.linalg.solve(normal,rhs)
        down = model.model.layers[i].mlp.down_proj.weight
        native = down[:,row["donor"]]
        folded = (native.float()+down[:,row["drop"]].float() @ coefficients.T).bfloat16()
        if not folded.isfinite().all():
            raise ValueError("A down-projection fold became nonfinite")
        row["folded"] = folded


def check(model, plan, resources):
    sums, counts = defaultdict(lambda:[0.,0.]), defaultdict(int)
    for i, row in resources.items():
        down = model.model.layers[i].mlp.down_proj.weight
        row["delta"] = row["folded"].float()-down[:,row["donor"]].float()
        row["lost"] = down[:,row["drop"]].float()

    def record(domain,i,h,y,r2):
        layer = model.model.layers[i]
        row = resources[i]
        y = y.float()
        lost = -(h[:,row["drop"]].float() @ row["lost"].T)
        corrected = lost+h[:,row["donor"]].float() @ row["delta"].T
        gain = layer.post_feedforward_layernorm.weight.float()
        for j, effect in enumerate((lost,corrected)):
            angular = effect-y*((y*effect).mean(-1,keepdim=True)/r2)
            sums[domain,i][j] += float((angular*gain).square().div(r2).sum())
        counts[domain,i] += len(h)

    observe(model,plan["check"],resources,record)
    evidence = {}
    for i,row in resources.items():
        vals = {domain: [v/counts[domain,i] for v in sums[domain,i]] for domain in plan["check"]}
        guarded = all(fold<direct for direct,fold in vals.values())
        row["apply"] = guarded
        evidence[str(i)] = {"selected":row["drop"].tolist(),"donors":row["donor"].tolist(),
                            "packet_fit_risk":row["packet_risks"],"fold_used":guarded,
                            "training_check_energy":{d:{"direct":s[0],"folded":s[1]} for d,s in vals.items()}}
    return evidence


def replacements(model, resources):
    changed, widths = {}, []
    for i,layer in enumerate(model.model.layers):
        mlp = layer.mlp
        width = mlp.down_proj.weight.shape[1]
        if i not in resources:
            widths.append(width)
            continue
        row = resources[i]
        keep_mask = torch.ones(width,device=row["drop"].device,dtype=torch.bool)
        keep_mask[row["drop"]] = False
        keep = keep_mask.nonzero().flatten()
        widths.append(len(keep))
        for name in ("gate","up","down"):
            weight = getattr(mlp,f"{name}_proj").weight
            if name == "down":
                down = weight.index_select(1,keep)
                if row["apply"]:
                    donor_slots = torch.searchsorted(keep,row["donor"])
                    down[:,donor_slots] = row["folded"]
                new = down
            else:
                new = weight.index_select(0,keep)
            changed[f"model.layers.{i}.mlp.{name}_proj.weight"] = new.cpu().contiguous()
    return changed,widths


def export(plan, changed, widths):
    source = base.read(PARENT/first.accepted.MANIFEST)
    index = base.read(PARENT/first.INDEX)
    overlay = base.read(PARENT/"overlay.json")
    new = OUT/ROLE
    tmp = new.with_name(new.name+".partial")
    tmp.mkdir(parents=True,exist_ok=True)
    touched = defaultdict(set)
    for key in changed:
        touched[index["weight_map"][key]].add(key)
    digest = dict(source["files"])
    for name in source["files"]:
        if name in ("overlay.json",first.INDEX):
            continue
        output = tmp/name
        if name not in touched:
            first.work.link(PARENT/name,output)
            continue
        with safe_open(PARENT/name,framework="pt",device="cpu") as inp:
            all_tensors = {k:changed[k] if k in changed else inp.get_tensor(k) for k in inp.keys()}
            save_file(all_tensors,output,metadata=inp.metadata())
            with safe_open(output,framework="pt",device="cpu") as verified:
                if set(verified.keys())!=set(all_tensors) or any(
                        not verified.get_tensor(k).view(torch.int16).equal(t.view(torch.int16))
                        for k,t in all_tensors.items()):
                    raise ValueError(f"Physical shard did not match expected BF16 tensor bytes: {name}")
        digest[name] = shared.sha256(output)
        overlay["sha256"][name] = digest[name]
        print("Materialized FFN paid shard",name,len(touched[name]),flush=True)
    overlay["ffn_widths"] = widths
    index["metadata"]["total_size"] = 2*plan["parameters"]
    shared.save(tmp/"overlay.json",overlay)
    shared.save(tmp/first.INDEX,index)
    for k in ("overlay.json",first.INDEX):
        digest[k] = shared.sha256(tmp/k)
    shared.save(tmp/first.accepted.MANIFEST,source|{"role":ROLE,"files":digest,"physical_parameters":plan["parameters"]})
    tmp.rename(new)
    return {"manifest_sha256":shared.sha256(new/first.accepted.MANIFEST),
            "changed_tensors":sorted(changed),"rewritten_shards":sorted(touched)}


def install_saved(model, changed, widths, plan):
    folder = OUT/ROLE
    index = base.read(folder/first.INDEX)["weight_map"]
    for name in sorted({index[k] for k in changed}):
        with safe_open(folder/name,framework="pt",device="cpu") as f:
            for key in (k for k in changed if index[k]==name):
                _,_,depth,_,attr,_ = key.split(".")
                layer = model.model.layers[int(depth)]
                old = getattr(layer.mlp,attr)
                weight = f.get_tensor(key)
                replaced = nn.Linear(weight.shape[1],weight.shape[0],bias=False,device="meta",dtype=torch.bfloat16)
                replaced.weight = nn.Parameter(weight.to(old.weight.device),requires_grad=False)
                setattr(layer.mlp,attr,replaced.eval())
                layer.mlp.intermediate_size = widths[int(depth)]
    if sum(p.numel() for p in model.parameters())!=plan["parameters"]:
        raise ValueError("Physical installation does not match the aggregate rank trade")


def assemble(model, plan):
    start = perf_counter()
    resources,counts = choose(model,plan)
    print("Frozen FIT channels", {i:len(r["drop"]) for i,r in resources.items()},flush=True)
    regress(model,plan,resources)
    receipts = check(model,plan,resources)
    changed,widths = replacements(model,resources)
    if sum(len(r["selected"]) for r in receipts.values())!=PACKETS*BLOCK:
        raise ValueError("Incorrect total removed native channels")
    artifact = export(plan,changed,widths)
    install_saved(model,changed,widths,plan)
    shared.save(REPORT/"construction.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                                            "fit_context_inputs":counts,"layers":receipts,"widths":widths,
                                            "artifact":artifact,"seconds":perf_counter()-start})


@torch.inference_mode()
def run(plan, devices):
    exists = (REPORT/"construction.json").exists()
    if exists:
        sealed = base.read(REPORT/"construction.json")
        if (sealed["protocol_sha256"]!=shared.sha256(REPORT/"protocol.json") or
                sealed["artifact"]["manifest_sha256"]!=shared.sha256(OUT/ROLE/first.accepted.MANIFEST)):
            raise ValueError("Do not resume a changed physical candidate")
    model = anchors.load(OUT/ROLE if exists else PARENT,devices)
    print("Strict ranked output model loaded",flush=True)
    with shared.olmo_layer_rope(model):
        if not exists:
            assemble(model,plan)
        where = REPORT/ROLE
        where.mkdir(exist_ok=True)
        (REPORT/"teacher").mkdir(exist_ok=True)
        with patch.object(first,"REPORT",REPORT):
            first.score(model,ROLE,plan)
        peers = {}
        for task in (*shared.TASKS,"fresh_c4"):
            row = Path("fresh_c4.jsonl") if task=="fresh_c4" else Path("development")/f"{task}.jsonl"
            peers[task] = {name:shared.compare(old/row,where/row) for name,old in
                           (("uniform_1024",UNIFORM_REPORT),("qualified_1515",PARENT_REPORT))}
        shared.save(where/"paired_vs_originals.json",peers)
    held = base.read(where/"admission.json")["admitted"]
    print("Development gate",held,flush=True)
    passed = False
    if held:
        scores = base.read(where/"holdout.json")
        passed = len(scores)==3 and all(s["passes_2pct"] for s in scores.values())
    shared.save(REPORT/"outcome.json",{"development_admitted":held,"holdout_opened":held,"utility_admitted":passed})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if passed:
        with patch.multiple(joint.reference,REPORT=REPORT,OUT=OUT):
            joint.reference.utility([ROLE],devices)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices",type=int,nargs=2,default=(5,6))
    args = cli.parse_args()
    if set(args.devices)!={5,6}:
        cli.error("This run owns CUDA devices 5 and 6")
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for d in sorted(args.devices):
            fcntl.flock(locks.enter_context((base.ROOT.parent/f"cuda{d}.lease").open("r+")),fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices = [torch.device(f"cuda:{d}") for d in args.devices]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices),devices)
