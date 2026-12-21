"""Allocate 448 physical FFN cuts using held-document residual readout risk."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import olmo32b_ffn_to_readout_budget as old
import torch


base, shared, first, anchors, joint = old.base, old.shared, old.first, old.anchors, old.joint
REPORT = old.REPORT.parent / "ffn_substitutable_rank1515"
OUT = old.OUT.parent / "ffn_substitutable_rank1515"
ROLE = "ffn_substitutable_rank1515"
BANK, CHUNK, SAMPLE_STRIDE, SEED = 1536, 1024, 32, 341781


def freeze(devices):
    prior = base.read(old.REPORT / "protocol.json")
    earlier = base.read(old.REPORT / old.ROLE / "admission.json")
    sources = (Path(__file__), Path(old.__file__), old.REPORT / "protocol.json",
               old.REPORT / "construction.json", old.REPORT / old.ROLE / "admission.json",
               old.OUT / old.ROLE / first.accepted.MANIFEST,
               *(old.REPORT / old.ROLE / "development" / f"{name}.jsonl" for name in shared.TASKS),
               old.REPORT / old.ROLE / "fresh_c4.jsonl")
    if prior["parameters"] != old.TARGET or earlier["admitted"] or prior["max_packets_per_layer"] != 2:
        raise ValueError("The matched physical budget and prior energy arm must remain frozen")
    plan = {**prior,"devices":list(map(str,devices)),"role":ROLE,"seed":SEED,"donor_bank":BANK,
            "sample_stride":SAMPLE_STRIDE,
            "score": "Protected random donor bank, fixed seed and no weight/activation strength seeding. Sampled "
                     "leave-one-document-out one-donor fits shortlist 32 channels per layer by gain-weighted "
                     "unrecoverable response, using the worse domain. Evaluate nested 16/32-channel packets on "
                     "full FIT, recomputing donor support and ridge coefficients without the test document. "
                     "Rank by coherent held-document readout residual, including covariance between removed terms. "
                     "One exact integer allocation of 28 packets, at most two per layer.",
            "fold": "Refit selected packed linear residuals on all historical FIT with the same equal-domain ridge "
                    "and BF16 rounding. Use the existing two-domain training CHECK guard to choose the fold per "
                    "selected layer. A guarded layer uses its frozen direct physical slice.",
            "comparison": "The previous RMS-energy arm has identical physical budget, head, input, Q/K and two "
                          "development panels plus the already reused 96 C4. Only the allocation and matched donor "
                          "support change. No scores enter the new mask or donor construction.",
            "source_sha256":{**prior["source_sha256"], **{str(path):shared.sha256(path) for path in sources}}}
    lock=REPORT/"protocol.json"
    if lock.exists() and base.read(lock)!=plan:
        raise ValueError("The substitutability protocol changed")
    if not lock.exists():
        shared.save(lock,plan)
    return plan


def documents(domains):
    return [(domain,i,row) for domain,rows in domains.items() for i,row in enumerate(rows)]


def averaging(docs, exclude=None):
    counts=defaultdict(int)
    for i,(domain,_,_) in enumerate(docs):
        if i!=exclude:
            counts[domain]+=1
    return [0. if i==exclude else 1/(len(counts)*counts[domain]) for i,(domain,_,_) in enumerate(docs)]


def probe(model, docs, active, callback):
    for index,(domain,_,row) in enumerate(docs):
        with ExitStack() as scopes:
            for layer_index in active:
                layer=model.model.layers[layer_index]
                def capture(_project,args,out,i=layer_index,block=layer):
                    h=args[0].reshape(-1,args[0].shape[-1])
                    y=out.reshape(-1,out.shape[-1])
                    rms=(y.float().square().mean(-1,keepdim=True)+block.post_feedforward_layernorm.variance_epsilon).sqrt()
                    callback(index,i,h,rms)
                scopes.callback(layer.mlp.down_proj.register_forward_hook(capture).remove)
            first.capture(model,{domain:[row]})


def by_domain(losses, docs):
    return {d:torch.stack([losses[i] for i,(name,_,_) in enumerate(docs) if name==d]).mean(0)
            for d in dict.fromkeys(d[0] for d in docs)}


def approximate(layer, sketch, bank, docs):
    width=sketch[0].shape[1]
    donors=[x[:,bank] for x in sketch]
    donor_energy=[x.square().mean(0) for x in donors]
    donor_ridge=old.RIDGE*torch.stack(donor_energy).mean().clamp_min(1e-15)
    parts=[]
    for start in range(0,width,CHUNK):
        xs=[x[:,start:start+CHUNK] for x in sketch]
        cross=[x.T @ donor /len(x) for x,donor in zip(xs,donors,strict=True)]
        labels=[x.square().mean(0) for x in xs]
        losses=[]
        for test in range(len(docs)):
            weights=averaging(docs,test)
            fit_cross=sum(a*w for a,w in zip(cross,weights,strict=True) if w)
            diag=sum(x*w for x,w in zip(donor_energy,weights,strict=True) if w)+donor_ridge
            best=(fit_cross.square()/diag).argmax(1,keepdim=True)
            slope=(fit_cross.gather(1,best).flatten()/diag[best.flatten()])
            held_cross=cross[test].gather(1,best).flatten()
            error=labels[test]+slope.square()*donor_energy[test][best.flatten()]-2*slope*held_cross
            losses.append(error.clamp_min(0))
        parts.append(torch.stack(list(by_domain(losses,docs).values())).amax(0))
    gain=layer.post_feedforward_layernorm.weight.float()
    score=torch.cat(parts)*(layer.mlp.down_proj.weight.float()*gain[:,None]).square().sum(0)
    score[bank]=float("inf")
    return score.argsort(stable=True)[:2*old.BLOCK],score


def choose_support(sketch, bank, drop, weights):
    data=torch.cat([s*(w/len(s))**.5 for s,w in zip(sketch,weights,strict=True) if w])
    want,available=data[:,drop],data[:,bank]
    norms=want.norm(dim=0).clamp_min(1e-12)[:,None]*available.norm(dim=0).clamp_min(1e-12)[None,:]
    match=((want.T @ available).abs()/norms).amax(0)
    return bank[match.argsort(descending=True,stable=True)[:old.DONORS]].sort().values


def design(model, docs):
    traces={}
    def collect(doc,i,h,rms):
        traces[doc,i]=(h[::SAMPLE_STRIDE].float()/rms[::SAMPLE_STRIDE]).to("cpu",torch.bfloat16)
    probe(model,docs,range(64),collect)
    choices={}
    for i,layer in enumerate(model.model.layers):
        device=layer.mlp.down_proj.weight.device
        width=layer.mlp.down_proj.weight.shape[1]
        generator=torch.Generator(device="cpu").manual_seed(SEED+i)
        bank=torch.randperm(width,generator=generator)[:BANK].sort().values.to(device)
        sketch=[traces[j,i].to(device,torch.float32) for j in range(len(docs))]
        shortlist,score=approximate(layer,sketch,bank,docs)
        options=[]
        for n in (old.BLOCK,2*old.BLOCK):
            drop=shortlist[:n].sort().values
            supports=[choose_support(sketch,bank,drop,averaging(docs,k)) for k in (*range(len(docs)),None)]
            universe=torch.cat((drop,*supports)).unique(sorted=True)
            options.append({"drop":drop,"supports":supports,"universe":universe,
                            "sketch_diagonal":float(score[drop].sum())})
        choices[i]=options
    return choices


def moments(model, docs, choices):
    def collect(doc,i,h,rms):
        x=h.float()/rms
        for option in choices[i]:
            u=x.index_select(-1,option["universe"])
            option.setdefault("gram",{})[doc]=u.T @ u /len(u)
    probe(model,docs,choices,collect)


def fit(gram, option, fold):
    cols=option["universe"]
    donor=option["supports"][fold]
    di=torch.searchsorted(cols,donor)
    ri=torch.searchsorted(cols,option["drop"])
    g=gram[di][:,di]
    g.diagonal().add_(old.RIDGE*g.diagonal().mean().clamp_min(1e-15))
    return torch.linalg.solve(g,gram[di][:,ri]),di,ri


def estimate(model, docs, choices):
    final={}
    for i,options in choices.items():
        layer=model.model.layers[i]
        for option in options:
            weighted_down=layer.mlp.down_proj.weight[:,option["drop"]].float()*layer.post_feedforward_layernorm.weight.float()[:,None]
            readout=weighted_down.T @ weighted_down
            grams=option.pop("gram")
            losses=[]
            for j in range(len(docs)):
                train=sum(grams[k]*w for k,w in enumerate(averaging(docs,j)) if w)
                alpha,di,ri=fit(train,option,j)
                test=grams[j]
                cross=alpha.T @ test[di][:,ri]
                residue=test[ri][:,ri]-cross-cross.T+alpha.T @ test[di][:,di] @ alpha
                losses.append((residue*readout).sum().clamp_min(0))
            domain=by_domain(losses,docs)
            train=sum(grams[k]*w for k,w in enumerate(averaging(docs)))
            alpha,_,_=fit(train,option,len(docs))
            option["risk"] = max(float(x) for x in domain.values())
            option["scores"] = {name:float(x) for name,x in domain.items()}
            option["held_doc_scores"] = [float(x) for x in losses]
            option["donor"] = option.pop("supports")[-1]
            option["alpha"] = alpha
        final[i]=[0.]+[o["risk"] for o in options]
    return final


def allocate(cost):
    choices={0:(0.,())}
    for i in range(64):
        next_choices={}
        for used,(score,rows) in choices.items():
            for extra, penalty in enumerate(cost[i]):
                amount=used+extra
                if amount<=old.PACKETS and (amount not in next_choices or score+penalty<next_choices[amount][0]):
                    next_choices[amount]=score+penalty,(*rows,extra)
        choices=next_choices
    return choices[old.PACKETS]


def materialize(model, plan):
    start=perf_counter()
    docs=documents(plan["fit"])
    choices=design(model,docs)
    print("All 64 layers shortlisted by held-document substitute residuals",flush=True)
    moments(model,docs,choices)
    costs=estimate(model,docs,choices)
    value,allocation=allocate(costs)
    resources={}
    candidate_costs={}
    for i,options in choices.items():
        candidate_costs[str(i)]=[{k:row[k] for k in ("sketch_diagonal","risk","scores","held_doc_scores")}
                                 for row in options]
        if not allocation[i]:
            continue
        selected=options[allocation[i]-1]
        down=model.model.layers[i].mlp.down_proj.weight
        donor,drop,alpha=map(selected.get,("donor","drop","alpha"))
        folded=(down[:,donor].float()+down[:,drop].float() @ alpha.T).bfloat16()
        if not folded.isfinite().all():
            raise ValueError("Nonfinite BF16 fold")
        resources[i]={"drop":drop,"donor":donor,"folded":folded,"packet_risks":[selected["risk"]]}
    del choices
    print("Integer allocation from coherent held-document readout error", {i:len(r["drop"]) for i,r in resources.items()},flush=True)
    evidence=old.check(model,plan,resources)
    changed,widths=old.replacements(model,resources)
    if sum(len(v["selected"]) for v in evidence.values()) != old.PACKETS*old.BLOCK:
        raise ValueError("Physical cuts must obey the preregistered exact budget")
    with patch.multiple(old,OUT=OUT,ROLE=ROLE):
        receipt=old.export(plan,changed,widths)
        old.install_saved(model,changed,widths,plan)
    shared.save(REPORT/"construction.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                                            "objective":value,"allocations_in_sixteen_channels":allocation,
                                            "fit_documents":[{"domain":domain,"window":i,"tokens":len(row["ids"])}
                                                             for domain,i,row in docs],
                                            "coherent_candidate_costs":candidate_costs,"layers":evidence,
                                            "widths":widths,"artifact":receipt,"seconds":perf_counter()-start})


@torch.inference_mode()
def run(plan, devices):
    mark=REPORT/"construction.json"
    folder=OUT/ROLE
    if mark.exists():
        d=base.read(mark)
        if d["protocol_sha256"]!=shared.sha256(REPORT/"protocol.json") or +                d["artifact"]["manifest_sha256"]!=shared.sha256(folder/first.accepted.MANIFEST):
            raise ValueError("Wrong sealed physical candidate")
    model=anchors.load(folder if mark.exists() else old.PARENT,devices)
    print("Accepted 1515 physical parent or its strictly reloaded candidate loaded",flush=True)
    with shared.olmo_layer_rope(model):
        if not mark.exists():
            materialize(model,plan)
        dest=REPORT/ROLE
        dest.mkdir(exist_ok=True)
        with patch.object(first,"REPORT",REPORT):
            first.score(model,ROLE,plan)
    comparisons={}
    for task in (*shared.TASKS,"fresh_c4"):
        rel=Path("fresh_c4.jsonl") if task=="fresh_c4" else Path("development")/f"{task}.jsonl"
        comparisons[task]={name:shared.compare(other/rel,dest/rel) for name,other in (
            ("equal_budget_energy",old.REPORT/old.ROLE),("qualified_rank1515",old.PARENT_REPORT),
            ("uniform_1024",old.UNIFORM_REPORT))}
    shared.save(dest/"paired_results.json",comparisons)
    admitted=base.read(dest/"admission.json")["admitted"]
    passed=False
    if admitted:
        h=base.read(dest/"holdout.json")
        passed=len(h)==3 and all(x["passes_2pct"] for x in h.values())
    shared.save(REPORT/"outcome.json",{"development_admitted":admitted,"holdout_opened":admitted,
                                    "utility_admitted":passed})
    print("Unchanged strict gates",admitted,passed,flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if passed:
        with patch.multiple(joint.reference,REPORT=REPORT,OUT=OUT):
            joint.reference.utility([ROLE],devices)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices",nargs=2,type=int,default=(5,6))
    args=cli.parse_args()
    if set(args.devices)!={5,6}:
        cli.error("This run uses the owned GPU pair 5/6")
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for d in sorted(args.devices):
            lock=locks.enter_context((base.ROOT.parent/f"cuda{d}.lease").open("r+"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices=[torch.device(f"cuda:{d}") for d in args.devices]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices),devices)
