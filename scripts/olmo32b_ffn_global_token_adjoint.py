"""Construct a fixed BF16 FFN budget using signed, whole-model token-loss adjoints."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from drydistill.query_compact import CompactProjection
import olmo32b_end_to_end_budget as projection
import olmo32b_ffn_signed_teacher_residual as matched


base,shared,first,anchors,accepted=matched.base,matched.shared,matched.first,matched.anchors,matched.accepted
PARENT,PARENT_REPORT=matched.PARENT,matched.PARENT_REPORT
REPORT=matched.REPORT.with_name("global_token_adjoint_ffn_192")
OUT=matched.OUT.with_name(REPORT.name)
OUT_REFERENCE=matched.OUT
ROLE="token_adjoint_192"
REFERENCE="unsigned_192"
COUNT,OFFSET=384,256
TARGET=matched.TARGET


def window(domains):
    output=[]
    for domain,docs in domains.items():
        for i,row in enumerate(docs):
            ids=row["ids"][OFFSET:OFFSET+COUNT+1]
            if len(ids)!=COUNT+1:
                raise ValueError("Pinned original training window is too short")
            output.append({"domain":domain,"document":i,"offset":OFFSET,"ids":ids})
    if len(output)!=4:
        raise ValueError("Expected four original windows and unmodified two-domain balance")
    return output


def freeze(devices):
    lock=REPORT/"protocol.json"
    if lock.exists():
        plan=base.read(lock)
        if any(shared.sha256(Path(p))!=h for p,h in plan["source_sha256"].items()):
            raise ValueError("A frozen source changed")
        return plan
    old=base.read(accepted.REPORT/"protocol.json")
    verdict=base.read(accepted.REPORT/"outcome.json")
    source=base.read(PARENT/first.accepted.MANIFEST)
    comparison=matched.REPORT/REFERENCE
    control=matched.OUT/REFERENCE/first.accepted.MANIFEST
    if (verdict["selected"]!=accepted.ROLES[1] or verdict["original_utility"]!="pass" or
            source["physical_parameters"]!=accepted.TARGET or base.read(control)["physical_parameters"]!=TARGET):
        raise ValueError("The accepted rank-1280 and equal-budget physical comparison changed")
    sources=(Path(__file__),Path(matched.__file__),Path(projection.__file__),Path(accepted.__file__),
             Path(anchors.__file__),accepted.REPORT/"outcome.json",accepted.REPORT/"protocol.json",control,
             PARENT/first.accepted.MANIFEST, PARENT/"overlay.json",PARENT/first.INDEX, PARENT/"tokenizer.json",
             matched.SOURCE/"source.json",matched.SOURCE/first.INDEX,shared.REPORT/"protocol.json",
             first.accepted.GLOBAL/"protocol.json",first.accepted.GLOBAL/"teacher/fresh_c4.jsonl",
             comparison/"admission.json",comparison/"fresh_c4.jsonl",
             *(comparison/"development"/f"{t}.jsonl" for t in shared.TASKS))
    plan={"devices":list(map(str,devices)),"role":ROLE,"parameters":TARGET,"fit":window(old["fit"]),
          "check":window(old["check"]),"packet":matched.PACKET,"net_packets":matched.NET,
          "maximum_restore_packets":matched.MAX_SWAP,"reference":REFERENCE,
          "method":"Four old frozen train excerpts, each with 384 true next-token targets. Backpropagate "
                   "both contiguous 192-target cross-entropy means separately. Before their use verify all "
                   "logical BF16 logits with the native compact parent. For each live FFN coordinate score "
                   "the signed deletion derivative -h_j <down_j,dL/dy>; for every currently omitted teacher "
                   "channel compute h_j from the same real parent hidden input and score its signed addition. "
                   "No optimizer steps. Use mean plus worst of the two domain mean directional deltas to "
                   "rank channels and coherently aggregate nested 16-row packets. Choose one cross-layer "
                   "integer allocation, at most 32 net cuts per layer, <=128 total restored to net 192.",
          "selection":"Only training FIT derivatives can enter support. The separate pinned train CHECK uses "
                      "actual physical parent, new arm and equal-parameter unsigned control for diagnosis only. "
                      "Never fit against any development or original holdout scores. Run only one new artifact "
                      "on original development, followed by original independent and general gates if eligible.",
          "source_sha256":{str(p):shared.sha256(p) for p in sources}}
    shared.save(lock,plan)
    return plan


def coordinates(model,dense):
    mapping,subsets={},{}
    for i,layer in enumerate(model.model.layers):
        weights=dense.layer(i)
        kept,missing=matched.native_coordinates(layer.mlp,weights)
        mapping[i]=(kept,missing)
        subsets[i]=(weights[0][missing].contiguous(),weights[1][missing].contiguous(),
                    weights[2][:,missing].contiguous())
        if (i+1)%16==0:
            print("Exact teacher FFN coordinate witnesses",i+1,flush=True)
    return mapping,subsets


def logits(model,ids,needs_grad):
    inputs=model.get_input_embeddings()(ids[:,:-1]).detach().requires_grad_(needs_grad)
    hidden=model.model(inputs_embeds=inputs,use_cache=False).last_hidden_state
    return model.lm_head(hidden),inputs


def native_losses(model,docs):
    scores=[]
    device=model.get_input_embeddings().weight.device
    with torch.no_grad():
        for doc in docs:
            ids=torch.tensor([doc["ids"]],device=device)
            raw,_=logits(model,ids,False)
            scores.append(float(F.cross_entropy(raw[0].float(),ids[0,1:])))
    return scores


def measure(model,docs,subsets):
    witnesses=[]
    effects=[]
    device=model.get_input_embeddings().weight.device
    model.requires_grad_(False)
    for j,doc in enumerate(docs):
        ids=torch.tensor([doc["ids"]],device=device)
        with torch.no_grad():
            reference,_=logits(model,ids,False)
        inputs_by_layer={}
        halves=[{},{}]
        section=0

        def watch(i, layer, stack):
            mlp=layer.mlp
            gate,up,missing_down=subsets[i]

            def capture_input(_module,args):
                x=args[0].detach()
                if len(gate):
                    with torch.no_grad():
                        branch=mlp.act_fn(F.linear(x,gate.to(x.device)))*F.linear(x,up.to(x.device))
                else:
                    branch=x.new_empty((*x.shape[:-1],0))
                inputs_by_layer[i]=branch

            def capture_adjoint(module,args,out):
                h=args[0].detach()
                missing=inputs_by_layer.pop(i)
                if not out.requires_grad:
                    raise ValueError("The actual FFN branch lost its gradient path to the output token")

                @torch.no_grad()
                def record(g):
                    y=g[0].float()
                    kept_effect=-(h[0].float()*(y @ module.weight.float())).sum(0)
                    missing_effect=(missing[0].float()*(y @ missing_down.to(y.device,torch.float32))).sum(0)
                    if not kept_effect.isfinite().all() or not missing_effect.isfinite().all():
                        raise ValueError("Nonfinite true token gradient")
                    halves[section][i]=(kept_effect.cpu(),missing_effect.cpu())

                out.register_hook(record)

            stack.callback(mlp.register_forward_pre_hook(capture_input).remove)
            stack.callback(mlp.down_proj.register_forward_hook(capture_adjoint).remove)

        with ExitStack() as stack,torch.enable_grad():
            for i,layer in enumerate(model.model.layers):
                for side in (layer.self_attn.q_proj,layer.self_attn.k_proj):
                    if isinstance(side,CompactProjection):
                        stack.enter_context(patch.object(side,"forward",lambda h,side=side:
                                                         projection.differentiable_projection(side,h)))
                watch(i,layer,stack)
            raw,x=logits(model,ids,True)
            neq=int((reference.detach().view(torch.int16)!=raw.detach().view(torch.int16)).sum())
            if neq:
                raise ValueError(f"Gradient geometry changed the deployed BF16 forward in {neq} output values")
            objective=F.cross_entropy(raw[0].float(),ids[0,1:],reduction="none")
            for section,losses in enumerate(objective.split(COUNT//2)):
                loss=losses.mean()
                graph=torch.autograd.grad(loss,x,retain_graph=section==0)[0]
                if len(halves[section])!=64 or not graph.isfinite().all():
                    raise ValueError("The true forward had a nonfinite or incomplete backward")
            witnesses.append({"domain":doc["domain"],"document":doc["document"],"targets":COUNT,
                              "equal_forward_logits":raw.numel(),"loss":float(objective.detach().mean()),
                              "half_losses":[float(a.detach().mean()) for a in objective.split(COUNT//2)]})
            del raw,objective,x,reference,graph,loss,losses
        effects.append(halves)
        print("True token NLL adjoint",j+1,witnesses[-1],flush=True)
    return effects,witnesses


def candidate_options(effects,docs,mapping):
    groups=tuple(dict.fromkeys(x["domain"] for x in docs))
    if groups!=("pg19","wiki"):
        raise ValueError("The prospective domain order is part of the objective")
    by_domain=[[2*i+j for i,d in enumerate(docs) if d["domain"]==g for j in range(2)] for g in groups]

    def rank(values):
        domains=torch.stack([values[rows].mean(0) for rows in by_domain])
        return .5*(domains.mean(0)+domains.amax(0))

    all_choices=[]
    for i,(kept,missing) in mapping.items():
        observed=[h[i] for halves in effects for h in halves]
        cut,put=(torch.stack(rows).double() for rows in zip(*observed,strict=True))
        removed=rank(cut).argsort(stable=True)[:3*matched.PACKET]
        restored=rank(put).argsort(stable=True)[:matched.PACKET]
        choices=[]
        for net in range(3):
            for swap in ((0,1) if len(missing)>=matched.PACKET else (0,)):
                c=removed[:(net+swap)*matched.PACKET]
                r=restored[:swap*matched.PACKET]
                vector=cut[:,c].sum(1)+put[:,r].sum(1)
                choices.append({"removed":kept[c].tolist(),"restored":missing[r].tolist(),"net":net,"swaps":swap,
                                "cost":float(rank(vector)),"direction_by_half":vector.tolist(),
                                "direction_by_domain":[float(vector[a].mean()) for a in by_domain]})
        all_choices.append({ROLE:choices})
    return all_choices


def build(model,plan):
    started=perf_counter()
    with ExitStack() as stack:
        source=matched.DenseRows(stack)
        mapping,subsets=coordinates(model,source)
        effects,witness=measure(model,plan["fit"],subsets)
        options=candidate_options(effects,plan["fit"],mapping)
        objective,choice=matched.choose(options,ROLE)
        shared.save(REPORT/"frozen_adjoint_selection.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                     "objective":objective,"weights_are_frozen":True,"options":options,"selected":choice,"witness":witness})
        print("Frozen physical token-adjoint channels",{i:(len(x["removed"]),len(x["restored"]))
                                                        for i,x in choice.items()},flush=True)
        changed,widths=matched.make_replacements(model,source,mapping,choice)
        with patch.multiple(matched.exporter,PARENT=PARENT,OUT=OUT,ROLE=ROLE):
            artifact=matched.exporter.export(plan,changed,widths)
        receipt={**artifact,"widths":widths,"objective":objective,"layer_allocation":choice,
                 "removed":sum(len(x["removed"]) for x in choice.values()),
                 "restored":sum(len(x["restored"]) for x in choice.values()),
                 "fit_witness":witness,"elapsed_seconds":perf_counter()-started,
                 "protocol_sha256":shared.sha256(REPORT/"protocol.json")}
        shared.save(REPORT/"construction.json",receipt)
        return receipt


def run(plan,devices):
    model=anchors.load(PARENT,devices).requires_grad_(False)
    print("Accepted native rank-1280 parent loaded",flush=True)
    path=REPORT/"construction.json"
    with shared.olmo_layer_rope(model):
        rec=base.read(path) if path.exists() else build(model,plan)
        if (rec["protocol_sha256"]!=shared.sha256(REPORT/"protocol.json") or
                rec["manifest_sha256"]!=shared.sha256(OUT/ROLE/first.accepted.MANIFEST)):
            raise ValueError("Materialized output changed")
        with torch.inference_mode():
            # physical_variant resolves the old default staging directory from the matched module.
            with patch.object(matched,"OUT",OUT):
                if not (REPORT/"train_check.json").exists():
                    parent=native_losses(model,plan["check"])
                    with matched.physical_variant(model,ROLE,rec,plan):
                        candidate=native_losses(model,plan["check"])
                    control=base.read(matched.REPORT/"construction.json")["roles"][REFERENCE]
                    with patch.object(matched,"OUT",OUT_REFERENCE):
                        with matched.physical_variant(model,REFERENCE,control,plan):
                            unsigned=native_losses(model,plan["check"])
                    entries=[{"document":w["document"],"domain":w["domain"],"parent":a,"unsigned":b,"adjoint":c}
                             for w,a,b,c in zip(plan["check"],parent,unsigned,candidate,strict=True)]
                    shared.save(REPORT/"train_check.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                                                            "used_for_selection":False,"nll_per_token":entries})
                    print("Physical training check",entries,flush=True)
                tok=Tokenizer.from_file(str(PARENT/"tokenizer.json"))
                scoring=base.read(shared.REPORT/"protocol.json")
                with matched.physical_variant(model,ROLE,rec,plan),patch.object(accepted,"REPORT",REPORT):
                    if not (REPORT/ROLE/"admission.json").exists():
                        accepted.native_development(model,ROLE,tok,scoring)
                    admitted=base.read(REPORT/ROLE/"admission.json")["admitted"]
                    if admitted and not (REPORT/ROLE/"holdout.json").exists():
                        with patch.object(shared,"REPORT",REPORT):
                            held=shared.evaluate(model,tok,scoring,ROLE,"holdout")
                        shared.save(REPORT/ROLE/"holdout.json",held)
    pairs={}
    for name in (*shared.TASKS,"fresh_c4"):
        rel=Path("fresh_c4.jsonl") if name=="fresh_c4" else Path("development")/f"{name}.jsonl"
        pairs[name]={"parent":shared.compare(PARENT_REPORT/rel,REPORT/ROLE/rel),
                     "unsigned_same_budget":shared.compare(matched.REPORT/REFERENCE/rel,REPORT/ROLE/rel)}
    shared.save(REPORT/"paired_development.json",pairs)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    held=base.read(REPORT/ROLE/"holdout.json") if admitted else {}
    independent=len(held)==3 and all(v["passes_2pct"] for v in held.values())
    utility=None
    if independent:
        gate=REPORT/ROLE/"original_utility/quality_gate_decisions.json"
        if not gate.exists():
            with patch.multiple(accepted.prior.reference,REPORT=REPORT,OUT=OUT):
                accepted.prior.reference.utility([ROLE],devices)
        utility=base.read(gate)[ROLE]["qualification"]
    shared.save(REPORT/"outcome.json",{"selected":ROLE if admitted else None,"holdout_opened":admitted,
                                      "independent_pass":independent,"original_utility":utility,"finished":True})
    print("Frozen causal adjoint gates complete",admitted,independent,utility,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for i in (5,6):
            f=locks.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices=[torch.device("cuda:5"),torch.device("cuda:6")]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices),devices)
