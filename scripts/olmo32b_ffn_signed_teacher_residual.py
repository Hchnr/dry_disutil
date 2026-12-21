"""Shrink the accepted body while restoring channels that explain its teacher residual."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

import olmo32b_ffn_to_readout_budget as exporter
import olmo32b_rank1280_tail_guard as accepted
from export_olmo32b_quartet_standalone import SOURCE


base, shared, first, anchors = accepted.base, accepted.shared, accepted.first, accepted.anchors
REPORT = accepted.REPORT.with_name("signed_teacher_ffn_residual_192")
OUT = accepted.OUT.with_name(REPORT.name)
PARENT = accepted.OUT / accepted.ROLES[1]
PARENT_REPORT = accepted.REPORT / accepted.ROLES[1]
ROLES = ("unsigned_192", "signed_exchange_192")
PACKET, NET, MAX_SWAP, STRIDE = 16, 12, 8, 16
TARGET = accepted.TARGET - PACKET * NET * 3 * accepted.WIDTH
PROJECTIONS = ("gate", "up", "down")


def freeze(devices):
    lock = REPORT / "protocol.json"
    if lock.exists():
        plan = base.read(lock)
        if any(shared.sha256(Path(p)) != h for p,h in plan["source_sha256"].items()):
            raise ValueError("A sealed source changed")
        return plan
    proof = base.read(accepted.REPORT / "outcome.json")
    old = base.read(accepted.REPORT / "protocol.json")
    manifest = base.read(PARENT / first.accepted.MANIFEST)
    if proof["original_utility"] != "pass" or proof["selected"] != accepted.ROLES[1] or (
            manifest["physical_parameters"] != accepted.TARGET or old["rank"] != 1280):
        raise ValueError("Expected the accepted deployed rank-1280 parent")
    paths = (Path(__file__), Path(exporter.__file__), Path(accepted.__file__), Path(anchors.__file__),
             accepted.REPORT / "outcome.json", accepted.REPORT / "protocol.json", PARENT / "overlay.json",
             PARENT / first.accepted.MANIFEST, PARENT / first.INDEX, PARENT / "tokenizer.json",
             SOURCE / "source.json", SOURCE / first.INDEX, shared.REPORT / "protocol.json",
             first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl")
    plan = {"devices":list(map(str,devices)), "fit":old["fit"], "check":old["check"], "parameters":TARGET,
            "roles":ROLES,"native_parent_parameters":accepted.TARGET, "stride":STRIDE,"packet":PACKET,
            "net_packets":NET,"max_gross_restoration_packets":MAX_SWAP,
            "control":"Use native per-document RMS Jacobian energy to select nested 16/32 cuts. Allocate by the "
                      "worst FIT document's exact normalized distance from the original compact parent.",
            "candidate":"Identify exact BF16 teacher coordinates in the accepted FFN. From the same compact "
                        "hidden state compute the full teacher FFN branch and the signed post-RMS residual. Use "
                        "Jacobian cross terms against that existing residual to select nested low-increment live "
                        "cuts and a packet of 16 beneficial omitted channels to restore. Re-rank cuts conditioned "
                        "on actual reconstructed teacher contributions. Use exact post-RMS squared error on the "
                        "same sampled FIT windows for the integer allocation, balancing worst document drift. "
                        "At most eight total restoration packets and two net removed packets per layer. "
                        "Both models net remove 192 BF16 SwiGLU columns; hold all other tensors fixed.",
            "gates":"Historical TRAIN CHECK diagnostic only. Both artifacts run original development, native "
                     "generation and fresh C4. First prefer eligible signed arm then eligible unsigned arm. "
                     "Only the selected artifact enters the existing three independent text experiments and "
                     "complete original utility following the original +2% gates.",
            "source_sha256":{str(p):shared.sha256(p) for p in paths}}
    shared.save(lock,plan)
    return plan


def capture(model, domains, active):
    traces={i:[] for i in active}
    drifts=[]
    pending={}
    with ExitStack() as hooks:
        for i in active:
            mlp=model.model.layers[i].mlp
            def pre(_module,args,i=i):
                pending[i]=args[0][0,0:-1:STRIDE].contiguous().cpu()
            def out(_module,args,y,i=i):
                traces[i].append((pending.pop(i),args[0][0,0:-1:STRIDE].contiguous().cpu(),
                                  y[0,0:-1:STRIDE].contiguous().cpu()))
            hooks.callback(mlp.register_forward_pre_hook(pre).remove)
            hooks.callback(mlp.down_proj.register_forward_hook(out).remove)
        for domain, windows in domains.items():
            for doc, item in enumerate(windows):
                tokens=torch.tensor([item["ids"]],device=model.get_input_embeddings().weight.device)
                model.model(input_ids=tokens,use_cache=False)
                drifts.append({"domain":domain,"document":doc,"input_tokens":tokens.numel(),
                               "sampled_tokens":len(range(0,tokens.numel()-1,STRIDE))})
    if pending or any(len(v)!=len(drifts) for v in traces.values()):
        raise ValueError("Incomplete original post-FFN observation")
    return traces,drifts


class DenseRows:
    def __init__(self, stack):
        self.stack=stack
        self.index=base.read(SOURCE/first.INDEX)["weight_map"]
        self.files={}

    def layer(self,i):
        result=[]
        for name in PROJECTIONS:
            key=f"model.layers.{i}.mlp.{name}_proj.weight"
            shard=self.index[key]
            if shard not in self.files:
                self.files[shard]=self.stack.enter_context(safe_open(SOURCE/shard,framework="pt",device="cpu"))
            result.append(self.files[shard].get_tensor(key))
        return tuple(result)


def native_coordinates(mlp,dense):
    keys=torch.tensor([0,27,409,2048,3301,5119])
    old=tuple(getattr(mlp,f"{s}_proj").weight.detach() for s in PROJECTIONS)
    signatures=lambda a,b: torch.cat((a[:,keys].cpu(),b[:,keys].cpu()),dim=1).view(torch.int16).tolist()
    key_to_row={tuple(v):i for i,v in enumerate(signatures(*dense[:2]))}
    if len(key_to_row)!=len(dense[0]):
        raise ValueError("A teacher coordinate signature collides")
    retained=torch.tensor([key_to_row[tuple(v)] for v in signatures(*old[:2])])
    if (len(retained.unique())!=len(retained) or not torch.all(retained[1:]>retained[:-1]) or
            any(not w.view(torch.int16).equal(p.to(w.device).view(torch.int16)) for w,p in
                zip(old,(dense[0][retained],dense[1][retained],dense[2][:,retained]),strict=True))):
        raise ValueError("The accepted FFN is not an ordered exact teacher slice")
    mask=torch.ones(len(dense[0]),dtype=torch.bool)
    mask[retained]=False
    return retained,mask.nonzero().flatten()


def normal(x,g,eps):
    x=x.float()
    return (x*(x.square().mean(-1,keepdim=True)+eps).rsqrt()*g).bfloat16().float()


def vectors(trace,dense,missing,layer):
    device=layer.mlp.down_proj.weight.device
    eps=layer.post_feedforward_layernorm.variance_epsilon
    gain=layer.post_feedforward_layernorm.weight.float()
    x,h,y=(torch.cat([doc[j] for doc in trace]).to(device) for j in range(3))
    live=layer.mlp.down_proj.weight.detach().float()
    if len(missing):
        g,u=(a[missing].contiguous().to(device) for a in dense[:2])
        missed=layer.mlp.act_fn(F.linear(x,g))*F.linear(x,u)
        missing_down=dense[2][:,missing].contiguous().to(device,torch.float32)
    else:
        missed=x.new_empty((len(x),0))
        missing_down=x.new_empty((x.shape[-1],0),dtype=torch.float32)
    # Use the complete teacher projection for the same post-attention input.
    gd,ud,dd=(a.to(device) for a in dense)
    target=F.linear(layer.mlp.act_fn(F.linear(x,gd))*F.linear(x,ud),dd).float()
    return h.float(),y.float(),missed.float(),target,live,missing_down,gain,eps


def directional(h,y,w,g,eps,residual):
    width=y.shape[-1]
    r2=y.square().mean(-1,keepdim=True)+eps
    projection=(y @ w)/(width*r2)
    gain2=g.square()
    gram=(w.square()*gain2[:,None]).sum(0)
    angular=(gram-2*projection*((y*gain2) @ w)+projection.square()*(y.square()*gain2).sum(-1,keepdim=True)).clamp_min(0)
    self_energy=h.square()*angular/r2
    e=residual*g*r2.rsqrt()
    cross=h*((e @ w)-projection*(e*y).sum(-1,keepdim=True))
    return self_energy,2*cross


def reductions(x,segments):
    return torch.stack([x[s].mean(0) for s in segments])


def segments(trace):
    lengths=[len(row[0]) for row in trace]
    endpoints=[0]
    for n in lengths:
        endpoints.append(endpoints[-1]+n)
    return [slice(a,b) for a,b in zip(endpoints[:-1],endpoints[1:],strict=True)]


def options(trace,dense,coordinates,layer):
    retained, missing = coordinates
    h,y,m,target,live,absent,gain,eps=vectors(trace,dense,missing,layer)
    chunks=segments(trace)
    start=normal(y,gain,eps)
    teacher=normal(target,gain,eps)
    self_loss,cross=directional(h,y,live,gain,eps,start-teacher)
    pure=reductions(self_loss,chunks).amax(0).argsort(stable=True)[:2*PACKET]
    signed=reductions(self_loss-cross,chunks).amax(0).argsort(stable=True)[:2*PACKET]
    del self_loss,cross
    empty=pure[:0]
    before=reductions((start-teacher).square().mean(1),chunks)
    outputs={r:[] for r in ROLES}

    def add(role, removed, restored, y_restored, net, swaps):
        xd=y_restored-h[:,removed] @ live[:,removed].T if len(removed) else y_restored
        result=normal(xd,gain,eps)
        local=reductions((result-start).square().mean(1),chunks)
        teacher_error=reductions((result-teacher).square().mean(1),chunks)
        cost=float((teacher_error-before).amax()) if role==ROLES[1] else float(local.amax())
        outputs[role].append({"removed": retained[removed.cpu()].tolist(),"restored":missing[restored.cpu()].tolist(),
                              "net":net,"swaps":swaps,"cost":cost,"old_error":before.tolist(),
                              "teacher_error":teacher_error.tolist(),"change_from_parent":local.tolist()})

    for k in range(3):
        add(ROLES[0],pure[:k*PACKET],empty,y,k,0)
        add(ROLES[1],signed[:k*PACKET],empty,y,k,0)
    if len(missing)>=PACKET:
        energy,corr=directional(m,y,absent,gain,eps,start-teacher)
        restore=reductions(energy+corr,chunks).amax(0).argsort(stable=True)[:PACKET]
        updated=y+m[:,restore] @ absent[:,restore].T
        energy,corr=directional(h,updated,live,gain,eps,normal(updated,gain,eps)-teacher)
        drops=reductions(energy-corr,chunks).amax(0).argsort(stable=True)[:3*PACKET]
        for k in range(3):
            add(ROLES[1],drops[:(k+1)*PACKET],restore,updated,k,1)
    return outputs


def choose(layer_options,role):
    table={(0,0):(0.,())}
    for choices in layer_options:
        next_table={}
        for (net,swaps),(cost,history) in table.items():
            for j,row in enumerate(choices[role]):
                key=net+row["net"],swaps+row["swaps"]
                if key[0]>NET or key[1]>MAX_SWAP:
                    continue
                trial=cost+row["cost"]
                if key not in next_table or trial<next_table[key][0]:
                    next_table[key]=trial,(*history,j)
        table=next_table
    _,(score,result)=min((k,x) for k,x in table.items() if k[0]==NET) if role==ROLES[0] else min(
        ((k,x) for k,x in table.items() if k[0]==NET),key=lambda pair:(pair[1][0],pair[0][1]))
    return score,{i:opts[role][j] for i,(opts,j) in enumerate(zip(layer_options,result,strict=True))
                  if opts[role][j]["removed"]}


def make_replacements(model, dense, coordinates, selected):
    result={}
    widths=[]
    for i,layer in enumerate(model.model.layers):
        retained,_=coordinates[i]
        if i not in selected:
            widths.append(len(retained))
            continue
        row=selected[i]
        live=(set(retained.tolist())-set(row["removed"]))|set(row["restored"])
        inds=torch.tensor(sorted(live))
        widths.append(len(inds))
        for j,(s,w) in enumerate(zip(PROJECTIONS,dense.layer(i),strict=True)):
            result[f"model.layers.{i}.mlp.{s}_proj.weight"]=(w[inds] if j<2 else w[:,inds]).contiguous()
    if sum(len(coordinates[i][0])-w for i,w in enumerate(widths))!=NET*PACKET:
        raise ValueError("Wrong physical net FFN deletion budget")
    return result,widths


def check(model,dense,coordinates,selected,trace):
    outputs={}
    for i,row in selected.items():
        kept,missing=coordinates[i]
        h,y,m,target,live,absent,g,eps=vectors(trace[i],dense.layer(i),missing,model.model.layers[i])
        remove=torch.searchsorted(kept,torch.tensor(row["removed"])).to(h.device)
        restore=torch.searchsorted(missing,torch.tensor(row["restored"],dtype=torch.long)).to(h.device)
        effect=y-h[:,remove] @ live[:,remove].T
        if len(restore):
            effect=effect+m[:,restore] @ absent[:,restore].T
        ref=normal(target,g,eps)
        old=normal(y,g,eps)
        pred=normal(effect,g,eps)
        slices=segments(trace[i])
        outputs[str(i)]={"parent":reductions((old-ref).square().mean(1),slices).tolist(),
                         "child":reductions((pred-ref).square().mean(1),slices).tolist(),
                         "change":reductions((pred-old).square().mean(1),slices).tolist()}
    return outputs


def build(model,plan):
    since=perf_counter()
    fit,docs=capture(model,plan["fit"],range(64))
    with ExitStack() as stack:
        dense=DenseRows(stack)
        coords={}
        costs=[]
        for i,layer in enumerate(model.model.layers):
            weights=dense.layer(i)
            coords[i]=native_coordinates(layer.mlp,weights)
            costs.append(options(fit.pop(i),weights,coords[i],layer))
            if (i+1)%8==0:
                print("Planned exact-coordinate teacher residual options through",i+1,flush=True)
        plans={r:choose(costs,r) for r in ROLES}
        shared.save(REPORT/"construction_selection.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                        "roles":{r:{"objective":v,"layers":rows} for r,(v,rows) in plans.items()}})
        touched=sorted({i for _,rows in plans.values() for i in rows})
        probe,probe_docs=capture(model,plan["check"],touched)
        artifacts={}
        for role,(objective,selection) in plans.items():
            audit=check(model,dense,coords,selection,probe)
            changed,widths=make_replacements(model,dense,coords,selection)
            with patch.multiple(exporter,PARENT=PARENT,OUT=OUT,ROLE=role):
                artifact=exporter.export(plan,changed,widths)
            artifacts[role]={**artifact,"objective":objective,"widths":widths,"layers":selection,
                             "check":audit,"cut":sum(len(r["removed"]) for r in selection.values()),
                             "restored":sum(len(r["restored"]) for r in selection.values())}
            del changed
        shared.save(REPORT/"construction.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                                                  "roles":artifacts,"fit_documents":docs,"check_documents":probe_docs,
                                                  "candidate_layer_options":costs,"elapsed_seconds":perf_counter()-since})


@contextmanager
def physical_variant(model,role,receipt,plan):
    changed=receipt["changed_tensors"]
    undo=[]
    for s in changed:
        _,_,i,_,attribute,_=s.split(".")
        mlp=model.model.layers[int(i)].mlp
        undo.append((mlp,attribute,getattr(mlp,attribute),mlp.intermediate_size))
    try:
        with patch.multiple(exporter,OUT=OUT,ROLE=role):
            exporter.install_saved(model,changed,receipt["widths"],plan)
        yield
    finally:
        for mlp,key,module,width in undo:
            setattr(mlp,key,module)
            mlp.intermediate_size=width


@torch.inference_mode()
def run(plan,devices):
    model=anchors.load(PARENT,devices)
    print("Accepted rank1280 FFN and original logical vocabulary resident",flush=True)
    receipt_path=REPORT/"construction.json"
    tok=Tokenizer.from_file(str(PARENT/"tokenizer.json"))
    scoring=base.read(shared.REPORT/"protocol.json")
    with shared.olmo_layer_rope(model):
        if not receipt_path.exists():
            build(model,plan)
        rec=base.read(receipt_path)
        if rec["protocol_sha256"]!=shared.sha256(REPORT/"protocol.json") or any(
                r["manifest_sha256"]!=shared.sha256(OUT/k/first.accepted.MANIFEST) for k,r in rec["roles"].items()):
            raise ValueError("The materialized physical artifacts changed")
        with patch.object(accepted,"REPORT",REPORT):
            for role in ROLES:
                if not (REPORT/role/"admission.json").exists():
                    with physical_variant(model,role,rec["roles"][role],plan):
                        accepted.native_development(model,role,tok,scoring)
        deltas={}
        for t in (*shared.TASKS,"fresh_c4"):
            rel=Path("fresh_c4.jsonl") if t=="fresh_c4" else Path("development")/f"{t}.jsonl"
            deltas[t]={role:shared.compare(PARENT_REPORT/rel,REPORT/role/rel) for role in ROLES}
            deltas[t]["signed_vs_unsigned"]=shared.compare(REPORT/ROLES[0]/rel,REPORT/ROLES[1]/rel)
        shared.save(REPORT/"paired_development.json",deltas)
        selected=next((r for r in ROLES[::-1] if base.read(REPORT/r/"admission.json")["admitted"]),None)
        selection=REPORT/"selection.json"
        if selection.exists() and base.read(selection)["role"]!=selected:
            raise ValueError("The selected arm cannot change after reading independent data")
        shared.save(selection,{"role":selected,"precedence":ROLES[::-1],"after_development_only":True})
        if selected and not (REPORT/selected/"holdout.json").exists():
            with physical_variant(model,selected,rec["roles"][selected],plan),patch.object(shared,"REPORT",REPORT):
                held=shared.evaluate(model,tok,scoring,selected,"holdout")
            shared.save(REPORT/selected/"holdout.json",held)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    held=base.read(REPORT/selected/"holdout.json") if selected else {}
    independent=len(held)==3 and all(v["passes_2pct"] for v in held.values())
    utility=None
    if independent:
        gate=REPORT/selected/"original_utility/quality_gate_decisions.json"
        if not gate.exists():
            with patch.multiple(accepted.prior.reference,REPORT=REPORT,OUT=OUT):
                accepted.prior.reference.utility([selected],devices)
        utility=base.read(gate)[selected]["qualification"]
    shared.save(REPORT/"outcome.json",{"selected":selected,"holdout_opened":bool(selected),
                                      "independent_pass":independent,"original_utility":utility,"finished":True})
    print("All eligible gates finished",selected,independent,utility,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for i in (5,6):
            f=stack.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices=[torch.device("cuda:5"),torch.device("cuda:6")]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices),devices)
