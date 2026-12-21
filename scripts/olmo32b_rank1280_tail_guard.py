"""Shorten the accepted rank-1515 output head and protect rare FIT responses."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import olmo32b_rare_output_joint_complement as prior
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F


base, shared, first, anchors, witnesses = prior.base, prior.shared, prior.first, prior.anchors, prior.witnesses
REPORT = anchors.REPORT / "nested_rank1280_guard"
OUT = anchors.OUT / "nested_rank1280_guard"
PARENT = prior.OUT / prior.ROLES[0]
PARENT_REPORT = prior.REPORT / prior.ROLES[0]
ROLES = ("uniform_refit_1280","guarded_refit_1280")
RANK, WIDTH, TAIL, HIGH_ROWS, PEAKS = 1280,5120,8192,128,16
RIDGE, TRUST = 1.0,.1
TARGET = 30_805_942_528


def freeze(devices):
    old=base.read(prior.REPORT/"protocol.json")
    manifest=base.read(PARENT/first.accepted.MANIFEST)
    accepted=base.read(PARENT_REPORT/"original_utility/quality_gate_decisions.json")[prior.ROLES[0]]
    if (old["rank"]!=1515 or accepted["qualification"]!="pass" or
            manifest["physical_parameters"]-(1515-RANK)*(WIDTH+TAIL)!=TARGET or len(old["tail"])!=TAIL):
        raise ValueError("The admitted rank-1515 source or fixed intermediate budget changed")
    refs=(Path(__file__),Path(prior.__file__),Path(anchors.__file__),Path(first.__file__),
          PARENT/first.accepted.MANIFEST,PARENT/"overlay.json",PARENT/"tokenizer.json",
          prior.REPORT/"protocol.json",prior.REPORT/"construction.json",
          PARENT_REPORT/"original_utility/quality_gate_decisions.json",first.PARENT/first.accepted.MANIFEST,
          shared.REPORT/"protocol.json",first.accepted.GLOBAL/"protocol.json",
          first.accepted.GLOBAL/"teacher"/"fresh_c4.jsonl",PARENT_REPORT/"fresh_c4.jsonl",
          *(PARENT_REPORT/"development"/f"{task}.jsonl" for task in shared.TASKS))
    plan={"devices":list(map(str,devices)),"roles":ROLES,"source_rank":1515,"rank":RANK,
          "physical_parameters":TARGET,"tail":old["tail"],"fit":old["fit"],"check":old["check"],
          "protected_tail_limit":HIGH_ROWS,"peaks_per_fit_domain":PEAKS,"ridge":RIDGE,"metric_trust_ratio":TRUST,
          "basis":"Retain the dominant nested 1280 columns of the admitted ascending whitened PCA basis, "
                  "already rounded to BF16. Use the same four exact ancestors, gains, input and physical body.",
          "control":"Refit all existing compressed residual rows by least squares against the exact dense output "
                    "rows and the retained rounded basis in the original FIT covariance metric.",
          "risk":"Rank rows on prior FIT by positive increase in native squared true-logit error relative to "
                 "the qualified 1515 reader, weighted by the square root of the complete-head posterior. "
                 "Use stable top 128 rows and the 16 highest weighted truncation-disagreement states per domain.",
          "guard":"Solve a small weighted ridge problem for the selected old reader-logit targets with a "
                  "white-metric trust radius of 10% of the original coefficient response. After BF16 rounding, "
                  "retain a proposed row only when both original FIT domains improve teacher-posterior-weighted "
                  "native logit squared error. Refit the usual mass bias. Historical TRAIN CHECK is diagnostic only.",
          "admission":"Both arms receive original development and generation gates. Precedence is fixed: "
                      "admit guarded if its three development gates pass, else uniform if it passes. "
                      "Open only the chosen model's original three independent text panels. "
                      "Only after all pass, run original complete general utility. No independent data enters selection.",
          "source_sha256":{str(path):shared.sha256(path) for path in refs}}
    lock=REPORT/"protocol.json"
    if lock.exists():
        if base.read(lock)!=plan:
            raise ValueError("This rank-1280 construction is already frozen")
    else:
        shared.save(lock,plan)
    return plan


def fields(parent, basis, coefficient, bias):
    return {"lm_head.weight":parent.weight.detach(),"lm_head.basis":basis,
            "lm_head.coefficients":coefficient,"lm_head.anchor_gains":parent.anchor_gains.detach(),
            "lm_head.bias":bias}


def calibrated(parent,basis,coef,frames,z,true):
    tensors=fields(parent,basis,coef,torch.zeros_like(parent.bias))
    before=anchors.AnchoredReadout(tensors,parent.logical_rows,parent.ancestors)
    moments=anchors.moments(frames,z,true,before)
    tensors["lm_head.bias"]=first.correction(moments)[first.ROLES[1]]
    return tensors, anchors.AnchoredReadout(tensors,parent.logical_rows,parent.ancestors)


def response(model, frames, tail, basis, parent, uniform):
    measured={}
    for domain, hidden in frames.items():
        rows=[]
        for x in hidden.split(192):
            complete=model.lm_head(x).float()
            z=complete.logsumexp(-1)
            target=complete.index_select(-1,tail)
            p=(target-z[:,None]).exp()
            previous=parent(x).float().index_select(-1,tail)
            current=uniform(x).float().index_select(-1,tail)
            rows.append((target,p,previous,current,z,F.linear(x,basis)))
        measured[domain]=tuple(torch.cat(values) for values in zip(*rows,strict=True))
    return measured


def guarded(model,parent,basis,uniform,chol,kept,frames,tail,measured):
    risks=[]
    for true,p,orig,current,_,_ in measured.values():
        loss=((true-current).square()-(true-orig).square()).clamp_min(0)
        weight=p.sqrt()
        risks.append((weight*loss).sum(0)/weight.sum().clamp_min(1e-20))
    row_risk=torch.stack(risks).mean(0)
    high=row_risk.argsort(descending=True,stable=True)[:HIGH_ROWS]
    contributions=[]
    for true,p,orig,current,_,z in measured.values():
        target=orig[:,high]-current[:,high]
        w=p[:,high].sqrt()
        rank=(w*target.square()).T.contiguous()
        selected=rank.topk(PEAKS,dim=1).indices
        rows=torch.arange(len(high),device=high.device)[:,None]
        weights=w.T[rows,selected]
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-20)/len(measured)
        contributions.append((z[selected].float(),target.T[rows,selected],weights))
    x,y,w=(torch.cat(bits,1) for bits in zip(*contributions,strict=True))
    support=x.shape[1]
    hinv=torch.cholesky_solve(x.flatten(0,1).T.contiguous(),chol).T.reshape(len(high),support,RANK)
    system=x @ hinv.transpose(1,2)
    system.diagonal(dim1=1,dim2=2).add_(RIDGE/w.clamp_min(1e-9))
    alpha=torch.linalg.solve(system,y[...,None]).squeeze(-1)
    difference=(alpha[...,None]*hinv).sum(1)
    before=uniform.coefficients[high].float()
    trust=(TRUST*(before@kept).norm(dim=-1)/(difference@kept).norm(dim=-1).clamp_min(1e-10)).clamp(max=1)
    proposed=uniform.coefficients.detach().clone()
    proposed[high]=(before+difference*trust[:,None]).bfloat16()
    shadow=anchors.AnchoredReadout(fields(parent,basis,proposed,uniform.bias),parent.logical_rows,parent.ancestors)
    accepted=torch.ones(len(high),dtype=torch.bool,device=high.device)
    diagnostics={}
    for domain,(true,p,_,current,_,_) in measured.items():
        logits=torch.cat([shadow(h).float().index_select(-1,tail[high]) for h in frames[domain].split(192)])
        error_old=((current[:,high]-true[:,high]).square()*p[:,high].sqrt()).sum(0)
        error_new=((logits-true[:,high]).square()*p[:,high].sqrt()).sum(0)
        accepted &= error_new<error_old
        diagnostics[domain]={"proposed_better":int((error_new<error_old).sum()),"fit_risk":float(error_old.sum()),
                             "candidate_risk":float(error_new.sum())}
    proposed[high[~accepted]]=uniform.coefficients[high[~accepted]]
    changed=(proposed!=uniform.coefficients).any(1)
    return proposed, {"guard_domain":diagnostics,"proposed_ids":tail[high].tolist(),
                      "guarded_ids":tail[high[accepted]].tolist(), "changed_ids":tail[changed].tolist(),
                      "trust_capped":int((trust<1).sum()),"risk_max":float(row_risk.max())}


def build(plan,model,device):
    started=perf_counter()
    parent=witnesses.stored_head(PARENT,device)
    tail=torch.tensor(plan["tail"],device=device)
    if parent.basis.shape!=(1515,WIDTH) or not parent.logical_rows.argsort()[-TAIL:].equal(tail):
        raise ValueError("The accepted source no longer has the canonical nested exact references")
    frames,_=first.capture(model,plan["fit"])
    true=model.lm_head.weight[tail]
    factor=torch.linalg.cholesky(anchors.metric(frames))
    base_components=(parent.weight[parent.ancestors].float()*parent.anchor_gains.float()[:,:,None]).sum(1)
    residual=(true.float()-base_components) @ factor
    basis=parent.basis[-RANK:].detach().contiguous()
    kept=basis.float() @ factor
    chol=torch.linalg.cholesky(kept @ kept.T)
    coef=torch.cholesky_solve((residual @ kept.T).T,chol).T.bfloat16().contiguous()
    _,z=first.posterior(frames,model.lm_head.weight)
    base_values,control=calibrated(parent,basis,coef,frames,z,true)
    fit=response(model,frames,tail,basis,parent,control)
    revised,witness=guarded(model,parent,basis,control,chol,kept,frames,tail,fit)
    del fit
    guarded_values,candidate=calibrated(parent,basis,revised,frames,z,true)
    proven={ROLES[0]:base_values,ROLES[1]:guarded_values}
    metadata=base.read(first.PARENT/first.accepted.MANIFEST)
    receipts={}
    loaded={"admitted_1515":parent}
    for name,values in proven.items():
        physical=metadata["physical_parameters"]-model.lm_head.weight.numel()+sum(t.numel() for t in values.values())
        if physical!=TARGET or any(t.dtype!=torch.bfloat16 or not t.isfinite().all() for t in values.values()):
            raise ValueError("The rank-1280 factors do not match the physical BF16 budget")
        with patch.object(first,"OUT",OUT):
            receipts[name]=first.export(name,metadata,values,torch.cat((parent.logical_rows,parent.ancestors.flatten())).int(),
                                        physical)
        read=loaded[name]=witnesses.stored_head(OUT/name,device)
        for key,tensor in values.items():
            value=getattr(read,key.rsplit(".",1)[1])
            if not value.view(torch.int16).equal(tensor.view(torch.int16)):
                raise ValueError(f"Physical native readout tensor did not round trip {key}")
        if not read.logical_rows.equal(parent.logical_rows) or not read.ancestors.equal(parent.ancestors):
            raise ValueError("Exact ancestor mappings changed")
        print("Strict rank1280 readout reload",name,physical,flush=True)
    witness["guarded_changed_rows"]=len(witness["changed_ids"])
    checked,_=first.capture(model,plan["check"])
    diagnostics=prior.untouched_native_check(model,checked,loaded,tail)
    shared.save(REPORT/"construction.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                                            "roles":receipts,"fit_protection":witness,
                                            "train_check":diagnostics,"build_seconds":perf_counter()-started,
                                            "fit_inputs":sum(map(len,frames.values())),
                                            "check_inputs":sum(map(len,checked.values()))})
    print("Guarded existing BF16 rows",witness["guarded_changed_rows"],flush=True)


def native_development(model,role,tokenizer,scoring):
    dest=REPORT/role
    dest.mkdir(exist_ok=True)
    case={"mask":base.read(first.PARENT/first.accepted.MANIFEST)["tail_ids"],
          "fresh":base.read(first.accepted.GLOBAL/"protocol.json")["fresh"]}
    generated=first.work.generation_check(model,case)
    parity=(generated["native"]==generated["repeated_without_cache"] and
            generated["complete_id_count"]==len(tokenizer.get_vocab()))
    shared.save(dest/"generation.json",generated)
    with patch.object(shared,"REPORT",REPORT),patch.object(first.work,"REPORT",REPORT):
        development=shared.evaluate(model,tokenizer,scoring,role,"development")
        first.work.fresh_results(model,case,role)
    fresh=shared.compare(first.accepted.GLOBAL/"teacher/fresh_c4.jsonl",dest/"fresh_c4.jsonl")
    eligible=parity and all(v["passes_2pct"] for v in development.values()) and fresh["paired_ratio_95ci"][1]<=1.02
    shared.save(dest/"admission.json",{"native_parity":parity,"development":development,"fresh":fresh,"admitted":eligible})
    print(role,"development admitted",eligible,flush=True)


@torch.inference_mode()
def run(plan,devices):
    built=REPORT/"construction.json"
    selected_path=REPORT/"selection.json"
    outcome=REPORT/"outcome.json"
    if outcome.exists() and base.read(outcome).get("finished"):
        print("The frozen candidate-selection and evaluation already finished",flush=True)
        return
    if built.exists():
        check=base.read(built)
        if check["protocol_sha256"]!=shared.sha256(REPORT/"protocol.json") or any(
                check["roles"][role]["manifest_sha256"]!=shared.sha256(OUT/role/first.accepted.MANIFEST) for role in ROLES):
            raise ValueError("The sealed rank-1280 builds changed")
    if selected_path.exists():
        selected=base.read(selected_path)["role"]
    else:
        selected=None
    if not selected or not (REPORT/selected/"holdout.json").exists():
        with patch.object(first.multi,"ROLE","static_refit"):
            model=first.multi.load_multi(first.PARENT,devices)
        tokenizer=Tokenizer.from_file(str(first.PARENT/"tokenizer.json"))
        scoring=base.read(shared.REPORT/"protocol.json")
        print("Strict ranked source body and uncompressed readout loaded",flush=True)
        with shared.olmo_layer_rope(model):
            if not built.exists():
                build(plan,model,devices[0])
            for role in ROLES:
                if (REPORT/role/"admission.json").exists():
                    continue
                model.set_output_embeddings(witnesses.stored_head(OUT/role,devices[0]))
                if sum(v.numel() for v in model.parameters())!=TARGET:
                    raise ValueError("The loaded evaluation model violates the physical budget")
                native_development(model,role,tokenizer,scoring)
            pairs={}
            for task in (*shared.TASKS,"fresh_c4"):
                rel=Path("fresh_c4.jsonl") if task=="fresh_c4" else Path("development")/f"{task}.jsonl"
                pairs[task]={"guarded_vs_uniform":shared.compare(REPORT/ROLES[0]/rel,REPORT/ROLES[1]/rel),
                             **{f"{role}_vs_parent":shared.compare(PARENT_REPORT/rel,REPORT/role/rel) for role in ROLES}}
            shared.save(REPORT/"paired_development.json",pairs)
            decision=next((role for role in ROLES[::-1] if base.read(REPORT/role/"admission.json")["admitted"]),None)
            if selected_path.exists() and selected!=decision:
                raise ValueError("The earlier development selection cannot change after holdout access")
            selected=decision
            shared.save(selected_path,{"role":selected,"selection":"Predeclared guarded precedence, then uniform",
                                       "admission_sha256":{role:shared.sha256(REPORT/role/"admission.json") for role in ROLES}})
            if selected and not (REPORT/selected/"holdout.json").exists():
                model.set_output_embeddings(witnesses.stored_head(OUT/selected,devices[0]))
                with patch.object(shared,"REPORT",REPORT):
                    held=shared.evaluate(model,tokenizer,scoring,selected,"holdout")
                shared.save(REPORT/selected/"holdout.json",held)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    complete=False
    if selected:
        held=base.read(REPORT/selected/"holdout.json")
        complete=len(held)==3 and all(v["passes_2pct"] for v in held.values())
    if complete:
        utility=REPORT/selected/"original_utility"/"quality_gate_decisions.json"
        if not utility.exists():
            with patch.multiple(prior.reference,REPORT=REPORT,OUT=OUT):
                prior.reference.utility([selected],devices)
        verdict=base.read(utility)[selected]["qualification"]
    else:
        verdict=None
    shared.save(outcome,{"selected":selected,"holdout_opened":selected is not None,
                         "independent_pass":complete,"original_utility":verdict,"finished":True})
    print("Finished all required gates",selected,complete,verdict,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices",type=int,nargs=2,default=(5,6))
    args=cli.parse_args()
    if set(args.devices)!={5,6}:
        cli.error("This experiment owns CUDA devices 5 and 6")
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for i in sorted(args.devices):
            handle=locks.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
            fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices=[torch.device(f"cuda:{i}") for i in args.devices]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices),devices)
