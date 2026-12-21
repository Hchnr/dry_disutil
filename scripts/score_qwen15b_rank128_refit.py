"""Fit one rank128 tail on the verified Qwen late-FFN checkpoint."""

import argparse
import csv
import gc
import math
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from eval_qwen15b_retied_tail_followup import baseline_inputs
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import save_file
from score_qwen15b_asymmetric_vocabulary import OLMO, PCA, REPORT as ASYMMETRIC, fresh_c4
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_late_ffn_exchange import ARM as CONTROL, REPORT as LATE
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal
from score_qwen15b_rank512_fisher import REPORT as FISHER, check_files, install_link
from score_qwen15b_rank512_target_pca import CAUSAL, EXACT, EXCHANGE, PRIOR, SIZE, TEACHER, WINDOW, old_training
from score_qwen15b_retied_output_tail import ARM as RETIED_ROLE, RADIUS, REPORT as RETIED
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy, linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = PRIOR.parent / "qwen15b_rank128_late_ffn_refit"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_rank128_late_ffn_refit")
ARM = "rank128_refit_late_ffn"
RANK, OLD_RANK, WIDTH, ROWS = 128, 432, 1536, 25570
PARAMETERS, OLD = 1496810752, 1505050976
MORE_OLMO = tuple(PRIOR.parent/f"olmo3_vocab_tail_{x}" for x in ("parent","parent_metric","attention_metric"))


def freeze(args):
    late=read(LATE/"plan.json")
    strong=read(LATE/"construction.json")
    retied=read(RETIED/"plan.json")
    asym=read(ASYMMETRIC/"plan.json")
    fisher=read(FISHER/"plan.json")
    control=Path(late["work"])/CONTROL
    tok=Tokenizer.from_file(str(control/"tokenizer.json"))
    web,causal,pca=(read(path/"plan.json") for path in (EXCHANGE,CAUSAL,PCA))
    train=old_training(web,tok)
    if any(token_hash(doc)!=late["training_only"][k]["token_sha256"] for k,doc in train.items()):
        raise ValueError("The already registered training-only contexts changed")
    more=[row for path in (RADIUS,*MORE_OLMO) for row in read(path/"plan.json")["fresh"]["records"]]
    known=fisher["fresh_c4"]["records"]+asym["fresh_c4"]["records"]+retied["fresh_c4"]["records"]+late["fresh_c4"]["records"]+more
    blind,batches_=fresh_c4({**fisher,"fresh_c4":{"records":known}},pca,web,causal,tok)
    for r in blind["records"]:
        r["id"]=r["id"].replace("asymmetric","rank128-refit")
    testing=[(name.replace("asymmetric","rank128-refit"),tokens) for name,tokens in batches_]
    files=[Path(__file__),*[p/"plan.json" for p in (LATE,RETIED,ASYMMETRIC,FISHER,PCA,EXCHANGE,CAUSAL,OLMO,RADIUS,*MORE_OLMO)],
           LATE/"construction.json",LATE/"confirmation/per_document.csv",LATE/"confirmation/decisions.json",
           LATE/"general_quality/quality_gate_decisions.json",
           EXACT/"construction.json",Path("scripts/score_qwen15b_rank512_target_pca.py"),
           Path("scripts/score_qwen15b_asymmetric_vocabulary.py"),Path("scripts/eval_qwen15b_retied_tail_followup.py"),
           Path("scripts/score_qwen15b_multilingual_ffn.py"),Path("src/drydistill/eval_score.py"),
           Path("src/drydistill/width_search.py"),Path("src/drydistill/qwen_vocab_subspace.py"),
           Path("scripts/report_query_frontier.py")]
    official=read(LATE/"general_quality/quality_gate_decisions.json")
    if official[CONTROL]["qualification"]!="pass" or strong["rank"]!=OLD_RANK or strong["parameters"]!=OLD:
        raise ValueError("Starting checkpoint must be the prior full-utility rank432 late-FFN artifact")
    return {**{k:late[k] for k in ("source","source_sha256","teacher_parameters","training_only",
                  "weights_for_domain","factorial_inputs","comparison_cache","original_rank512_raw_scores","old_hard_C4")},
            **{k:retied[k] for k in ("exact_prototypes","exact_prototypes_files")},
            "work":str(args.work),"device":args.device,"parameters":{ARM:PARAMETERS,CONTROL:OLD},
            "control_path":str(control),"control_files":strong["files"][CONTROL],"fresh_c4":blind,"settings":SETTINGS,
            "recipe":{"old_rank":OLD_RANK,"new_rank":RANK,"remaining_tail_rows":ROWS,"exact_share_restored_rows":1694,
                      "new_text_positions":0,"replayed_context_positions":7168,"backpropagation":False,
                      "physical_elements_saved":(OLD_RANK-RANK)*(ROWS+WIDTH),
                      "objective":"Uncentered hidden covariance G on actual current rank432 late-FFN last normalized hidden, "
                          "H=.5G+.5*trace(G)/1536*I. For each fixed tail prototype, p is full teacher LM head mean probability on "
                          "those exact same hidden states over all logical aliases, t target frequency. "
                          "w=1+sqrt(151936*(p+t)); solve rank128 weighted two-sided Frobenius objective by one eigensolve. "
                          "Balance coefficient/basis direction scales and save both in BF16. "
                          "Compare same-rank direct truncation only as an isolated static weight comparator.",
                      "source_ffn":"Preserve all body weights, including newly restored late 94 FFN channels, byte for byte"},
            "decision":{"both_strict_c4_teacher_upper_pct_max":2,"each_six_old_teacher_upper_pct_max":2,
                        "then_original_utility":True,"active_larger_budget_control":"paired effect only"},
            "references":{str(f):sha256(f) for f in files}},train,testing


@torch.inference_mode()
def build(args,plan,training):
    start=Path(plan["control_path"])
    source=Path(plan["source"])
    exact=Path(plan["exact_prototypes"])
    check_files(start,plan["control_files"])
    check_files(source,plan["source_sha256"])
    check_files(exact,plan["exact_prototypes_files"])
    device=args.device
    base=model_for(args,CONTROL)
    head=base.lm_head
    info=read(start/"mapping.json")
    if head.basis.shape!=(OLD_RANK,WIDTH) or head.coefficients.shape!=(ROWS,OLD_RANK) or len(
            info["restored_input_output_old_low_rank_ids"])!=1694:
        raise ValueError("The exact vocab union or original FFN+rank432 representation changed")
    if (OLD_RANK-RANK)*(ROWS+WIDTH)!=OLD-PARAMETERS:
        raise ValueError("The declared parameter exchange count is inconsistent")
    exact_info=read(exact/"mapping.json")
    proto=torch.tensor(exact_info["tail_to_prototype"],device=device)
    selected=torch.tensor(info["subspace_original_physical_ids"],device=device)
    with safe_open(exact/"model.safetensors",framework="pt") as sf:
        vectors=sf.get_slice(EMBED)[:].index_select(0,selected.cpu()).to(device)
    with safe_open(source/"model.safetensors",framework="pt") as sf:
        dense=sf.get_tensor(EMBED).to(device)
    counts=int(proto.max())+1
    representative=torch.full((counts,),SIZE,device=device,dtype=torch.long)
    representative.scatter_reduce_(0,proto,torch.arange(SIZE,device=device),reduce="amin")
    if not vectors.view(torch.int16).equal(dense[representative[selected]].view(torch.int16)):
        raise ValueError("The current low-rank source rows must exactly match teacher prototypes")
    gram=torch.zeros(WIDTH,WIDTH,device=device)
    full_prob=torch.zeros(counts,device=device)
    full_target=torch.zeros_like(full_prob)
    indices=torch.full((counts,),-1,device=device,dtype=torch.long)
    indices[selected]=torch.arange(ROWS,device=device)
    snapshot=[]
    domains={}
    for domain,windows in training.items():
        n=sum(len(ids)-1 for ids in windows)
        alpha=plan["weights_for_domain"][domain]/n
        hits=0
        for doc in windows:
            ids=torch.tensor(doc,device=device)
            h=base.model(input_ids=ids[None],use_cache=False).last_hidden_state[0,:-1].contiguous()
            hf=h.float()
            gram.addmm_(hf.T,hf,alpha=alpha)
            p=linear(h,dense).float().softmax(-1).sum(0)
            full_prob.scatter_add_(0,proto,alpha*p)
            targets=proto[ids[1:]]
            full_target+=alpha*torch.bincount(targets,minlength=counts)
            hits+=int(indices[targets].ge(0).sum())
            snapshot.append((domain,h,ids[1:]))
        domains[domain]={"training_positions":n,"low_rank_targets":hits}
        print("Rank128 fit actual source frozen hidden",domain,n,hits,flush=True)
    weights=1+(SIZE*(full_prob[selected]+full_target[selected])).sqrt()
    metric=.5*gram+.5*gram.diagonal().mean()*torch.eye(WIDTH,device=device)
    lower=torch.linalg.cholesky(metric)
    x=vectors.float()@lower
    z=weights.sqrt()[:,None]*x
    eigval,eigen=torch.linalg.eigh(z.T@z)
    v=eigen[:,-RANK:].contiguous()
    c=x@v
    b=torch.linalg.solve_triangular(lower.T,v,upper=True).T.contiguous()
    ratio=(b.square().mean(1).sqrt()/c.square().mean(0).sqrt()).sqrt()
    c,b=(c*ratio).to(torch.bfloat16),(b/ratio[:,None]).to(torch.bfloat16)

    def weighted_error(coefficient,basis):
        residual=(vectors.float()-coefficient.float()@basis.float())@lower
        return float((weights[:,None]*residual.square()).sum()/z.square().sum())

    study={"weighted_error_prior_rank432":weighted_error(head.coefficients,head.basis),
           "static_same_rank_truncation_weight_error":weighted_error(head.coefficients[:,-RANK:],head.basis[-RANK:]),
           "weighted_bf16_fit_rank128":weighted_error(c,b),
           "fp32_rank128_optimum":float(eigval[:-RANK].sum()/eigval.sum()),
           "tail_training":domains,"training_same_hidden":{"define":"conditional BF16 full output only; no different input trajectory"}}
    trial=defaultdict(lambda:[0.,0.,0])
    for domain,h,ids in snapshot:
        clean=linear(h,head.weight)
        low=linear(linear(h,b),c)
        full=torch.cat((clean,low),dim=-1).index_select(1,head.logical_rows)
        metrics=trial[domain]
        metrics[0]+=float(cross_entropy(head(h).float(),ids,reduction="sum"))
        metrics[1]+=float(cross_entropy(full.float(),ids,reduction="sum"))
        metrics[2]+=len(ids)
    study["training_same_hidden"].update({d:{"positions":n,"old_nll":a/n,"new_nll":b_/n,
                                                  "change_ppl_percent":100*math.expm1((b_-a)/n)}
                                         for d,(a,b_,n) in trial.items()})
    save(args.report/"fit_audit.json",study)
    loc=args.work/ARM
    loc.mkdir(exist_ok=True)
    for name in (*ASSETS,"config.json"):
        shutil.copyfile(start/name,loc/name)
    target=loc/"model.safetensors"
    install_link(target,start/"model.safetensors")
    aux=loc/"vocabulary.safetensors"
    save_file({"basis":b.cpu(),"coefficients":c.cpu()},aux,metadata={"format":"pt"})
    fingerprint=sha256(args.report/"plan.json")
    mapping={k:v for k,v in info.items() if k!="rank_direction_interval"}
    save(loc/"mapping.json",{**mapping,"subspace_rank":RANK,"parameters":PARAMETERS,"plan_sha256":fingerprint,"factor_fit":ARM})
    with safe_open(target,framework="pt")as f,safe_open(aux,framework="pt")as terms:
        actual=sum(math.prod(handle.get_slice(key).get_shape())for handle in (f,terms)for key in handle.keys())
    del head,base,dense,snapshot
    gc.collect()
    torch.cuda.empty_cache()
    loaded=model_for(args,ARM)
    sample=torch.tensor(training["web"][0][:19],device=device)[None]
    logits=loaded(input_ids=sample,use_cache=True,logits_to_keep=1).logits
    v,h=loaded.get_input_embeddings(),loaded.lm_head
    if (actual!=PARAMETERS or sum(p.numel()for p in loaded.parameters())!=PARAMETERS or logits.shape!=(1,1,SIZE)
            or not logits.isfinite().all() or loaded.dtype!=torch.bfloat16
            or [layer.mlp.down_proj.in_features for layer in loaded.model.layers] != read(LATE/"construction.json")["ffn_actual_widths"]
            or not v.logical_rows.cpu().equal(torch.tensor(info["tail_to_prototype"]))
            or any(getattr(v,x)is not getattr(h,x) for x in ("weight","basis","coefficients"))
            or not b.view(torch.int16).equal(v.basis.detach().view(torch.int16))
            or not c.view(torch.int16).equal(v.coefficients.detach().view(torch.int16))):
        raise ValueError("The installed rank128 BF16 physical body or vocabulary differed")
    del loaded,h,v
    gc.collect()
    torch.cuda.empty_cache()
    result={"plan_sha256":fingerprint,"parameters":actual,"rank":RANK,"same_ffn_and_exact_vocab_file":hash_weight(target),
            "removed_factors_vs_rank432":OLD-PARAMETERS,"low_rank_rows":ROWS,"exact_shared_rows_retained":info["physical_size"],
            "fit_audit_sha256":sha256(args.report/"fit_audit.json"),
            "files":{ARM:{name:hash_weight(loc/name) for name in (*FILES,"vocabulary.safetensors")}}}
    save(args.report/"construction.json",result)
    print("Rank128 native physical",result,study,flush=True)
    return result


def confirm(args,plan,fresh):
    out=args.report/"confirmation"
    out.mkdir(exist_ok=True)
    prior=defaultdict(list)
    with (LATE/"confirmation/per_document.csv").open()as file:
        for r in csv.DictReader(file):
            if r["cohort"]!="fresh_c4":
                prior[r["cohort"]].append(r)
    cohorts=fixed_inputs(plan["factorial_inputs"])
    cohorts.pop("blind_c4")
    cohorts["fresh_c4"]=list(batches([s for n,ids in fresh for s in wiki_windows(n,ids,WINDOW)],SETTINGS["tokens_per_batch"]))
    cohorts["known_hard_c4"]=list(batches(list(baseline_inputs({**plan,"checkpoints":{
                    RETIED_ROLE:{"path":plan["control_path"]}}})),SETTINGS["tokens_per_batch"]))
    scored={}
    lock=sha256(args.report/"plan.json")
    for role in (TEACHER,CONTROL,ARM):
        file=args.work/f"{role}_confirm.json"
        if file.exists():
            value=read(file)
            if value["plan_sha256"]!=lock:
                raise ValueError("Changed frozen score source")
            scored[role]=value["scores"]
            continue
        model=load_checkpoint(Path(plan["source"]),args.device) if role==TEACHER else model_for(args,role)
        scored[role]={}
        for name,items in (cohorts if role==ARM else {"fresh_c4":cohorts["fresh_c4"]}).items():
            scored[role][name]=score_task(model,items,SETTINGS["logits_chunk"],True)
            print("Rank128 native score",role,name,len(scored[role][name]),flush=True)
        save(file,{"plan_sha256":lock,"scores":scored[role]})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    results,raw=[],[]
    for name,obs in scored[ARM].items():
        controls=({r:scored[r][name]for r in (TEACHER,CONTROL)} if name=="fresh_c4" else
                  {r:[{"id":v["id"],"tokens":int(v["tokens"]),"nll":float(v["teacher_nll"if r==TEACHER else "candidate_nll"])}
                      for v in prior[name]] for r in (TEACHER,CONTROL)})
        for r,ref in controls.items():
            check_rows(obs,ref)
            ppl,d,lo,hi=relative(obs,ref)
            results.append({"cohort":name,"reference":r,"documents":len(obs),"ppl":ppl,
                            "relative_percent":d,"lower":lo,"upper":hi})
        raw.extend({"cohort":name,"id":r["id"],"tokens":r["tokens"],"candidate_nll":r["nll"],
                    **{f"{k}_nll":v[i]["nll"]for k,v in controls.items()}}for i,r in enumerate(obs))
    csv_save(out/"summary.csv",results)
    csv_save(out/"per_document.csv",raw)
    ceiling={(r["cohort"],r["reference"]):r["upper"] for r in results}
    gates={"fresh_c4_teacher":ceiling[("fresh_c4",TEACHER)]<=2,"known_hard_c4_teacher":ceiling[("known_hard_c4",TEACHER)]<=2,
           "each_six_teacher":all(ceiling[(name,TEACHER)]<=2 for name in prior if name!="known_hard_c4")}
    save(out/"decisions.json",{**gates,"formal_original_open":all(gates.values()),
                             "summary_sha256":sha256(out/"summary.csv")})
    print("Rank128 strict gates",gates,flush=True)
    return all(gates.values())


def run(args):
    args.report.mkdir(exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    p,training,fresh=freeze(args)
    path=args.report/"plan.json"
    if path.exists()and read(path)!=p:
        raise ValueError("The fixed rank128 objective, entity and disjoint cohort have changed")
    if not path.exists():
        save(path,p)
    if args.action=="freeze":
        return
    check_files(Path(p["control_path"]),p["control_files"])
    install_link(args.work/CONTROL,Path(p["control_path"]))
    result=args.report/"construction.json"
    physical=read(result)if result.exists()else build(args,p,training)
    if physical["plan_sha256"]!=sha256(path):
        raise ValueError("Unmatched rank128 physical construction")
    check_files(args.work/ARM,physical["files"][ARM])
    if confirm(args,p,fresh):
        formal(args,{**p,"old_language":p["original_rank512_raw_scores"]},physical,[ARM])


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--report",type=Path,default=REPORT)
    cli.add_argument("--work",type=Path,default=WORK)
    cli.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    run(cli.parse_args())
