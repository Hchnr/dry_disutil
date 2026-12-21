"""Exchange one rank block for 94 actual late FFN rows at a fixed Qwen budget."""

import argparse
import csv
import gc
import math
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from eval_qwen15b_retied_tail_followup import REPORT as FOLLOWUP, baseline_inputs
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_anchored_ffn import REPORT as ANCHOR
from score_qwen15b_asymmetric_vocabulary import OLMO, PCA, REPORT as ASYMMETRIC, fresh_c4
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal
from score_qwen15b_rank512_fisher import REPORT as FISHER, check_files, install_link
from score_qwen15b_rank512_target_pca import CAUSAL, EXCHANGE, PRIOR, SIZE, TEACHER, WINDOW, old_training
from score_qwen15b_retied_output_tail import ARM as CONTROL, RADIUS, REPORT as RETIED
from score_qwen15b_vocab_subspace import ASSETS, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import linear, silu

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = PRIOR.parent / "qwen15b_late_ffn_exchange"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_late_ffn_exchange")
ARM = "rank432_late_ffn_restored"
RANK, WIDTH, LOW = 432, 1536, 25570
OLD, COUNT = 1505051520, 1505050976
RESTORED = {26:30, 27:64}
FILES_EXPORTED = (*FILES,"vocabulary.safetensors")


def freeze(args):
    prev=read(RETIED/"plan.json")
    baseline=read(RETIED/"construction.json")
    asym=read(ASYMMETRIC/"plan.json")
    previous_fisher=read(FISHER/"plan.json")
    previous_olmo=read(RADIUS/"plan.json")
    world={path:read(path/"plan.json") for path in (PCA,EXCHANGE,CAUSAL)}
    path=Path(prev["work"])/CONTROL
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    train=old_training(world[EXCHANGE],tok)
    if any(token_hash(group)!=prev["training_only"][domain]["token_sha256"] for domain,group in train.items()):
        raise ValueError("The existing train-only 7168 positions changed")
    extra=asym["fresh_c4"]["records"]+prev["fresh_c4"]["records"]+previous_olmo["fresh"]["records"]
    expanded={**previous_fisher,"fresh_c4":{"records":previous_fisher["fresh_c4"]["records"]+extra}}
    evidence,spans=fresh_c4(expanded,world[PCA],world[EXCHANGE],world[CAUSAL],tok)
    for row in evidence["records"]:
        row["id"]=row["id"].replace("asymmetric","late-ffn")
    spans=[(name.replace("asymmetric","late-ffn"),ids) for name,ids in spans]
    refs=[Path(__file__),*[x/"plan.json" for x in (RETIED,ASYMMETRIC,FISHER,OLMO,RADIUS,PCA,EXCHANGE,CAUSAL,ANCHOR)],
          RETIED/"construction.json",RETIED/"fresh_and_languages/per_document.csv", ANCHOR/"construction.json",
          FOLLOWUP/"protocol.json",FOLLOWUP/"old_hard_c4_per_document.csv",FOLLOWUP/"old_hard_c4_decisions.json",
          Path("scripts/eval_qwen15b_retied_tail_followup.py"),Path("scripts/score_qwen15b_asymmetric_vocabulary.py"),
          Path("scripts/score_qwen15b_multilingual_ffn.py"),Path("scripts/report_query_frontier.py"),
          Path("src/drydistill/eval_score.py"),Path("src/drydistill/width_search.py"),
          Path("src/drydistill/qwen_vocab_subspace.py")]
    return {**{k:prev[k] for k in ("source","source_sha256","teacher_parameters","training_only","weights_for_domain",
                                  "factorial_inputs","comparison_cache","original_rank512_raw_scores")},
            "work":str(args.work),"device":args.device,"parameters":{ARM:COUNT,CONTROL:OLD},
            "control_path":str(path),"control_files":baseline["files"][CONTROL],
            "train_recipe":{"rank":RANK,"prior_rank":448,"restored_rows_per_zero_indexed_layer":{str(k):v for k,v in RESTORED.items()},
                            "fixed_exact_tied_rows":1694,"fixed_approximate_rows":LOW,"new_training_positions":0,
                            "selection":"All 64 original missing final-layer channels, plus the highest 30 of the prior layer "
                                        "by domain-normalized actual BF16 candidate MLP-input missing-activation squared "
                                        "times the matching original teacher output column squared norm. Stable original index ties. "
                                        "Preserve every previous retained channel and all reused vocabulary factors.",
                            "weights_saved_from_rank":16*(LOW+WIDTH),"restored_ffn_parameters":sum(RESTORED.values())*3*WIDTH},
            "fresh_c4":evidence,"old_hard_C4":asym["fresh_c4"],"scoring":SETTINGS,
            "known_hard_cache":str(FOLLOWUP/"old_hard_c4_per_document.csv"),
            "advancement":{"fresh_teacher_upper_pct_max":2,"fresh_retied_paired_upper_pct_lt":0,
                           "hard_teacher_upper_pct_max":2,"six_each_upper_pct_max":2,"then_run_original":True},
            "references":{str(f):sha256(f) for f in refs}},train,spans


def late_weights(layer):
    return [f"model.layers.{layer}.mlp.{proj}_proj.weight" for proj in ("gate","up","down")]


@torch.inference_mode()
def build(args,plan,training):
    control=Path(plan["control_path"])
    source=Path(plan["source"])
    device=args.device
    check_files(control,plan["control_files"])
    check_files(source,plan["source_sha256"])
    install_link(args.work/CONTROL,control)
    base=model_for(args,CONTROL)
    prior=read(control/"mapping.json")
    if (base.lm_head.basis.shape!=(448,WIDTH) or base.lm_head.coefficients.shape!=(LOW,448)
            or len(prior["restored_input_output_old_low_rank_ids"])!=1694):
        raise ValueError("Expected the exact 1694-row retied rank448 checkpoint")
    old_config=read(control/"config.json")
    old_width=old_config["intermediate_size"]
    if old_width!=8896 or len(base.model.layers)!=28:
        raise ValueError("Changed Qwen2.5 physical width")
    masks=read(ANCHOR/"construction.json")["masks"]
    dense_tensors={}
    with safe_open(source/"model.safetensors",framework="pt") as file:
        for layer in RESTORED:
            dense_tensors[layer]=[file.get_tensor(name) for name in late_weights(layer)]
    hidden_layer=26
    missing=torch.tensor(sorted(masks[hidden_layer]),device=device)
    if any(len(masks[layer])!=64 for layer in RESTORED):
        raise ValueError("Two late-layer masks do not match the physical 64-channel regime")
    gate,up,down=(tensor.to(device) for tensor in dense_tensors[hidden_layer])
    gate=gate.index_select(0,missing)
    up=up.index_select(0,missing)
    energy=down.index_select(1,missing).float().square().sum(0)
    score=torch.zeros(64,device=device,dtype=torch.float64)
    by_domain={}
    local=torch.zeros_like(score)

    def trace(_module,args):
        x=args[0][0,:-1]
        if x.dtype!=torch.bfloat16:
            raise ValueError("The actual row-risk trace must use BF16 hidden inputs")
        h=silu(linear(x,gate))*linear(x,up)
        local.add_(h.float().square().sum(0,dtype=torch.float64)*energy)

    with base.model.layers[hidden_layer].mlp.register_forward_pre_hook(trace):
        for domain,docs in training.items():
            n=sum(len(row)-1 for row in docs)
            local.zero_()
            for row in docs:
                ids=torch.tensor(row,device=device)[None]
                base.model(input_ids=ids,use_cache=False)
            score.add_(local, alpha=plan["weights_for_domain"][domain]/n)
            by_domain[domain]={"positions":n,"sum_mean_risk":float(local.sum()/n)}
            print("Late FFN actual train-only inputs",domain,n,flush=True)
    chosen={26:missing[score.argsort(descending=True,stable=True)[:RESTORED[26]]].sort().values.cpu(),
            27:torch.tensor(sorted(masks[27]))}
    source_ranks=score.argsort(descending=True,stable=True)
    save(args.report/"fit_audit.json",{"training":by_domain,
         "penultimate_candidate_original_channels":missing.cpu().tolist(),
         "penultimate_validation_free_ranking":missing[source_ranks].cpu().tolist(),
         "penultimate_train_risk_by_index":score.cpu().tolist(),
         "recovered_per_physical_layer":{str(k+1):v.tolist() for k,v in chosen.items()},
         "selected_penultimate_risk_fraction":float(score[source_ranks[:RESTORED[26]]].sum()/score.sum())})
    tensors=load_file(control/"model.safetensors")
    changed=[]
    for layer,channels in chosen.items():
        before=torch.ones(8960,dtype=torch.bool)
        before[torch.tensor(masks[layer])]=False
        after=before.clone()
        after[channels]=True
        first=before.nonzero().flatten()
        keep=after.nonzero().flatten()
        for index,(name,exact) in enumerate(zip(late_weights(layer),dense_tensors[layer],strict=True)):
            dim=1 if index==2 else 0
            if not tensors[name].view(torch.int16).equal(exact.index_select(dim,first).view(torch.int16)):
                raise ValueError(f"The old physically kept rows are not sourced from teacher at {name}")
            tensors[name]=exact.index_select(dim,keep).contiguous()
            changed.append(name)
    factor=load_file(control/"vocabulary.safetensors")
    basis=factor["basis"][-RANK:].contiguous()
    coefficients=factor["coefficients"][:,-RANK:].contiguous()
    actual=sum(v.numel() for v in tensors.values())+basis.numel()+coefficients.numel()
    if actual!=COUNT or COUNT!=OLD-16*(LOW+WIDTH)+3*WIDTH*sum(RESTORED.values()):
        raise ValueError("Budget ledger differs from actual physical parameters")
    del base
    gc.collect()
    torch.cuda.empty_cache()
    path=args.work/ARM
    path.mkdir(exist_ok=True)
    for asset in ASSETS:
        shutil.copyfile(control/asset,path/asset)
    widths=[old_width]*28
    for layer,n in RESTORED.items():
        widths[layer]+=n
    save(path/"config.json",{**old_config,"intermediate_sizes":widths})
    pending=path/"model.partial"
    save_file(tensors,pending,metadata={"format":"pt"})
    pending.replace(path/"model.safetensors")
    save_file({"basis":basis,"coefficients":coefficients},path/"vocabulary.safetensors",metadata={"format":"pt"})
    plan_hash=sha256(args.report/"plan.json")
    mapping={**prior,"rank_direction_interval":[592,1024],"subspace_rank":RANK,"parameters":COUNT,"plan_sha256":plan_hash,
             "factor_fit":ARM,"model_sha256":hash_weight(path/"model.safetensors")}
    save(path/"mapping.json",mapping)
    with safe_open(path/"model.safetensors",framework="pt") as new, safe_open(control/"model.safetensors",framework="pt") as old:
        unchanged=set(old.keys())-set(changed)
        if set(new.keys())!=set(old.keys()) or any(not new.get_tensor(name).view(torch.int16).equal(
                old.get_tensor(name).view(torch.int16)) for name in unchanged):
            raise ValueError("Unchanged BF16 weights should be identical to retied")
        if any(not new.get_tensor(name).view(torch.int16).equal(tensors[name].view(torch.int16)) for name in changed):
            raise ValueError("Recovered teacher rows were not serialized exactly")
    del tensors
    model=model_for(args,ARM)
    prompt=torch.tensor(training["web"][0][:23],device=device)[None]
    logits=model(input_ids=prompt,use_cache=True,logits_to_keep=1).logits
    v,h=model.get_input_embeddings(),model.lm_head
    if (model.dtype!=torch.bfloat16 or logits.shape!=(1,1,SIZE) or not logits.isfinite().all()
            or sum(x.numel() for x in model.parameters())!=COUNT
            or [layer.mlp.down_proj.in_features for layer in model.model.layers]!=widths
            or not v.logical_rows.cpu().equal(torch.tensor(prior["tail_to_prototype"]))
            or any(getattr(v, field) is not getattr(h,field) for field in ("weight","basis","coefficients"))
            or not v.basis.detach().cpu().view(torch.int16).equal(basis.view(torch.int16))
            or not v.coefficients.detach().cpu().view(torch.int16).equal(coefficients.view(torch.int16))):
        raise ValueError("Loaded original-tokenizer BF16 late-width/432-rank model differs from physical receipt")
    del model,v,h
    gc.collect()
    torch.cuda.empty_cache()
    receipt={"plan_sha256":plan_hash,"parameters":COUNT,"rank":RANK,"ffn_actual_widths":widths,
             "changed_body_tensors":changed,"unchanged_original_tensors":len(unchanged),
             "files":{ARM:{x:hash_weight(path/x) for x in FILES_EXPORTED}},
             "training_risk_sha256":sha256(args.report/"fit_audit.json")}
    save(args.report/"construction.json",receipt)
    print("Late FFN native physical",receipt,flush=True)
    return receipt


def confirm(args,plan,spans):
    out=args.report/"confirmation"
    out.mkdir(exist_ok=True)
    old_lang=defaultdict(list)
    with (RETIED/"fresh_and_languages/per_document.csv").open() as file:
        for row in csv.DictReader(file):
            if row["cohort"]!="fresh_c4":
                old_lang[row["cohort"]].append(row)
    with Path(plan["known_hard_cache"]).open() as file:
        hard_old=list(csv.DictReader(file))
    inputs=fixed_inputs(plan["factorial_inputs"])
    inputs.pop("blind_c4")
    inputs["fresh_c4"]=list(batches([s for name,ids in spans for s in wiki_windows(name,ids,WINDOW)],
                                    SETTINGS["tokens_per_batch"]))
    inputs["known_hard_c4"]=list(batches(list(baseline_inputs({**plan,"checkpoints":{CONTROL:{"path":plan["control_path"]}}})),
                                       SETTINGS["tokens_per_batch"]))
    scores={}
    signature=sha256(args.report/"plan.json")
    for role in (TEACHER,CONTROL,ARM):
        path=args.work/f"{role}_confirm.json"
        if path.exists():
            prior=read(path)
            if prior["plan_sha256"]!=signature:
                raise ValueError("Cached scores use another locked model or cohort")
            scores[role]=prior["scores"]
            continue
        model=load_checkpoint(Path(plan["source"]),args.device) if role==TEACHER else model_for(args,role)
        scores[role]={}
        subset=inputs if role==ARM else {"fresh_c4":inputs["fresh_c4"]}
        for name,records in subset.items():
            scores[role][name]=score_task(model,records,SETTINGS["logits_chunk"],True)
            print("Late FFN scored",role,name,len(scores[role][name]),flush=True)
        save(path,{"plan_sha256":signature,"scores":scores[role]})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    raw,summary=[],[]
    for name,observed in scores[ARM].items():
        if name=="fresh_c4":
            refs={r:scores[r][name] for r in (TEACHER,CONTROL)}
        elif name=="known_hard_c4":
            refs={r:[{"id":x["id"],"tokens":int(x["tokens"]),"nll":float(x["teacher_nll" if r==TEACHER else "retied_nll"])}
                     for x in hard_old] for r in (TEACHER,CONTROL)}
        else:
            refs={r:[{"id":x["id"],"tokens":int(x["tokens"]),"nll":float(x["teacher_nll" if r==TEACHER else "candidate_nll"])}
                     for x in old_lang[name]] for r in (TEACHER,CONTROL)}
        for r,v in refs.items():
            check_rows(observed,v)
            ppl,d,lo,hi=relative(observed,v)
            summary.append({"cohort":name,"reference":r,"documents":len(v),"ppl":ppl,"relative_percent":d,"lower":lo,"upper":hi})
        raw+= [{"cohort":name,"id":o["id"],"tokens":o["tokens"],"candidate_nll":o["nll"],
                **{f"{r}_nll":ref[j]["nll"] for r,ref in refs.items()}} for j,o in enumerate(observed)]
    csv_save(out/"summary.csv",summary)
    csv_save(out/"per_document.csv",raw)
    upper={(s["cohort"],s["reference"]):s["upper"] for s in summary}
    gates={"fresh_c4_teacher":upper[("fresh_c4",TEACHER)]<=2,"fresh_c4_paired_retied":upper[("fresh_c4",CONTROL)]<0,
           "known_hard_c4_teacher":upper[("known_hard_c4",TEACHER)]<=2,"each_six_teacher":all(
               upper[(lang,TEACHER)]<=2 for lang in old_lang)}
    save(out/"decisions.json",{**gates,"formal_original_open":all(gates.values()),"summary_sha256":sha256(out/"summary.csv")})
    print("Late FFN locked gates",gates,flush=True)
    return all(gates.values())


def run(args):
    args.report.mkdir(parents=True,exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    p,train,fresh=freeze(args)
    lock=args.report/"plan.json"
    if lock.exists() and read(lock)!=p:
        raise ValueError("The late FFN alternative is already frozen")
    if not lock.exists():
        save(lock,p)
    if args.action=="freeze":
        return
    install_link(args.work/CONTROL,Path(p["control_path"]))
    check_files(args.work/CONTROL,p["control_files"])
    path=args.report/"construction.json"
    actual=read(path) if path.exists() else build(args,p,train)
    if actual["plan_sha256"]!=sha256(lock):
        raise ValueError("Construction does not match the fixed late FFN plan")
    check_files(args.work/ARM,actual["files"][ARM])
    if confirm(args,p,fresh):
        formal(args,{**p,"old_language":p["original_rank512_raw_scores"]},actual,[ARM])


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    parser.add_argument("--report",type=Path,default=REPORT)
    parser.add_argument("--work",type=Path,default=WORK)
    run(parser.parse_args())
