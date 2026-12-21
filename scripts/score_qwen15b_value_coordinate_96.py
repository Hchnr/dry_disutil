"""Compress 96 physical GQA V/O directions at the matched Qwen frontier."""

import argparse
from contextlib import ExitStack
import gc
from hashlib import sha256 as raw_sha
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch import nn

import confirm_qwen15b_vocab_low_columns as formal
import score_qwen15b_vocab_low_columns as fresh
import score_qwen15b_ffn224_softmax_transfer as history
import score_qwen15b_gqa_value as spectral
from prepare_qwen15b_weight_parent_runtime import STATE
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import MANIFEST
from drydistill.qwen_rank128_compact_value import install_modules,load_qwen_rank128_compact_value


ENDPOINT, DEPTH, READOUT = history.ENDPOINT,history.DEPTH,history.READOUT
REPORT = ENDPOINT.REPORT.with_name("qwen15b_rank128_causal_value_96")
OUT, STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
WORK = ENDPOINT.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_causal_value_96"
ANCHOR, BASE, DEVICE = ENDPOINT.anchor,ENDPOINT.REFERENCE,ENDPOINT.DEVICE
LAYERS, GROUPS, HEADS, DIM, WIDTH = 28,2,6,128,1536
DROP, SHORT, SUPPORT, RIDGE, CAP = 96,12,8,.03,.06
DELTA = DROP*(WIDTH*(HEADS+1)+1)
RELEASE = ENDPOINT.qualified.WORK/"release"/MANIFEST
read = ENDPOINT.read


def freeze():
    older = read(history.REPORT/"plan.json")
    anchor = read(ANCHOR.REPORT/"construction.json")
    earlier = read(ANCHOR.REPORT/"plan.json")
    if read(ANCHOR.REPORT/"qualification_receipt.json")["qualification"]!="pass" or older["start"]!=anchor:
        raise ValueError("The exact qualified physical anchor changed")
    _,old,_,_ = DEPTH.prior.calibration.inputs()
    plan_sources = (history.qp.cohorts.REPORT/"plan.json",history.qp.traces.REPORT/"plan.json",
                    history.qp.REPORT/"plan.json",history.REPORT/"plan.json")
    previous_scopes = [read(p)[key] for p,key in zip(plan_sources,("data","sample_inputs","samples","samples"),strict=True)]
    used_ids,used_prefix,used_windows = set(),set(),set()
    for previous in previous_scopes:
        for roles in previous.values():
            for records in roles.values():
                for row in records:
                    used_ids.add(row["id"])
                    used_prefix.add(row["normalized_prefix_sha256"])
                    used_windows.update(history.qp.cohorts.shingles(row["input_ids"]))
    for body in old.values():
        for rows in body.values():
            for ids in rows:
                used_windows.update(history.qp.cohorts.shingles(ids))
    for id_,ts in history.old_natural_inputs():
        used_ids.add(id_)
        used_windows.update(history.qp.cohorts.shingles(ts))
    tok = Tokenizer.from_file(str(Path(anchor["path"])/"tokenizer.json"))
    new = {d:[] for d in history.DOMAINS}
    for domain,group in new.items():
        for source in history.qp.cohorts.SOURCES[domain]:
            docs = [json.loads(line) for line in source.read_text().splitlines()]
            def order(r):
                return raw_sha(f"qwen15b-gqa96-causal-values-hold-v1/{domain}/{source}/{r['id']}".encode()).digest()
            selected = 0
            for r in sorted(docs,key=order):
                prefix = raw_sha(history.qp.cohorts.text_key(r["text"]).encode()).hexdigest()
                if r["id"] in used_ids or prefix in used_prefix:
                    continue
                ids = tok.encode(r["text"],add_special_tokens=False).ids[:256]
                shingles = history.qp.cohorts.shingles(ids)
                if len(ids)!=256 or used_windows & shingles:
                    continue
                group.append({"id":r["id"],"path":str(source),"input_ids":ids,"normalized_prefix_sha256":prefix})
                used_ids.add(r["id"])
                used_prefix.add(prefix)
                used_windows.update(shingles)
                selected += 1
                if selected==2:
                    break
            if selected!=2:
                raise ValueError(f"Fresh independent {domain} sources exhausted before any outcome: {source}")
    sources = (Path(__file__),Path(history.__file__),Path(spectral.__file__),
               Path("src/drydistill/qwen_rank128_compact_value.py"),Path("src/drydistill/qwen_gqa_value.py"),
               *plan_sources,history.previous.OUT/"protocol.json",ANCHOR.REPORT/"construction.json",
               ANCHOR.REPORT/"qualification_receipt.json",RELEASE,*(p for x in history.qp.cohorts.SOURCES.values() for p in x))
    return {"source_sha256":{str(p):sha256(p) for p in sources},"start":anchor,"teacher":earlier["teacher"],
            "teacher_parameters":earlier["teacher_parameters"],"parameters":anchor["parameters"]-DELTA,
            "new_removed_parameters":DELTA,"first_attention_dense_for_input_complement":True,
            "candidate":"96 true GQA V directions, one or two in each of 54 groups across physical layers 2-28. The first "
                        "attention block stays bitwise original for the rank128 input complement. All Q/K, FFN, vocabulary "
                        "and RoPE remain exactly those of the qualified physical 3.109334% anchor. Reuse original normal "
                        "GQA/SDPA, add zeros only for transient full-width value/KV, and multiply by physical narrowed O.",
            "calibration":"Reuse the 28 frozen training-only documents (7168 input tokens), normal model body hooks only. "
                          "Collect context-dependent O input natively after causal GQA. For each group compute equal-doc "
                          "768x768 activation Grams normalized by actual total O output energy. Use 12 lowest-risk raw "
                          "value dimensions as candidates. For each head fit 8 most correlated nonshortlisted coordinates "
                          "with 3% ridge; recalibrate O columns within 6% BF16 pre-round clip. Score the BF16 difference "
                          "using each document's complete cross-head Gram. Retain each group's best singleton and best "
                          "second with full pair cross term, allocate 42 second directions by stable lowest worst-document "
                          "increment, and apply aggregate clip before final BF16 conversion. Zero labels, no gradient or optimizer.",
            "controls":"Same native counts and each group rank: same chosen mask as a straight V/O cut, and original "
                       "published repo pure-weight pooled spectral rotation with the same rank allocation. Comparisons alter "
                       "only V/O in the same qualified parent, with one original parent reference.",
            "data":{"fit":older["samples"]["fit"],"blind_probe":new},
            "gates":"New blinded seven-domain probe and original disjoint PROBE each require per-domain mean NLL <=0.005, "
                    "equal-domain macro <=0.002, and full softmax KL <=0.003. Then persist compact V/O, check reloaded "
                    "hashes and generation, and preserve prior new-natural, original 800, and general utility thresholds."},old


@torch.inference_mode()
def capture(model,fit):
    values, current = {},{}
    def attach(i, stack):
        module = model.model.layers[i].self_attn.o_proj
        def before(_module,args):
            current[i] = args[0][0].detach()
        def after(_module,_args,out):
            current[i] = (current[i],out[0].float().square().sum().detach())
        stack.enter_context(module.register_forward_pre_hook(before))
        stack.enter_context(module.register_forward_hook(after))
    with ExitStack() as stack:
        for i in range(1,LAYERS):
            attach(i,stack)
        for key,ids in fit.items():
            model.model(input_ids=torch.tensor(ids,device=DEVICE)[None],use_cache=False)
            values[key] = current.copy()
            current.clear()
    return values


def parts(model):
    ans = []
    for layer in model.model.layers:
        a = layer.self_attn
        v = a.v_proj.weight.detach().view(GROUPS,DIM,WIDTH)
        b = a.v_proj.bias.detach().view(GROUPS,DIM)
        o = a.o_proj.weight.detach().view(WIDTH,GROUPS,HEADS,DIM).permute(1,2,0,3)
        ans.append((v,b,o,layer.input_layernorm.weight.detach()))
    return ans


def clipped(w, delta):
    relative = (CAP*w.norm(dim=0)/delta.norm(dim=0).clamp_min(1e-20)).clamp_max(1.)
    return (w+delta*relative).bfloat16().float()


@torch.inference_mode()
def choose_group(output, samples, layer, group):
    first, last = group*HEADS*DIM,(group+1)*HEADS*DIM
    x = torch.stack([a[layer][0][:,first:last].float() for a in samples.values()])
    energy = torch.stack([a[layer][1] for a in samples.values()]).clamp_min(1e-20)
    grams = torch.bmm(x.transpose(1,2),x)/energy[:,None,None]
    center = grams.mean(0)
    o = output.float()
    salience = (grams.diagonal(dim1=1,dim2=2).view(-1,HEADS,DIM)*o.square().sum(1)[None]).sum(1).amax(0)
    shortlist = salience.argsort(stable=True)[:SHORT].sort().values
    free = torch.ones(DIM,device=DEVICE,dtype=torch.bool)
    free[shortlist] = False
    proposals = {}
    for d in shortlist.tolist():
        indices,differences,predictors,coeffs = [],[],[],[]
        for h in range(HEADS):
            start = h*DIM
            M = center[start:start+DIM,start:start+DIM]
            diagonal = M.diagonal().clamp_min(1e-20)
            take = (M[d].abs()/diagonal.sqrt()).masked_fill(~free,-torch.inf).argsort(descending=True,stable=True)[:SUPPORT]
            A = M[take][:,take]
            ridge = RIDGE*A.diagonal().mean().clamp_min(1e-20)
            direction = torch.linalg.solve(A+torch.eye(SUPPORT,device=DEVICE)*ridge,M[take,d])
            prior = o[h,:,take]
            updated = clipped(prior,o[h,:,d:d+1]*direction)
            indices.extend((start+d,*(take+start).tolist()))
            differences.append(torch.cat((-o[h,:,d:d+1],updated-prior),dim=1))
            predictors.append(take.tolist())
            coeffs.append(direction.tolist())
        ids = torch.tensor(indices,device=DEVICE)
        delta = torch.cat(differences,dim=1)
        dgram = delta.T@delta
        e = (grams[:,ids[:,None],ids[None,:]]*dgram[None]).sum(dim=(1,2)).clamp_min(0)
        proposals[d] = (ids,delta,e,predictors,coeffs)
    def robust(x):
        return float(.75*x.max()+.25*x.mean())
    r,d0 = min((robust(v[2]),d) for d,v in proposals.items())
    origin,delta,e,_,_ = proposals[d0]
    pairs = []
    for d,b in proposals.items():
        if d==d0:
            continue
        p,t,f,_,_ = b
        cross = (grams[:,origin[:,None],p[None,:]]*((delta.T@t)[None])).sum((1,2))
        pairs.append((robust((e+f+2*cross).clamp_min(0)),d))
    rr,d1 = min(pairs)
    return {"single":d0,"best_second":d1,"single_risk":r,"pair_risk":rr,
            "axes":{str(d):{"predictors":v[3],"coefficients":v[4]} for d,v in proposals.items() if d in (d0,d1)}}


@torch.inference_mode()
def values_weights(source, facts):
    ranks = []
    arms = {"same_mask_direct":[],"same_rank_weight_spectral":[],"causal_context_fold":[]}
    for i,(v,b,o,gain) in enumerate(source):
        assembling = {key:([],[],[]) for key in arms}
        width = []
        for group in range(GROUPS):
            info = facts.get((i,group))
            if info is None:
                keep = torch.arange(DIM,device=DEVICE)
            else:
                removed = torch.tensor(info["removed"],device=DEVICE)
                mask = torch.ones(DIM,device=DEVICE,dtype=torch.bool)
                mask[removed] = False
                keep = mask.nonzero().flatten()
            width.append(len(keep))
            direct = (v[group,keep],b[group,keep],o[group][:,:,keep])
            proposed = direct[2].float()
            update = torch.zeros_like(proposed)
            if info is not None:
                for d in info["removed"]:
                    item = info["axes"][str(d)]
                    for h,(ids,coef) in enumerate(zip(item["predictors"],item["coefficients"],strict=True)):
                        p = torch.searchsorted(keep,torch.tensor(ids,device=DEVICE))
                        a = torch.tensor(coef,device=DEVICE)
                        update[h,:,p] += o[group,h,:,d:d+1].float()*a
                proposed = torch.stack([clipped(w,d) for w,d in zip(proposed,update,strict=True)])
            output = o[group].reshape(HEADS*WIDTH,DIM)
            if info is None:
                static = direct
            else:
                basis = spectral.basis(v[group].double(),b[group].double(),output.double(),gain.double())
                sv,sb,so = spectral.compact(v[group].double(),b[group].double(),output.double(),basis,len(keep))
                static = (sv,sb,so.reshape(HEADS,WIDTH,len(keep)))
            for a,data in (("same_mask_direct",direct),("same_rank_weight_spectral",static),
                           ("causal_context_fold",(direct[0],direct[1],proposed.bfloat16()))):
                vectors, offsets,heads = assembling[a]
                vectors.append(data[0].contiguous())
                offsets.append(data[1].contiguous())
                heads.append(data[2].transpose(0,1).reshape(WIDTH,HEADS*len(keep)).contiguous())
        ranks.append(width)
        for arm,(v_,b_,o_) in assembling.items():
            arms[arm].append((torch.cat(v_),torch.cat(b_),torch.cat(o_,dim=1)))
    return ranks,arms


@torch.inference_mode()
def replace(model,ranks,weights):
    install_modules(model,ranks)
    for layer,(v,b,o) in zip(model.model.layers,weights,strict=True):
        a = layer.self_attn
        a.v_proj.weight = nn.Parameter(v,requires_grad=False)
        a.v_proj.bias = nn.Parameter(b,requires_grad=False)
        a.o_proj.weight = nn.Parameter(o,requires_grad=False)


def export(ranks, weights, plan):
    src = Path(plan["start"]["path"])
    folder = WORK/ARM
    folder.mkdir(exist_ok=True)
    state = load_file(src/"model.safetensors")
    changes = {}
    for i,(v,b,o) in enumerate(weights):
        if i==0:
            continue
        stem = f"model.layers.{i}.self_attn."
        for key,x in (("v_proj.weight",v),("v_proj.bias",b),("o_proj.weight",o)):
            changes[stem+key] = x.cpu().contiguous()
    actual = sum(state[k].numel()-x.numel() for k,x in changes.items())
    if actual!=DELTA:
        raise ValueError(f"The physical GQA budget was {actual}, expected {DELTA}")
    state.update(changes)
    for f in (*DEPTH.prior.ASSETS,"vocabulary.safetensors"):
        shutil.copyfile(src/f,folder/f)
    save(folder/"config.json",{**read(src/"config.json"),"compact_value":ranks})
    save(folder/"mapping.json",{**read(src/"mapping.json"),"parameters":plan["parameters"]})
    target = folder/"model.safetensors"
    pending = target.with_suffix(".pending")
    save_file(state,pending,metadata={"format":"pt"})
    pending.replace(target)
    recovered = load_file(target)
    if any(not torch.equal(v.view(torch.int16),recovered[k].view(torch.int16)) for k,v in state.items()):
        raise ValueError("Compact native GQA matrices changed after physical export")
    files = {name:sha256(folder/name) for name in (*DEPTH.prior.FILES,"vocabulary.safetensors")}
    if any(files[f]!=plan["start"]["files"][f] for f in ("vocabulary.safetensors","tokenizer.json")):
        raise ValueError("The immutable original vocabulary or tokenizer changed")
    old = read(RELEASE)
    save(folder/MANIFEST,{**old,"tensor_and_mapping_sha256":files,"parameters":plan["parameters"]})
    save(REPORT/"construction.json",{**plan["start"],"path":str(folder),"files":files,"parameters":plan["parameters"],
         "plan_sha256":sha256(REPORT/"plan.json"),"first_attention_bitwise_unchanged":True,
         "actual_modified_BF16_tensors_reread":len(changes),"all_BF16_tensors_reread":len(recovered),
         "value_ranks":ranks,"input_complement_manifest_sha256":sha256(folder/MANIFEST)})


def native(device):
    item = read(REPORT/"construction.json")
    if item["original_staged_runtime_sha256"]!=sha256(STATE):
        raise ValueError("The old checked original vocabulary work buffers changed")
    return load_qwen_rank128_compact_value(item["path"],device,STATE)


def run(plan, old):
    model = ENDPOINT.qualified.native(DEVICE)
    weight = parts(model)
    fit = history.qp.cohorts.sequence_inputs(plan["data"]["fit"])
    local = capture(model,fit)
    details = {}
    for i in range(1,LAYERS):
        for group in range(GROUPS):
            details[i,group] = choose_group(weight[i][2][group],local,i,group)
        print("Measured contextual GQA group Gram",i+1,flush=True)
    del local
    gc.collect()
    count_second = DROP-len(details)
    second = set(sorted(details,key=lambda k:(details[k]["pair_risk"]-details[k]["single_risk"],*k))[:count_second])
    for key,val in details.items():
        val["removed"] = [val["single"],val["best_second"]] if key in second else [val["single"]]
    ranks,arms = values_weights(weight,details)
    lock = REPORT/"fit_schedule.json"
    save(lock,{"source_plan_sha256":sha256(REPORT/"plan.json"),"groups":{f"{i+1}:{g+1}":a for (i,g),a in details.items()},
               "value_ranks":ranks,"total_value_directions_removed":sum(DIM-r for w in ranks for r in w),
               "calibration_forwards":len(fit)})
    blind = history.qp.cohorts.sequence_inputs(plan["data"]["blind_probe"])
    original = {(d,j+1):t for d,a in old.items() for j,t in enumerate(a["probe"])}
    output = {}
    for panel,seq in (("new_blind_probe",blind),("original_probe",original)):
        with torch.inference_mode():
            reference = ENDPOINT.qualified.native(DEVICE)
            cache = READOUT.run_reference(reference,seq,DEVICE)
            del reference
            scores = {}
            for role,value in arms.items():
                replace(model,ranks,value)
                if sum(x.numel() for x in model.parameters())!=plan["parameters"]:
                    raise ValueError("Real physical GQA route count changed")
                scores[role] = READOUT.measure(model,role,DEVICE,seq,cache)
            del cache
        rows = REPORT/f"{panel}_per_position.csv"
        DEPTH.prior.csv_save(rows,[r for a in scores.values() for r in a])
        result = history.qp.cohorts.by_domain(seq,scores)
        gate = history.qp.cohorts.verdict({d:{"constrained":r["causal_context_fold"]} for d,r in result.items()})
        output[panel] = {"native_probe_each_domain":result,"admission":gate,"raw_sha256":sha256(rows)}
        print("Native compact value",panel,gate,flush=True)
    accepted = all(v["admission"]["passed"] for v in output.values())
    save(REPORT/"static_rank_transfer.json",{"intermediate_sizes_after":[l.mlp.gate_proj.out_features for l in model.model.layers],
         "same_vm_loaded_parameter_count":sum(x.numel() for x in model.parameters()),"native_probes":output,
         "fit_schedule_sha256":sha256(lock),"admitted_for_export":accepted})
    if accepted:
        export(ranks,arms["causal_context_fold"],plan)
        with torch.inference_mode():
            reloaded = native(DEVICE)
            tokens = torch.tensor(next(iter(blind.values()))[:64],device=DEVICE)[None]
            value = reloaded(input_ids=tokens,use_cache=True)
            ids = reloaded.generate(input_ids=tokens,attention_mask=torch.ones_like(tokens),do_sample=False,max_new_tokens=8)
            if value.logits.shape!=(1,64,151936) or ids.shape!=(1,72) or not value.logits.isfinite().all():
                raise ValueError("Persisted compact GQA full logical logits/cache generation invalid")
            save(REPORT/"generation_probe.json",{"verified_BF16_logits_shape":list(value.logits.shape),"generated_ids":ids[0,-8:].tolist(),
                 "cached_prompt_tokens":value.past_key_values.get_seq_length(),"source_sha256":sha256(REPORT/"construction.json")})


def continue_gate(action):
    scope = SimpleNamespace(REPORT=REPORT,WORK=WORK,ARM=ARM,OUT=OUT,DEVICE=DEVICE,anchor=ANCHOR,
                            native=native,read=read,__file__=__file__)
    if action=="fresh":
        def register():
            OUT.mkdir(exist_ok=True)
            p = OUT/"candidate_scope.json"
            refs = (Path(__file__),REPORT/"plan.json",REPORT/"construction.json",REPORT/"static_rank_transfer.json",REPORT/"generation_probe.json")
            rule = {"source_sha256":{str(f):sha256(f) for f in refs},"verified_first_attention_dense":True}
            if p.exists() and read(p)!=rule:
                raise ValueError("Frozen GQA natural scope changed")
            if not p.exists():
                save(p,rule)
        with patch.multiple(fresh,experiment=scope,REPORT=REPORT,OUT=OUT,DEVICE=DEVICE,BASE=BASE,
                            SALT="qwen15b-causal-value-96-frozen-natural-v1",collect_rule=register):
            fresh.screen("freeze")
            with patch.object(fresh.S.scorer,"OUT",OUT):
                _,rows,_ = fresh.S.replay.prepare_replay()
            data = read(REPORT/"plan.json")["data"]
            words = set().union(*(history.qp.cohorts.shingles(r["input_ids"]) for a in data.values() for b in a.values() for r in b))
            if any(words & history.qp.cohorts.shingles(ids) for docs in rows.values() for _,ids in docs):
                raise ValueError("The prospectively frozen fresh natural screen reused calibrated windows")
            save(OUT/"sample_overlap_audit.json",{"protocol_sha256":sha256(OUT/"protocol.json"),"matching_calibration_windows":0})
            fresh.screen("run")
        return
    with patch.object(formal.screen,"OUT",OUT),patch.multiple(formal,trial=scope,REPORT=REPORT,OUT=STRICT):
        with patch.multiple(formal.gates.evaluator,ARM=ARM,FOUR=ANCHOR.REPORT,REPORT=REPORT,OUT=STRICT,BASE=BASE,
                            prepare=formal.prepare,native=formal.model):
            formal.gates.evaluator.run(SimpleNamespace(action=action,work=WORK,report=REPORT,device=DEVICE))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("export","fresh","freeze","run","utility"))
    a = p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if a.action=="export":
        plan,old = freeze()
        lock = REPORT/"plan.json"
        if lock.exists() and read(lock)!=plan:
            raise ValueError("Frozen same-budget GQA comparison changed")
        if not lock.exists():
            save(lock,plan)
        if (REPORT/"static_rank_transfer.json").exists():
            raise ValueError("Same-budget value route already evaluated")
        run(plan,old)
    else:
        continue_gate(a.action)
