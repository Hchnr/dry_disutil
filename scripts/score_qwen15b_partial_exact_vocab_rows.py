"""Keep the qualified Qwen body and sparsify shared exact vocabulary rows."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
import json
from pathlib import Path
import shutil
from unittest.mock import patch

from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F

import score_qwen15b_bundle35_conditional_late_o as history
from drydistill import value_compact
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_rank128_compact_value import install_modules,load_qwen_rank128_compact_value
from drydistill.width_search import load_variable


EX,OLD,SOURCE,VALUES,READOUT,DEV=history.EX,history.OLD,history.SOURCE,history.VALUES,history.READOUT,history.DEV
REPORT=history.REPORT.with_name("qwen15b_rank128_partial_exact_vocab_rows")
WORK=history.WORK.with_name(REPORT.name)
OUT,STRICT=REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM="rank128_partial_vocab2048x376"
TARGET=WORK/ARM
GROUPS,ROWS,CUT,WIDTH=32,64,376,1536
N=GROUPS*ROWS
KEEP=WIDTH-CUT
DELTA=N*CUT
META="qwen_partial_exact_vocab.json"
PARTIAL="partial_vocabulary.safetensors"
read=history.read


def freeze():
    start=read(OLD.EXCHANGE.REPORT/"construction.json")
    proof=read(OLD.EXCHANGE.REPORT/"qualification_receipt.json")
    old=read(history.REPORT/"plan.json")
    _,registered,_,counts=OLD.previous.DEPTH.prior.calibration.inputs()
    if proof["qualification"]!="pass" or proof["parameters"]!=start["parameters"] or counts["fit"]!=3584:
        raise ValueError("Use existing exactly qualified 3.1762% body and original registered FIT")
    docs=((VALUES.REPORT/"plan.json","data"),(SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
          (SOURCE.history.qp.REPORT/"plan.json","samples"),(SOURCE.history.REPORT/"plan.json","samples"),
          (SOURCE.REPORT/"plan.json","data"),(OLD.PRIOR.REPORT/"plan.json","samples"),
          (OLD.previous.BASE.REPORT/"plan.json","data"),(OLD.EXCHANGE.BASE_FOLD.REPORT/"plan.json","data"),
          (EX.TAIL.REPORT/"plan.json","data"),(OLD.EXCHANGE.REPORT/"plan.json","data"),
          (OLD.previous.REPORT/"plan.json","data"),(OLD.REPORT/"plan.json","data"),
          (EX.prior.REPORT/"plan.json","data"),(EX.REPORT/"plan.json","data"),
          (history.rejected.REPORT/"plan.json","data"),(history.REPORT/"plan.json","data"))
    old_ids,old_prefix,old_hosts,sh=set(),set(),set(),set()
    for path,key in docs:
        for domains in read(path)[key].values():
            for rows in domains.values():
                for r in rows:
                    if "id" in r:
                        old_ids.add(r["id"])
                        old_prefix.add(r["normalized_prefix_sha256"])
                    if "host" in r:
                        old_hosts.add(r["host"])
                    sh.update(VALUES.shingles(r["input_ids"]))
    for domains in registered.values():
        for rows in domains.values():
            for seq in rows:sh.update(VALUES.shingles(seq))
    nat=OLD.EXCHANGE.REPORT/"fresh_capacity_screen/protocol.json"
    with (patch.object(SOURCE.fresh.S.scorer,"OUT",nat.parent),
          patch.object(SOURCE.fresh.S.replay,"save",lambda *_args,**_kwargs:None)):
        _,prior_natural,_=SOURCE.fresh.S.replay.prepare_replay()
    for rows in prior_natural.values():
        for k,v in rows:
            old_ids.add(k)
            sh.update(VALUES.shingles(v))
    for k,v in SOURCE.history.old_natural_inputs():
        old_ids.add(k)
        sh.update(VALUES.shingles(v))
    text_files={**VALUES.SOURCES,"web":[history.WORK/f"fresh_c4_validation_{i:02}_reservoir.jsonl" for i in (4,5)]}
    tok=Tokenizer.from_file(str(Path(start["path"])/"tokenizer.json"))
    new={d:[] for d in OLD.PRIOR.DOMAINS}
    for d,paths in text_files.items():
        per=12 if d=="web" else 2
        for j,path in enumerate((*paths,paths[0])):
            need=per if j<len(paths) else len(paths)*per-len(new[d])
            if not need:continue
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            salt=f"qwen-partial-vocab-heldout-v1/{d}/{path}/"
            n=0
            for r in sorted(rows,key=lambda v:digest((salt+v["id"]).encode()).digest()):
                prefix=digest(VALUES.text_key(r["text"]).encode()).hexdigest()
                if r["id"] in old_ids or prefix in old_prefix or r.get("host") in old_hosts:
                    continue
                tokens=tok.encode(r["text"],add_special_tokens=False).ids[:256]
                sn=VALUES.shingles(tokens)
                if len(tokens)!=256 or sn & sh:continue
                new[d].append({"id":r["id"],"path":str(path),"input_ids":tokens,"normalized_prefix_sha256":prefix,
                               "source_text_sha256":digest(r["text"].encode()).hexdigest(),
                               **({"host":r["host"]} if "host" in r else {})})
                old_ids.add(r["id"]);old_prefix.add(prefix);sh.update(sn)
                if "host" in r:old_hosts.add(r["host"])
                n+=1
                if n==need:break
            if n!=need and (d=="web" or j==len(paths)):
                raise ValueError(f"Depleted unused independent text pool: {d} {path}")
    refs=(Path(__file__),Path(history.__file__),Path(READOUT.__file__),
          Path(OLD.previous.DEPTH.prior.calibration.__file__),OLD.EXCHANGE.REPORT/"construction.json",
          OLD.EXCHANGE.REPORT/"qualification_receipt.json",EX.REPORT/"construction.json",nat,
          *(p for p,_ in docs),*(p for paths in text_files.values() for p in paths))
    rule={"source_sha256":{str(p):sha256(p) for p in refs},"start":start,"teacher":old["teacher"],
          "teacher_parameters":old["teacher_parameters"],"parameters":start["parameters"]-DELTA,
          "additional_BF16_parameter_savings":DELTA,"real_shape":[GROUPS,ROWS,KEEP],
          "explicit_persisted_indices_bytes":4*N+2*GROUPS*CUT,
          "equivalent_attention_budget_BF16_bytes":2*752640,
          "data":{"fit":{d:[{"input_ids":x} for x in per["fit"]] for d,per in registered.items()},"blind_probe":new},
          "fitting_scope":"Original historical 3584 training FIT positions only. Score full logical 151936-token "
                          "softmax posteriors and keep minimum peak probability over all fit positions. Exclude "
                          "every observed input/target, special, aliased, non-ASCII or unencodable tokens, IDs "
                          "below 80000 and all existing packed output exact parents. Keep the 12288 lowest available "
                          "maximum-posterior exact rows before pure-weight row and coordinate selection. No fit on heldout.",
          "physical_selector":"Use equally normalized first-layer Q/K/V-response column energy with original "
                              "input RMS gain and output RMS coordinate energy as the encoder/readout axis metric. "
                              "Rank the row's paid error in weighted squared energy relative to its own norm. "
                              "For each of 32 disjoint 64-row groups, start at the unused row with lowest own 376-coordinate "
                              "paid bound, use its low-cost coordinates, then alternate fixed four times between 64 "
                              "rows with smallest cost for those columns and the cheapest 376 common coordinates. "
                              "Remove those columns physically; unchanged columns are exact original BF16. "
                              "No new learned directions, no rank search, no quantization-only parameter claim.",
          "runtime_and_bytes":"Use existing single tied exact table split into smaller dense rows and one shared "
                              "short-row parameter, retain legacy full logical layout and original rank128 CPU-checked "
                              "staging. Materialize exact-size zero-scatter for temporary native input/head arithmetic. "
                              "Account explicit int32 row and int16 deleted-column metadata, separately report real packing "
                              "bytes and larger temporary table. Unchanged original body and shape.",
          "quality":"Same tokenizer IDs and full softmax denominator. Compare real qualifier3.1762, close-budget "
                    "existing35 attention, and one selected shared-vocab candidate against original 3.109. New 48 "
                    "docs, then fixed old PROBE at original .005/.002/.003 gates; if passed original natural/800/utility."}
    p=REPORT/"plan.json"
    if p.exists():
        if read(p)!=rule:raise ValueError("Pinned alternate shared-vocabulary rule changed")
    else:save(p,rule)
    return rule,registered


class ExactRows(nn.Module):
    def __init__(self,weight,short,rows,removed):
        super().__init__()
        if short.shape!=(GROUPS,ROWS,KEEP) or len(rows)!=N or removed.shape!=(GROUPS,CUT):
            raise ValueError("Wrong physical compact exact vocabulary shape")
        self.weight=weight
        self.short=nn.Parameter(short,requires_grad=False)
        old=len(weight)+N
        ids=torch.arange(old,device=weight.device)
        keep=torch.ones(old,device=weight.device,dtype=torch.bool)
        keep[rows.long()]=False
        cols=torch.ones((GROUPS,WIDTH),device=weight.device,dtype=torch.bool)
        cols.scatter_(1,removed.long(),False)
        self.register_buffer("long_rows",ids[keep],persistent=False)
        self.register_buffer("short_rows",rows.long(),persistent=False)
        self.register_buffer("short_columns",cols.nonzero()[:,1].reshape(GROUPS,1,KEEP),persistent=False)
        self.original_count=old

    def materialize(self):
        long=self.weight.new_zeros((self.original_count,WIDTH))
        short=self.short.new_zeros((GROUPS,ROWS,WIDTH))
        short.scatter_(2,self.short_columns.expand(-1,ROWS,-1),self.short)
        long.index_copy_(0,self.long_rows,self.weight)
        long.index_copy_(0,self.short_rows,short.reshape(N,WIDTH))
        return long


class OriginalTail(nn.Module):
    def __init__(self,codec,basis,coef,logical,state):
        super().__init__()
        self.codec=codec
        self.basis=basis
        self.coefficients=coef
        self.register_buffer("logical_rows",logical,persistent=False)
        for tag in ("indices","correction","directions"):
            self.register_buffer(tag,state[tag],persistent=False)

    @property
    def weight(self):
        return self.codec.weight


class PartialInput(OriginalTail):
    def __init__(self,*args,right):
        super().__init__(*args)
        self.register_buffer("projection",right,persistent=False)

    def forward(self,ids):
        full=self.codec.materialize()
        rows=self.logical_rows[ids.flatten()]
        boundary=self.codec.original_count
        y=F.embedding(rows.clamp_max(boundary-1),full)
        idx=(rows>=boundary).nonzero().flatten()
        tail=rows[idx]-boundary
        factors=F.embedding(tail,self.coefficients)
        native=F.linear(factors,self.basis.T)
        indexes=self.indices[tail];g=self.correction[tail]
        r=(F.embedding(indexes[:,:-1],self.directions).float()*g[:,:-1,None]).sum(1)
        v=indexes[:,-1]
        lim=len(self.directions)
        u=F.embedding(v.clamp_max(lim-1),self.directions)
        exact=F.embedding((v-lim).clamp_min(0),full)
        r=r+torch.where(v[:,None]<lim,u,exact).float()*g[:,-1,None]
        comp=r-(r@self.projection)@self.basis.float()
        factor=(.5*native.float().norm(dim=-1)/comp.norm(dim=-1).clamp_min(1e-20)).clamp_max(1)
        y.index_copy_(0,idx,(native.float()+comp*factor[:,None]).bfloat16())
        return y.reshape(*ids.shape,WIDTH)


class PartialHead(OriginalTail):
    def forward(self,h):
        dense=F.linear(h,self.codec.materialize())
        shared=F.linear(F.linear(h,self.basis),self.coefficients)
        projection=F.linear(h,self.directions)
        corrected=shared.float()
        for j in range(7):
            corrected.addcmul_(projection.index_select(-1,self.indices[:,j]).float(),self.correction[:,j])
        remaining=torch.cat((projection,dense),dim=-1).index_select(-1,self.indices[:,-1]).float()
        corrected.addcmul_(remaining,self.correction[:,-1])
        return torch.cat((dense,corrected.to(shared.dtype)),dim=-1).index_select(-1,self.logical_rows)


def right_projection(net,basis):
    b=basis.double()
    layer=net.model.layers[0]
    g=layer.input_layernorm.weight.double()
    t=b.T.contiguous().clone()
    for m in (layer.self_attn.q_proj,layer.self_attn.k_proj,layer.self_attn.v_proj):
        w=m.weight.double()*g
        t+=(w.T@(w@b.T))*(WIDTH/(3*w.square().sum()))
    result=torch.linalg.solve(b@t,t.T).T.float().contiguous()
    if not torch.allclose(basis.float()@result,torch.eye(len(basis),device=DEV),atol=2e-6,rtol=2e-6):
        raise ValueError("Original vocab-tail projection changed")
    return result


@torch.inference_mode()
def native(device):
    info=read(REPORT/"construction.json")
    p=Path(info["path"])
    for file,h in info["files"].items():
        if sha256(p/file)!=h:raise ValueError(f"Reopen same stored physical file: {file}")
    m=read(p/META)
    if sha256(SOURCE.STATE)!=m["original_tail_stage_sha256"]:
        raise ValueError("Original immutable tail state changed")
    with patch.object(value_compact,"install_value_modules",install_modules):
        engine=load_variable(p,device)
    d=load_file(p/PARTIAL,device=device)
    saved=load_file(p/"vocabulary.safetensors",device=device)
    staging=load_file(SOURCE.STATE,device=device)
    codec=ExactRows(engine.model.embed_tokens.weight,d["weight"],d["selected_rows"],d["removed_columns"])
    basis=nn.Parameter(saved["basis"],requires_grad=False)
    c=nn.Parameter(staging["coefficients"],requires_grad=False)
    logical=torch.tensor(read(p/"mapping.json")["tail_to_prototype"],device=device)
    args=(codec,basis,c,logical,staging)
    engine.set_input_embeddings(PartialInput(*args,right=right_projection(engine,basis)))
    engine.set_output_embeddings(PartialHead(*args))
    engine.config.vocab_size=engine.model.vocab_size=engine.vocab_size=len(logical)
    engine.requires_grad_(False)
    if sum(k.numel() for k in engine.parameters())!=info["parameters"] or len(logical)!=151936:
        raise ValueError("The actual tied inference state misses physical count or logical vocab")
    return engine.eval()


@torch.inference_mode()
def rank(net,plan):
    head=net.lm_head
    W=head.weight
    source=Path(plan["start"]["path"])
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    raw=read(source/"tokenizer.json")
    specials={int(x["id"]) for x in raw["added_tokens"] if x.get("special")}
    logical=head.logical_rows
    counts=torch.bincount(logical,minlength=W.shape[0])
    parents=head.indices[:,-1]
    hit=parents[parents>=len(head.directions)]-len(head.directions)
    blocked=set(hit.tolist())
    registry=plan["data"]["fit"]
    max_prob=torch.zeros(151936,device=DEV)
    seen=set()
    for domain,docs in registry.items():
        for row in docs:
            ids=row["input_ids"];seen.update(ids)
            x=torch.tensor(ids,device=DEV)[None]
            hidden=net.model(input_ids=x,use_cache=False).last_hidden_state[0]
            for group in hidden.split(READOUT.CHUNK):
                p=net.lm_head(group).float().softmax(-1).amax(0)
                max_prob=torch.maximum(max_prob,p)
        print("Exact shared row exposure audit FIT",domain,flush=True)
    vocab=set(tokenizer.get_vocab().values())
    selected=[]
    for tid,r in enumerate(logical.tolist()):
        if (tid<80000 or tid not in vocab or tid in seen or tid in specials or r>=len(W)
                or counts[r]!=1 or r in blocked):
            continue
        word=tokenizer.decode([tid],skip_special_tokens=False)
        if word and word.isascii() and word.isprintable() and any(c.isalpha() for c in word):
            selected.append((tid,r))
    if len(selected)<N:raise ValueError("Insufficient eligible original shared exact rows")
    cands=torch.tensor(selected,device=DEV)
    ranked=max_prob[cands[:,0]].argsort(stable=True)
    eligible=cands[ranked[:12288]]
    layer=net.model.layers[0]
    gain=layer.input_layernorm.weight.float()
    input_power=torch.stack([(getattr(layer.self_attn,it).weight.float()*gain).square().mean(0)
                             for it in ("q_proj","k_proj","v_proj")]).mean(0)
    out_power=net.model.norm.weight.float().square()
    metric=.5*input_power/input_power.mean()+.5*out_power/out_power.mean()
    E=W.index_select(0,eligible[:,1]).float().square()*metric
    E=E/E.sum(-1,keepdim=True).clamp_min(1e-20)
    lower=E.topk(CUT,dim=1,largest=False).values.sum(-1)
    live=torch.ones(len(E),dtype=torch.bool,device=DEV)
    chosen,cut_cols,scalars=[],[],[]
    for i in range(GROUPS):
        seed=int(lower.masked_fill(~live,torch.inf).argmin())
        cols=E[seed].argsort(stable=True)[:CUT]
        for _ in range(4):
            cost=E.index_select(1,cols).sum(1).masked_fill(~live,torch.inf)
            take=cost.argsort(stable=True)[:ROWS]
            cols=E[take].sum(0).argsort(stable=True)[:CUT]
        cost=E.index_select(1,cols).sum(1).masked_fill(~live,torch.inf)
        take=cost.argsort(stable=True)[:ROWS]
        live[take]=False
        chosen.append(eligible[take])
        cut_cols.append(cols.sort().values)
        scalars.append({"group":i,"relative_metric_RMS":cost[take].sqrt().tolist(),
                        "logical_ids":eligible[take,0].tolist(),"output_probability_max_in_FIT":max_prob[eligible[take,0]].tolist()})
    idx=torch.stack(chosen)
    row_ids=idx[:,:,1].flatten()
    removed=torch.stack(cut_cols)
    if row_ids.unique().numel()!=N:
        raise ValueError("Same original exact physical row chosen twice")
    sorted_columns=torch.ones((GROUPS,WIDTH),device=DEV,dtype=torch.bool)
    sorted_columns.scatter_(1,removed,False)
    keep=sorted_columns.nonzero()[:,1].view(GROUPS,1,KEEP)
    values=W[row_ids].reshape(GROUPS,ROWS,WIDTH).gather(2,keep.expand(-1,ROWS,-1))
    unread=set(range(151936))-vocab
    audit={"native_weight_tied":net.model.embed_tokens.weight is head.weight,"old_exact_count":len(W),
            "exact_groups_shared_by_multiple_IDs":int((counts[:len(W)]>1).sum()),"native_rank128_rows":len(head.coefficients),
            "unencodable_logical_ids":len(unread),"physical_rows_exclusively_unencodable":len(set(logical[list(unread)].tolist())-
                                                                                         set(logical[list(vocab)].tolist())),
            "eligible_exact_pairs_count":len(selected),"frozen_FIT_observed_ids":len(seen),"protected_exact_parent_rows":len(blocked),
            "FIT_posterior_pool_count":len(eligible),"selected":scalars,"index_rows_shape":list(row_ids.shape)}
    return row_ids,removed,values,audit


def export(plan,rows,cols,weights):
    base=Path(plan["start"]["path"])
    TARGET.mkdir(exist_ok=True)
    values=load_file(base/"model.safetensors")
    initial=values["model.embed_tokens.weight"]
    mask=torch.ones(len(initial),dtype=torch.bool)
    mask[rows.cpu()]=False
    values["model.embed_tokens.weight"]=initial[mask].contiguous()
    for name in (*OLD.previous.DEPTH.prior.ASSETS,"vocabulary.safetensors"):
        shutil.copyfile(base/name,TARGET/name)
    save(TARGET/"config.json",{**read(base/"config.json"),"vocab_size":int(mask.sum())})
    save(TARGET/"mapping.json",{**read(base/"mapping.json"),"parameters":plan["parameters"]})
    temp=TARGET/"model.pending"
    save_file(values,temp,metadata={"format":"pt"})
    temp.replace(TARGET/"model.safetensors")
    save_file({"weight":weights.cpu().contiguous(),"selected_rows":rows.cpu().to(torch.int32).contiguous(),
               "removed_columns":cols.cpu().to(torch.int16).contiguous()},TARGET/PARTIAL)
    save(TARGET/META,{"old_exact_count":len(initial),"shrunk_fully_exact_count":int(mask.sum()),
         "native_sparse_exact_row_shape":[GROUPS,ROWS,KEEP],"original_tail_stage_sha256":sha256(SOURCE.STATE)})
    keep_hashes=(*OLD.previous.DEPTH.prior.FILES,"vocabulary.safetensors")
    native_files={f:sha256(TARGET/f) for f in keep_hashes}
    save(TARGET/SOURCE.MANIFEST,{**read(SOURCE.RELEASE),"tensor_and_mapping_sha256":native_files,"parameters":plan["parameters"]})
    original_set={f.name for f in base.iterdir() if f.is_file()}
    actual_size=sum(f.stat().st_size for f in TARGET.iterdir() if f.is_file())
    source_size=sum((base/f).stat().st_size for f in original_set)
    pad_budget=plan["equivalent_attention_budget_BF16_bytes"]
    stored_count=sum(w.numel() for w in values.values())+sum(v.numel() for v in load_file(TARGET/"vocabulary.safetensors").values())+weights.numel()
    if stored_count!=plan["parameters"] or source_size-actual_size<pad_budget:
        raise ValueError(f"Physical budget failed including compact index files: gross {source_size-actual_size}, goal {pad_budget}")
    previous=load_file(base/"model.safetensors")
    reread=load_file(TARGET/"model.safetensors")
    same=sum(k!="model.embed_tokens.weight" and v.view(torch.int16).equal(previous[k].view(torch.int16)) for k,v in reread.items())
    if same!=len(reread)-1:
        raise ValueError("Non-vocabulary original body BF16 values did not remain exact")
    save(REPORT/"construction.json",{**plan["start"],"path":str(TARGET),"parameters":stored_count,
         "original_total_directory_bytes":source_size,"compact_total_directory_bytes":actual_size,
         "actual_saved_bytes_inclusive_all_files":source_size-actual_size,"equivalent_attention_payload_BF16_bytes":pad_budget,
         "non_vocabulary_BF16_tensors_exact":same,"original_exact_rows":len(initial),"new_dense_rows":int(mask.sum()),
         "partial_exact_rows":N,"files":{**native_files,PARTIAL:sha256(TARGET/PARTIAL),META:sha256(TARGET/META)},
         "input_complement_manifest_sha256":sha256(TARGET/SOURCE.MANIFEST)})


def run(plan,registered):
    model=load_qwen_rank128_compact_value(plan["start"]["path"],DEV,SOURCE.STATE)
    rows,cols,weights,receipt=rank(model,plan)
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"geometry_and_actual_FIT_posterior":receipt})
    export(plan,rows,cols,weights)
    student=native(DEV)
    test=torch.tensor(plan["data"]["fit"]["web"][0]["input_ids"][:64],device=DEV)[None]
    with torch.inference_mode():
        codec=student.lm_head.codec
        fresh=codec.materialize()
        old=model.lm_head.weight
        changed=(fresh.view(torch.int16)!=old.view(torch.int16)).any(1).nonzero().flatten()
        same=not torch.any(~torch.isin(changed,rows))
        a=student(input_ids=test,use_cache=True)
        b=student.generate(input_ids=test,attention_mask=torch.ones_like(test),do_sample=False,max_new_tokens=8)
        if not same or not a.logits.isfinite().all() or a.logits.shape!=(1,64,151936) or b.shape!=(1,72):
            raise ValueError("Changed a nonselected old exact row or broke native full-vocab runtime")
    save(REPORT/"generation_probe.json",{"verified_original_151936_logits":list(a.logits.shape),
         "all_unselected_exact_rows_bitwise":bool(same),"same_tied_codec":student.model.embed_tokens.codec is codec,
         "cache_prefix":a.past_key_values.get_seq_length(),"greedy_tail":b[0,-8:].tolist(),
         "actual_different_rows":len(changed),"construction_sha256":sha256(REPORT/"construction.json")})
    del fresh,old,a
    attention=EX.native(DEV)
    teacher=OLD.EXCHANGE.QUALIFIED.native(DEV)
    roles={"qualified_3p1762":model,"near_equal_attention35":attention,"partial_vocab_shared":student}
    hit_ids={j for x in receipt["selected"] for j in x["logical_ids"]}
    panels=(("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
            ("original_probe",{(d,j+1):s for d,x in registered.items() for j,s in enumerate(x["probe"])}))
    verdict={}
    for label,seq in panels:
        reference=READOUT.run_reference(teacher,seq,DEV)
        scores={}
        for arm,net in roles.items():
            scores[arm]=READOUT.measure(net,arm,DEV,seq,reference)
        del reference
        stats=VALUES.by_domain(seq,scores)
        gate={k:VALUES.verdict({d:{"constrained":row[k]} for d,row in stats.items()}) for k in roles}
        file=REPORT/f"{label}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(file,[x for v in scores.values() for x in v])
        exposure={f"{d}:{j}":{"input_hits":sum(t in hit_ids for t in ids),"target_hits":sum(t in hit_ids for t in ids[1:])}
                  for (d,j),ids in seq.items()}
        verdict[label]={"native_probe_each_domain":stats,"gates":gate,"raw_sha256":sha256(file),
                        "new_partial_vocabulary_exposure":exposure}
        print("Fixed original-vocab coordinate witness",label,gate,flush=True)
    passed=all(x["gates"]["partial_vocab_shared"]["passed"] for x in verdict.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],
         "native_probes":verdict,"admitted_for_export":passed,"admitted_for_natural_qualification":passed,
         "fit_schedule_sha256":sha256(REPORT/"fit_schedule.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","export","fresh","run","utility"))
    a=p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if a.action in ("freeze","export"):
        settings=freeze()
        if a.action=="export" and not (REPORT/"static_rank_transfer.json").exists():
            run(*settings)
    else:
        with patch.multiple(SOURCE,REPORT=REPORT,WORK=WORK,OUT=OUT,STRICT=STRICT,ARM=ARM,native=native):
            SOURCE.continue_gate(a.action)
