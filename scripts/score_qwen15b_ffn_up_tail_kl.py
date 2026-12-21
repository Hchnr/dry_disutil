"""Distill rare training KL into the fixed BF16 Qwen up-row alias coefficients."""

import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256 as digest
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import score_qwen15b_ffn_up_alias as alias
from safetensors.torch import load_file, safe_open, save_file
from tokenizers import Tokenizer
import torch
from torch import nn

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value

REPORT=alias.REPORT.with_name("qwen15b_rank128_ffn_up_tail_kl")
WORK=alias.WORK.with_name(REPORT.name)
TARGET=WORK/alias.ARM
DEVICE=alias.DEVICE
READOUT,VALUES=alias.READOUT,alias.VALUES
DOMAINS=("web","en","ar","hi","ja","ru","zh")
WIKI=Path("data/eval/wiki_train.jsonl")
C4=Path("data/query_folded_kl_training/training.jsonl")
OPUS=Path("data/opus100_body_exchange_train/manifest.json")
OPUS_EXTENDED=Path("/tmp/dry_disutil_20261218/qwen15b_joint_tail_posterior/official_opus_train/official_train_manifest.json")
T,STEPS,LR,MAX_CHANGE,ROW_FRACTION=192,10,.012,.08,.25
read=alias.read


def prior_official_rows():
    numbers, marks, refs = set(), set(), []
    for folder in sorted(alias.REPORT.parent.glob("qwen15b*")):
        if folder == REPORT:
            continue
        for path in sorted((*folder.rglob("plan.json"), *folder.rglob("protocol.json"))):
            before = len(numbers), len(marks)
            queue = [read(path)]
            while queue:
                row = queue.pop()
                if isinstance(row, tuple | list):
                    queue.extend(v for v in row if isinstance(v, dict | list))
                elif isinstance(row, dict):
                    for key, values in row.items():
                        if key in ("rows", "row_ids", "official_opus_rows") and isinstance(values, list):
                            numbers.update(n for n in values if isinstance(n, int) and n >= 4096)
                        if key=="normalized_sha256" and isinstance(values, list):
                            marks.update(x for x in values if isinstance(x, str))
                    queue.extend(v for v in row.values() if isinstance(v, dict | list))
            if before != (len(numbers), len(marks)):
                refs.append(path)
    return numbers, marks, refs


def prepare_training(tokenizer, old_fit):
    (ids, hashes, hosts, words), refs=alias.prior.prior_registry(old_fit)
    train={d:[] for d in DOMAINS}
    guard={d:[] for d in DOMAINS}

    def choose(domain, pool, source):
        def key(r):
            return digest(("qwen-up-tail-kl-train/"+domain+"/"+r["id"]).encode()).digest()

        total=[]
        for row in sorted(pool,key=key):
            text=row["text"]
            mark=digest(text.strip().encode()).hexdigest()
            prefix=digest(VALUES.text_key(text).encode()).hexdigest()
            site=row.get("host")
            if row["id"] in ids or mark in hashes or prefix in hashes or site in hosts:
                continue
            tokens=tokenizer.encode(text,add_special_tokens=False).ids
            starts=range(0,len(tokens)-T+1,T//4)
            for offset in starts:
                block=tokens[offset:offset+T]
                shingles=VALUES.shingles(block)
                if len(block)!=T or words&shingles:
                    continue
                out={"id":row["id"],"source":row.get("source",str(source)),"host":site,"input_ids":block,
                     "source_token_offset":offset,"source_text_sha256":mark,"normalized_prefix_sha256":prefix}
                if "official_opus_rows" in row:
                    out["official_opus_rows"]=row["official_opus_rows"]
                total.append(out)
                ids.add(row["id"])
                hashes.update((mark,prefix))
                if site:
                    hosts.add(site)
                words.update(shingles)
                break
            if len(total)==3:
                break
        if len(total)!=3:
            raise ValueError(f"Protection against old train or benchmark overlap leaves {domain}={len(total)}/3")
        train[domain],guard[domain]=total[:2],total[2:]

    manifest=C4.parent/"manifest.json"
    official=read(manifest)
    c4rows={}
    for group in ("fit","probe"):
        c4rows.update({x["id"]:x for x in official[group] if x["domain"]=="web"})
    if sha256(C4)!=official["corpus_sha256"]:
        raise ValueError("Pinned C4 train sample changed")
    cases=[row|{"host":c4rows[row["id"]]["host"]} for row in map(json.loads,C4.read_text().splitlines()) if row["id"] in c4rows]
    choose("web",cases,C4)
    wiki_manifest=WIKI.parent/"manifest.json"
    if sha256(WIKI)!=read(wiki_manifest)["wiki_train"]["sha256"]:
        raise ValueError("Pinned WikiText-2 train snapshot changed")
    choose("en",map(json.loads,WIKI.read_text().splitlines()),WIKI)
    refs=[*refs,manifest,C4,wiki_manifest,WIKI,OPUS]
    layout=read(OPUS)
    if layout["split"]!="train":
        raise ValueError("Expected original OPUS release train metadata")
    from score_qwen15b_split_tail_directions import normalize

    seen_rows, seen_line_hashes, history_refs = prior_official_rows()
    extra=read(OPUS_EXTENDED)
    if extra["split"]!="train":
        raise ValueError("The fallback OPUS collection must be pinned to the official train split")
    refs.extend([*history_refs, OPUS_EXTENDED])
    for d in DOMAINS[2:]:
        pair=layout["language_pairs"][d]
        old_spec=layout["sources"][pair]
        source_files=[(Path(old_spec["path"]),old_spec["sha256"])]
        source_files.extend((Path(z["file"]),z["sha256"]) for z in extra["files"] if z["pair"]==pair)
        cases=[]
        for file, expected in source_files:
            if sha256(file)!=expected:
                raise ValueError(f"Pinned OPUS train changed for {d}")
            refs.append(file)
            rows=[x for x in read(file)["rows"] if x["row_idx"] not in seen_rows
                  and digest(normalize(x["row"]["translation"][d]).encode()).hexdigest() not in seen_line_hashes]
            # Each source's fixed row blocks are disjoint after excluding historic evaluation indexes.
            for k in range(0,len(rows)-7,24):
                group=rows[k:k+24]
                cases.append({"id":f"opustrain/{pair}/{d}/{group[0]['row_idx']}",
                              "source":str(file),"text":"\n".join(item["row"]["translation"][d] for item in group),
                              "official_opus_rows":[x["row_idx"] for x in group]})
        choose(d,cases,OPUS)
    return train,guard,refs


def freeze():
    _,old,_,counts=alias.SPARSE.DEPTH.prior.calibration.inputs()
    path=REPORT/"plan.json"
    if path.exists():
        p=read(path)
        for name,expected in p["source_sha256"].items():
            if sha256(Path(name))!=expected:
                raise ValueError(f"Frozen distillation source changed: {name}")
        return p,old
    source=read(alias.REPORT/"plan.json")
    packed=read(alias.REPORT/"construction.json")["arms"][alias.ARM]
    if counts["fit"]!=3584 or packed["persistent_alias_coefficient_count"]!=3072:
        raise ValueError("Distillation requires the earlier 3,072-coefficient package")
    tok=Tokenizer.from_file(str(Path(packed["path"])/"tokenizer.json"))
    train,guard,train_refs=prepare_training(tok,old)
    merged={d:{**v,"new_fit":[x["input_ids"] for x in train[d]],
                    "new_train_guard":[x["input_ids"] for x in guard[d]]} for d,v in old.items()}
    with patch.object(alias.prior,"REPORT",REPORT):
        blind,excluded,blind_refs=alias.prior.new_cohort(tok,merged)
    refs={Path(__file__),Path(alias.__file__),Path(alias.prior.__file__),Path(READOUT.__file__),
          Path("src/drydistill/qwen_ffn_up_alias.py"),alias.REPORT/"plan.json",alias.REPORT/"fit_schedule.json",
          alias.REPORT/"construction.json",alias.REPORT/"static_rank_transfer.json",
          Path(packed["path"])/alias.INDICES,*train_refs,*blind_refs}
    plan={**{k:source[k] for k in ("start","teacher","teacher_parameters","parameters")},
          "source_sha256":{str(p):sha256(p) for p in sorted(refs)},
          "previous_alias_control":packed,"previous_fit":source["data"]["fit"],
          "data":{"fit":train,"src_fit":source["data"]["fit"],"train_guard":guard,"blind":blind},
          "registry_exclusions":excluded,"device":DEVICE,"original_fit_tokens":counts["fit"],
          "extra_fit_input_tokens":2*T*len(DOMAINS),"new_train_guard_input_tokens":T*len(DOMAINS),
          "train": {"steps":STEPS,"adam_lr":LR,"coefficient_max_absolute_change":MAX_CHANGE,
                    "coefficient_max_row_relative_l2_change":ROW_FRACTION,"tail_quantile":.875,
                    "frozen_probability_weight_half_tail_half_uniform":True},
          "objective":"Only change the original 3072 alias coefficients. Whole-decoder full-vocabulary KL "
                      "to unchanged same-vocabulary 3.1762% parent, evenly weighting seven domains and documents. "
                      "Within each document, half uniform and half on highest 1/8 of teacher-to-old-alias "
                      "token KL values measured before optimization. Actual BF16 forward, differentiable "
                      "cast from FP32 coefficient master. Ten steps, cycle fixed hashed within-domain "
                      "document ordering, one doc per domain per step. Post-step initial-relative trust region "
                      "and one fixed endpoint; guard only reports de-duplicated independent training sections.",
          "gates":source["gate"],"original_probe_from_alias_lock":True}
    save(path,plan)
    return plan,old


def normal_frozen(model):
    """Keep sharing while making frozen inference allocations safe for activation gradients."""
    ps,buf={},{}
    for layer in model.modules():
        for name,weight in layer._parameters.items():
            if weight is None:
                continue
            if id(weight) not in ps:
                ps[id(weight)]=nn.Parameter(weight.detach().clone(),requires_grad=False)
            layer._parameters[name]=ps[id(weight)]
        for name,value in layer._buffers.items():
            if value is None or not value.is_inference():
                continue
            if id(value) not in buf:
                buf[id(value)]=value.clone()
            layer._buffers[name]=buf[id(value)]
    return model.requires_grad_(False).eval()


def train_forward(module,coef):
    def run(state):
        up=module.up_proj(state)
        selected=up[...,module.parent_rows].float()
        aliases=(selected*coef.to(torch.bfloat16).float()).sum(-1).to(up.dtype)
        full=up.new_empty((*up.shape[:-1],module.width))
        full.index_copy_(-1,module.kept_rows,up)
        full.index_copy_(-1,module.target_rows,aliases)
        return module.down_proj(module.act_fn(module.gate_proj(state))*full)
    return run


def sequences(plan,old):
    fit={d:[(f"registered-fit/{d}/{j}",x) for j,x in enumerate(old[d]["fit"])]
         +[(r["id"],r["input_ids"]) for r in plan["data"]["fit"][d]] for d in DOMAINS}
    for d in fit:
        fit[d].sort(key=lambda row:digest(("up-tail-training-order/"+row[0]).encode()).digest())
    guard={d:[(r["id"],r["input_ids"]) for r in plan["data"]["train_guard"][d]] for d in DOMAINS}
    return fit,guard


@torch.no_grad()
def targets(teacher,initial,sections,guard):
    samples={}
    notes={}
    for d,specs in sections.items():
        for name,words in specs:
            inputs=torch.tensor([words],device=DEVICE)
            p=teacher.model(input_ids=inputs,use_cache=False).last_hidden_state[0,:-1]
            s=initial.model(input_ids=inputs,use_cache=False).last_hidden_state[0,:-1]
            pcs=[]
            token_kl=[]
            for h1,h2 in zip(p.split(READOUT.CHUNK),s.split(READOUT.CHUNK),strict=True):
                a,b=teacher.lm_head(h1).contiguous(),initial.lm_head(h2)
                if a.shape[-1]!=151936 or a.dtype!=torch.bfloat16 or b.shape!=a.shape:
                    raise ValueError("This training target must retain the complete logical softmax")
                aa,bb=a.float().log_softmax(-1),b.float().log_softmax(-1)
                token_kl.append((aa.exp()*(aa-bb)).sum(-1,dtype=torch.float64).float())
                pcs.append(a)
            kls=torch.cat(token_kl)
            tail=torch.argsort(kls,descending=True,stable=True)[:max(1,(len(kls)+7)//8)].sort().values
            hard=torch.full_like(kls,0.5/len(kls))
            hard[tail]+=0.5/len(tail)
            prefix="train_guard/" if guard else "fit/"
            notes[prefix+d+"/"+name]={"tokens":inputs.numel(),"KL_mean":float(kls.mean()),"KL_tail":float(kls[tail].mean()),
                                      "tail_positions":tail.tolist()}
            samples[d,name]=(inputs,pcs,hard,tail)
    return samples,notes


def one_document(model,sample):
    ids,teachers,weight,_=sample
    hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
    head=hidden.detach().requires_grad_(True)
    a=0
    kls=[]
    for x,y in zip(head.split(READOUT.CHUNK),teachers,strict=True):
        n=len(x)
        p=y.float().log_softmax(-1)
        q=model.lm_head(x).float().log_softmax(-1)
        kl=(p.exp()*(p-q)).sum(-1)
        contribution=(kl*weight[a:a+n]).sum()/len(DOMAINS)
        contribution.backward()
        a+=n
        kls.append(float(contribution.detach())*len(DOMAINS))
    hidden.backward(head.grad)
    return sum(kls)


@torch.no_grad()
def final_guard(model,guard):
    notes={}
    for (d,name),(ids,teachers,_,tail) in guard.items():
        state=model.model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
        values=[]
        for x,reference in zip(state.split(READOUT.CHUNK),teachers,strict=True):
            p=reference.float().log_softmax(-1)
            q=model.lm_head(x).float().log_softmax(-1)
            values.append((p.exp()*(p-q)).sum(-1,dtype=torch.float64).float())
        all_kl=torch.cat(values)
        notes["train_guard/"+d+"/"+name]={"tokens":ids.numel(),"KL_mean":float(all_kl.mean()),
                                         "KL_tail":float(all_kl[tail].mean())}
    return notes


def fit(plan,old,teacher,model):
    fit_order,guard_order=sequences(plan,old)
    fit_targets,before_fit=targets(teacher,model,fit_order,False)
    guards,before_guard=targets(teacher,model,guard_order,True)
    records={}
    started=monotonic()
    save(REPORT/"training_exposure.json",{"rule":"fit-only initial teacher KL rank before optimization",
                                          "fit":before_fit,"guard":before_guard,
                                          "plan_sha256":sha256(REPORT/"plan.json")})
    print("Frozen true full-word training tail weights",
          sum(v["tokens"] for v in before_fit.values()),sum(v["tokens"] for v in before_guard.values()),flush=True)
    normal_frozen(model)
    modules={i:model.model.layers[i].mlp for i in alias.LAYERS}
    masters={i:nn.Parameter(m.up_coefficients.float().clone(),requires_grad=True) for i,m in modules.items()}
    initial={i:x.detach().clone() for i,x in masters.items()}
    optimizer=torch.optim.Adam(list(masters.values()),lr=LR,fused=True)
    with ExitStack() as hooks:
        for i,module in modules.items():
            hooks.enter_context(patch.object(module,"forward",train_forward(module,masters[i])))
        for step in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            chosen={d:fit_order[d][step%len(fit_order[d])][0] for d in DOMAINS}
            loss={d:one_document(model,fit_targets[d,name]) for d,name in chosen.items()}
            if any(x.grad is None or not torch.isfinite(x.grad).all() for x in masters.values()):
                raise ValueError("Nonfinite tail-focused alias gradient")
            torch.nn.utils.clip_grad_norm_(masters.values(),.125)
            optimizer.step()
            with torch.no_grad():
                for i,coef in masters.items():
                    start=initial[i]
                    step_delta=(coef-start).clamp(-MAX_CHANGE,MAX_CHANGE)
                    limit=ROW_FRACTION*start.norm(dim=-1,keepdim=True)
                    actual=step_delta.norm(dim=-1,keepdim=True).clamp_min(1e-20)
                    coef.copy_(start+step_delta*(limit/actual).clamp_max(1))
            records[str(step+1)]={"fit_document":chosen,"weighted_kl_each_domain":loss}
            print("Tail KL fixed update",step+1, {d:round(x,7) for d,x in loss.items()},flush=True)
        last_guard=final_guard(model,guards)
    changes={}
    for i,coef in masters.items():
        x=coef.detach().to(torch.bfloat16)
        modules[i].up_coefficients.data.copy_(x)
        changes[f"model.layers.{i}.mlp.up_coefficients"]=x.cpu().contiguous()
    save(REPORT/"fit_schedule.json",{"updates":records,"guard_before":before_guard,"guard_after":last_guard,
                                    "fit_seconds":monotonic()-started,"updated_physical_coefficients":3072})
    return changes


def export(plan,changed):
    base=Path(plan["previous_alias_control"]["path"])
    TARGET.mkdir(exist_ok=True)
    originals=load_file(base/"model.safetensors")
    if set(changed)!={f"model.layers.{i}.mlp.up_coefficients" for i in alias.LAYERS}:
        raise ValueError("Only pre-existing alias coefficients are allowed to change")
    if any(v.shape!=originals[k].shape or v.dtype!=torch.bfloat16 for k,v in changed.items()):
        raise ValueError("Frozen alias factor budget changed")
    bits=sum(int(changed[k].view(torch.int16).ne(originals[k].view(torch.int16)).sum()) for k in changed)
    save_file(originals|changed,TARGET/"model.safetensors",metadata={"format":"pt"})
    for p in base.iterdir():
        if p.is_file() and p.name not in ("model.safetensors",alias.SOURCE.MANIFEST):
            q=TARGET/p.name
            if not q.exists():
                q.hardlink_to(p)
    files={name:sha256(TARGET/name) for name in (*alias.SPARSE.DEPTH.prior.FILES,"vocabulary.safetensors")}
    save(TARGET/alias.SOURCE.MANIFEST,read(base/alias.SOURCE.MANIFEST)|{"tensor_and_mapping_sha256":files})
    with safe_open(TARGET/"model.safetensors",framework="pt",device="cpu") as actual:
        if any(not actual.get_tensor(k).view(torch.int16).equal((changed.get(k,v)).view(torch.int16))
               for k,v in originals.items()):
            raise ValueError("Unexpected changed BF16 payload on readback")
    for f in (alias.INDICES,alias.SOURCE.MANIFEST):
        files[f]=sha256(TARGET/f)
    before,after=[sum(p.stat().st_size for p in path.iterdir() if p.is_file()) for path in (base,TARGET)]
    if before!=after or files[alias.INDICES]!=plan["previous_alias_control"]["files"][alias.INDICES]:
        raise ValueError("Matched original disk budget or alias ID map changed")
    stage={"path":str(TARGET),"files":files,"parameters":plan["parameters"],"directory_bytes":after,
           "updated_alias_BF16_bits":bits,"compared_coefficient_count":sum(v.numel() for v in changed.values()),
           "other_bitwise_identical_tensors":len(originals)-len(changed)}
    save(REPORT/"construction.json",stage|{"arms":{alias.ARM:stage},"fit_sha256":sha256(REPORT/"fit_schedule.json")})


def native(device):
    with patch.object(alias,"REPORT",REPORT):
        return alias.native(device)


@torch.no_grad()
def verify(plan,model):
    reloaded=native(DEVICE)
    ids=torch.tensor([plan["previous_fit"]["web"][0]["input_ids"][:64]],device=DEVICE)
    a=model(input_ids=ids,use_cache=True)
    b=reloaded(input_ids=ids,use_cache=True)
    count=sum(x.numel() for x in reloaded.parameters())
    exact=a.logits.view(torch.int16).equal(b.logits.view(torch.int16))
    cache=all(x.view(torch.int16).equal(y.view(torch.int16))
              for m,n in zip(a.past_key_values.layers,b.past_key_values.layers,strict=True)
              for x,y in ((m.keys,n.keys),(m.values,n.values)))
    if not exact or not cache or count!=plan["parameters"]:
        raise ValueError("Replayed updated BF16 weights differ from the actual packed model")
    generated=reloaded.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=8)
    if generated.shape!=(1,72) or b.logits.shape[-1]!=151936:
        raise ValueError("Unexpected native full-word generation")
    save(REPORT/"generation_probe.json",{"full_logits_bitwise":exact,"all_KV_bitwise":cache,"parameters":count,
                                        "logits_shape":list(b.logits.shape),"greedy8_ids":generated[0,-8:].tolist()})
    return reloaded


def run(plan,old):
    teacher=load_qwen_rank128_compact_value(plan["start"]["path"],DEVICE,alias.SOURCE.STATE)
    current=alias.native(DEVICE)
    change=fit(plan,old,teacher,current)
    export(plan,change)
    student=verify(plan,current)
    previous=alias.native(DEVICE)
    with patch.object(alias,"REPORT",REPORT):
        alias.score(plan,old,teacher,{alias.ARM:student,"previous_fixed_alias":previous})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","freeze","fresh","utility"))
    args=p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    with (REPORT/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,old=freeze()
        if args.action=="run":
            run(plan,old)
        elif args.action!="freeze":
            if not read(REPORT/"static_rank_transfer.json")["admitted_for_natural_qualification"]:
                raise ValueError("No qualification run for a candidate rejected by the frozen endpoints")
            sources=alias.SOURCE
            with patch.multiple(sources,REPORT=REPORT,WORK=WORK,ARM=alias.ARM,native=native,DEVICE=DEVICE,
                                OUT=REPORT/"fresh_capacity_screen",STRICT=REPORT/"strict_prior_natural"):
                sources.continue_gate(args.action)


if __name__=="__main__":
    main()
