"""Reallocate fixed Q/K alias slots by fresh paired NLL and pack unused BF16 gains."""

import argparse
from collections import Counter
import fcntl
import gc
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np
import torch
from safetensors import safe_open
import safetensors.torch as st
from tokenizers import Tokenizer

import olmo7b_qk_response_alias as source
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab

old, alg = source.old, source.alg
prior = source.exchange.page_source
read, save, digest = source.read, source.save, source.digest
REPORT = source.REPORT.with_name("qk_alias_reallocate")
WORK = source.WORK.with_name(REPORT.name)
OUT = WORK / "rank384_qk_alias_reallocate"
MAP = "packed_qk_gain_aliases.json"
PACKET, POOL, TOP, LIMIT = 4, 64, 8, 24
SIDES = ("q", "k")
FRESH_LENGTHS = (65, 65, 97, 129, 129, 193, 257, 257, 385, 513, 65, 129)


def documents(x):
    if isinstance(x, list):
        for y in x:
            yield from documents(y)
    elif isinstance(x, dict):
        if "id" in x and ("ids" in x or "source_sha256" in x or "host" in x):
            yield x
        else:
            for y in x.values():
                yield from documents(y)


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    file = REPORT / "protocol.json"
    if file.exists():
        plan = read(file)
        if any(digest(Path(p)) != h for p,h in plan["pins"].items()):
            raise ValueError("A frozen reallocation input changed")
        return plan
    bank = prior.refit.corpus.BANK
    protocol_files = set(source.REPORT.parent.glob("*/protocol.json")) | {alg.LOCK}
    blocked = {k:set() for k in ("id","source_sha256","host")}
    for p in sorted(protocol_files):
        for row in documents(read(p)):
            if not isinstance(row, dict):
                continue
            for k,v in blocked.items():
                if k in row and isinstance(row[k], str):
                    v.add(row[k])
    host_file = Path("data/query_c4_host_holdout/provenance.json")
    blocked["host"].update(r["canonical_hostname"] for r in read(host_file))
    archives = {}
    for p in bank:
        for row in documents(read(p)):
            if (row.get("domain")=="pg19_train" and "source_sha256" in row and len(row.get("ids",[]))>=129
                    and not any(row.get(k) in v for k,v in blocked.items())
                    and len(row["ids"])>len(archives.get(row["source_sha256"],{}).get("ids",[]))):
                archives[row["source_sha256"]] = row
    available = sorted(archives.values(), key=lambda r:hashlib.sha256(f"alias-real-nll-v1/pg/{r['id']}".encode()).digest())
    if len(available)<10:
        raise ValueError(f"Insufficient untouched PG19 TRAIN sources: {len(available)}")
    pg = [r | {"ids":r["ids"][:min(129 if i<4 else 257,len(r["ids"]))]} for i,r in enumerate(available[:10])]
    blocked["source_sha256"].update(r["source_sha256"] for r in pg)
    c4 = []
    tok = Tokenizer.from_file(str(old.PARENT/"tokenizer.json"))
    if digest(prior.TRAIN_C4) != prior.TRAIN_C4_SHA256:
        raise ValueError("Unexpected official C4 train corpus")
    with gzip.open(prior.TRAIN_C4,"rt",encoding="utf-8") as f:
        for index,line in enumerate(f):
            if index>=32768 or len(c4)==len(FRESH_LENGTHS):
                break
            identity = f"official-c4-en-train-00000/{index}"
            tag = hashlib.sha256(f"alias-real-nll-v1/c4/{identity}".encode()).digest()
            if tag[0]>6 or identity in blocked["id"]:
                continue
            text = json.loads(line)
            host = (urlsplit(text["url"]).hostname or "").lower().rstrip(".")
            body = hashlib.sha256(prior.canonical(text["text"]).encode()).hexdigest()
            if not host or host in blocked["host"] or body in blocked["source_sha256"]:
                continue
            ids = tok.encode(text["text"][:32768],add_special_tokens=False).ids
            length = FRESH_LENGTHS[len(c4)]
            if len(ids)<=length:
                continue
            start = int.from_bytes(tag[1:5],"big") % (len(ids)-length)
            c4.append({"domain":"c4_train","id":identity,"source_sha256":body,"host":host,
                       "token_offset":start,"ids":ids[start:start+length]})
            blocked["host"].add(host)
            blocked["source_sha256"].add(body)
    if len(c4)!=len(FRESH_LENGTHS):
        raise ValueError("Insufficient unseen C4 TRAIN hosts")
    inherited = source.freeze()
    check = read(prior.REPORT/"protocol.json")["check"]
    if any((p/"archive_check.json").exists() for p in (prior.REPORT,source.REPORT,source.exchange.REPORT,
                                                     prior.REPORT.with_name("grouped_qk_side_split"))):
        raise ValueError("The designated independent C4/PG19 set must still be sealed")
    for k in blocked:
        if {r[k] for r in pg+c4 if k in r} & {r[k] for r in check if k in r}:
            raise ValueError(f"Fresh FIT overlaps independent TRAIN in {k}")
    raw = source.WORK/"attention_pages.safetensors"
    files = {Path(__file__), Path(source.__file__), host_file, *protocol_files, *bank,
             source.REPORT/"fit_selection.json",raw,alg.RECEIPT, prior.TRAIN_C4}
    plan = {k:inherited[k] for k in ("parameters","parent_files","teacher_files","fit_bounds",
                                     "min_c4_mean_gain","seed")}
    plan |= {"pins":{str(p):digest(p) for p in sorted(files)},"fit":pg+c4,"check":check,
             "check_bounds":list(old.CHECK_GATES),"packet_size":PACKET,"pool":POOL,"beam":TOP,
             "max_planes":LIMIT,
             "objective":"Previously protected options can enter; their old local score only orders a pool of 64 "
                         "unique heads. Fixed, disjoint four-plane packets are ranked by the new paired native "
                         "language loss and tail gates. Evaluate all sixteen packets and the old 24-plane control. "
                         "Keep the eight best packets and greedily join at most six by evaluating the three best "
                         "additive page-loss predictions with full native BF16 after each join. Select the best "
                         "exact native checkpoint among this path with the frozen language gates lexicographically "
                         "first. Physically store only existing retained gains and selected missing-axis gains. "
                         "Use independent TRAIN and official gates only after fresh FIT passes."}
    save(file,plan)
    return plan


def recover(model, device):
    path = source.WORK/"attention_pages.safetensors"
    values = st.load_file(path)["page_query_delta_kl"].numpy()
    initial = source.freeze()
    domains = [[i for i,r in enumerate(initial["fit"]) if r["domain"]==d] for d in old.DOMAINS]
    teacher = alg.Weights(prior.refit.TEACHER)
    masks = alg.white.all_masks(read(old.PARENT/"config.json"))
    all_rows, eligible = [], 0
    for di,depth in enumerate(source.DEPTHS):
        banks = alg.inherited.weight_pairs(teacher,depth,device)
        layer = model.model.layers[depth].self_attn
        dest, valid, banks = source.proposals(layer,masks[depth].to(device),banks)
        for h in range(32):
            candidates = []
            for j in valid[h].nonzero().flatten().tolist():
                stats = values[:,di,h,j]
                mean = max(float(stats[q,0].mean()) for q in domains)
                tail = max(float(stats[q,1].max()) for q in domains)
                harm = max(float((stats[q,0]>0).mean()) for q in domains)
                if mean>=-1e-7 or tail>initial["local_p90_cap"] or harm>initial["local_harm_share"]:
                    continue
                eligible += 1
                aliases = {side:{"source":[128*h+i for i in src[h,j].tolist()],
                                 "destination":[128*h+i for i in dest[h,j].tolist()],
                                 "coefficient":scale[h,j].tolist()}
                           for side,(src,scale) in zip(SIDES,banks,strict=True)}
                candidates.append({"depth":depth,"head":h,"plane":int(dest[h,j,0]),
                                   "mean":mean,"tail":tail,"harm":harm,"aliases":aliases})
            if candidates:
                all_rows.append(min(candidates,key=lambda x:(x["mean"],x["tail"],x["plane"])))
    if eligible != read(source.REPORT/"fit_selection.json")["counts"]["protected"]:
        raise ValueError("The recovered protected alias bank differs from the archived options")
    return sorted(all_rows,key=lambda x:(x["mean"],x["depth"],x["head"]))[:POOL],eligible


def score(rows,plan):
    return prior.robust_page_score(prior.prior.score_rows(rows,plan),plan)


def priority(result, plan):
    districts = result["domains"].values()
    measured = max(x[k]/limit for x in districts for k,limit in
                   zip(("mean_nll","worst_document_nll","mean_kl"),plan["fit_bounds"],strict=True))
    c4 = result["domains"]["c4_train"]["mean_nll"]
    c4_target = 1+(c4+plan["min_c4_mean_gain"])/plan["fit_bounds"][0]
    trim = result["remaining_c4_mean_without_best_page"]
    return (not result["fit_guard_pass"],max(measured,c4_target,1+trim/plan["fit_bounds"][0]),c4,trim)


@torch.inference_mode()
def fit(plan, device):
    alg.inherited.must_verify(old.PARENT,plan["parent_files"])
    alg.inherited.must_verify(prior.refit.TEACHER,plan["teacher_files"])
    model = old.load_paired_parent_vocab(old.PARENT,device)
    pool,eligible = recover(model,device)
    if len(pool)!=POOL:
        raise ValueError("Too few distinct protected heads for disjoint packet selection")
    packets = [pool[i::POOL//PACKET] for i in range(POOL//PACKET)]
    scores, controls = {}, {}
    with old.olmo_layer_rope(model):
        baseline,_ = old.baseline(model,plan["fit"],False)
        def measure(rows):
            with source.install(model,rows):
                return score(old.measure(model,plan["fit"],baseline,{},{},{}),plan)
        control_rows = read(source.REPORT/"fit_selection.json")["selection"]["protected"]
        controls["previous_protected"] = measure(control_rows)
        for i, rows in enumerate(packets):
            scores[(i,)] = measure(rows)
            print("Native alias packet",i,priority(scores[(i,)],plan),flush=True)
        best = sorted(scores,key=lambda key:(priority(scores[key],plan),key))[:TOP]
        path = [best[0]]
        for _ in range(2,LIMIT//PACKET+1):
            previous = path[-1]
            predicted = {}
            for key in best:
                if key[0] in previous:
                    continue
                now = tuple(sorted(previous+key))
                left,right = (scores[k]["documents"] for k in (previous,key))
                joined = {i:{k:(x[k]+right[i][k] if k in ("nll_delta_nats","kl_nats") else x[k])
                             for k in x} for i,x in left.items()}
                predicted[now] = priority(score(joined,plan),plan)
            finalists = sorted(predicted,key=lambda k:(predicted[k],k))[:3]
            for key in finalists:
                scores[key] = measure([x for i in key for x in packets[i]])
            path.append(min(finalists,key=lambda k:(priority(scores[k],plan),k)))
        winner = min(scores,key=lambda k:(priority(scores[k],plan),len(k),k))
        chosen = [x for i in winner for x in packets[i]]
    result = {"protocol_sha256":digest(REPORT/"protocol.json"),"protected_bank_candidates":eligible,
              "pool":pool,"packet_paths":[list(x) for x in path],"winner":list(winner),"selected":chosen,
              "scores":{",".join(map(str,k)):v for k,v in scores.items()},"controls":controls,
              "admitted":scores[winner]["fit_guard_pass"]}
    save(REPORT/"fit_selection.json",result)
    return result


class PackedGain(torch.nn.Module):
    """Retain physical BF16 gains; restore the native logical order per forward."""
    def __init__(self, packed, keep, src, dst, width, epsilon):
        super().__init__()
        self.weight = torch.nn.Parameter(packed, requires_grad=False)
        self.register_buffer("keep",keep,persistent=False)
        self.register_buffer("src",src,persistent=False)
        self.register_buffer("dst",dst,persistent=False)
        self.width = width
        self.epsilon = epsilon

    def forward(self, x):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1,keepdim=True)+self.epsilon)
        gain = self.weight.new_zeros(self.width).index_copy_(-1,self.keep,self.weight[:self.keep.numel()])
        y = (gain * value).to(x.dtype)
        aliases = (y.index_select(-1,self.src).float()*self.weight[self.keep.numel():].float()).to(x.dtype)
        return y.index_copy_(-1,self.dst,aliases)


def export(plan, chosen):
    draft = OUT.with_name(OUT.name+".partial")
    draft.mkdir()
    base = old.PARENT
    original = st.load_file(base/"model.safetensors")
    mutable, layout = dict(original), {}
    masks = read(base/"config.json")
    aliases = source.alias_rows(chosen)
    for i in range(len(masks["compact_query"])):
        for role,side in zip(("compact_query","compact_key"),SIDES,strict=True):
            keep = masks[role][i]["keep"]
            key = f"model.layers.{i}.self_attn.{side}_norm.weight"
            recipe = aliases.get(i,{}).get(side,{"source":[],"destination":[],"coefficient":[]})
            gain = original[key]
            mask = torch.ones(len(gain),dtype=torch.bool)
            mask[keep] = False
            if torch.count_nonzero(gain[mask]):
                raise ValueError("Only inherited native zero-gain slots can be packed")
            mutable[key] = torch.cat((gain[keep],torch.tensor(recipe["coefficient"],dtype=gain.dtype)))
            if len(mutable[key])>=len(gain):
                raise ValueError("Packing must physically remove BF16 values")
            layout[key] = {"source":recipe["source"],"destination":recipe["destination"]}
    st.save_file(mutable,draft/"model.safetensors",metadata={"format":"pt"})
    save(draft/MAP,layout)
    for f in base.iterdir():
        if f.is_file() and f.name!="model.safetensors":
            (draft/f.name).hardlink_to(f)
    with safe_open(draft/"model.safetensors",framework="pt") as verified:
        for k,value in mutable.items():
            if not torch.equal(verified.get_tensor(k).view(torch.int16),value.view(torch.int16)):
                raise ValueError(f"BF16 checkpoint readback mismatch: {k}")
    draft.rename(OUT)
    removed = sum(original[k].numel()-mutable[k].numel() for k in layout)
    result = {"checkpoint":str(OUT),"alias_planes":len(chosen),"packed_norms":len(layout),
              "removed_bf16":removed,"physical_parameters":plan["parameters"]-removed,
              "alias_count":sum(len(x["source"]) for x in layout.values()),
              "checkpoint_bytes_saved":sum(f.stat().st_size for f in base.iterdir() if f.is_file())-
                                       sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),
              "model_sha256":digest(OUT/"model.safetensors")}
    save(REPORT/"physical_audit.json",result)
    return result


def load_packed(path, device):
    """Reuse the original loader with dense zero-gain validation, then install packed modules."""
    path = Path(path)
    recipes = read(path/MAP)
    config = read(path/"config.json")
    payload = {}
    load_file = st.load_file
    def expand(file, *args, **kwargs):
        result = load_file(file,*args,**kwargs)
        if Path(file)!=path/"model.safetensors":
            return result
        for key,recipe in recipes.items():
            _,_,depth,_,name,_ = key.split(".")
            spec = config["compact_query" if name=="q_norm" else "compact_key"][int(depth)]
            keep = torch.tensor(spec["keep"])
            src = torch.tensor(recipe["source"],dtype=torch.long)
            dst = torch.tensor(recipe["destination"],dtype=torch.long)
            w = result[key]
            width = config["hidden_size"]
            if (w.dtype!=torch.bfloat16 or w.shape!=(len(keep)+len(dst),) or len(src)!=len(dst)
                    or not torch.isfinite(w).all() or torch.isin(dst,keep).any()
                    or not torch.isin(src,keep).all() or not torch.equal(src//128,dst//128)
                    or len(set(dst.tolist()))!=len(dst) or (dst<0).any() or (dst>=width).any()
                    or next(i for i in range(width) if i not in spec["keep"]) in dst.tolist()):
                raise ValueError(f"Invalid packed native Q/K gain mapping: {key}")
            payload[key] = (w,keep,src,dst,width)
            result[key] = w.new_zeros(width).index_copy_(-1,keep,w[:len(keep)])
        return result
    with patch.object(st,"load_file",expand):
        model = load_paired_parent_vocab(path,device)
    for key,(w,keep,src,dst,width) in payload.items():
        parent, name, _ = key.rsplit(".",2)
        layer = model.get_submodule(parent)
        old_norm = getattr(layer,name)
        values = [t.to(device) for t in (w,keep,src,dst)]
        setattr(layer,name,PackedGain(*values,width,old_norm.variance_epsilon))
    return model


@torch.inference_mode()
def verify(plan, result, audit, device):
    parent = old.load_paired_parent_vocab(old.PARENT,device)
    chosen = result["selected"]
    candidate = load_packed(OUT,device)
    n = sum(p.numel() for p in candidate.parameters())
    if n!=audit["physical_parameters"]:
        raise ValueError(f"Wrong cold parameter count: {n}")
    doc = plan["fit"][0]
    ids = torch.tensor(doc["ids"][:129],device=device)[None]
    with old.olmo_layer_rope(parent), source.install(parent,chosen),old.olmo_layer_rope(candidate):
        expected = parent(input_ids=ids,use_cache=False).logits
        physical = candidate(input_ids=ids,use_cache=False).logits
    if not torch.equal(expected.view(torch.int16),physical.view(torch.int16)):
        raise ValueError("Physically packed gains changed the native BF16 reference")
    save(REPORT/"cold_pack_witness.json",{"same_bf16_logits":physical.numel(),"fit_id":doc["id"],
                                        "parameters":n,"model_sha256":audit["model_sha256"]})
    if not result["admitted"]:
        return False
    with old.olmo_layer_rope(parent),old.olmo_layer_rope(candidate):
        gold,_ = old.baseline(parent,plan["check"],False)
        values = old.measure(candidate,plan["check"],gold,{},{},{})
    independent = old.summaries({"cold":values},plan["check_bounds"])["cold"]
    independent["page_advantage"] = independent["domains"]["c4_train"]["mean_nll"]<=-plan["min_c4_mean_gain"]
    independent["passed"] &= independent["page_advantage"]
    independent["model_sha256"] = audit["model_sha256"]
    save(REPORT/"archive_check.json",independent)
    return independent["passed"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","fit"))
    cli.add_argument("--device",type=int,choices=(4,5),default=4)
    args = cli.parse_args()
    plan = freeze()
    if args.stage=="freeze":
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    with (old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (REPORT/"outcome.json").exists():
            return
        winner=fit(plan,device)
        gc.collect()
        torch.cuda.empty_cache()
        audit=export(plan,winner["selected"])
        admitted=verify(plan,winner,audit,device)
        save(REPORT/"outcome.json",{"native_fit_pass":winner["admitted"],"archive_pass":admitted,
                                    "independent_opened":winner["admitted"],"original_opened":False,
                                    "eligible_for_original":admitted,"physical_parameters":audit["physical_parameters"]})


if __name__=="__main__":
    main()
