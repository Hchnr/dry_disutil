"""Near-equal byte Qwen FFN weight-only tile removal under causal VJP guards."""

import argparse
from collections import defaultdict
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

import score_qwen15b_partial_exact_vocab_rows as old
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_ffn_down_tiles import INDICES,TILE,load_ffn_down_tiles


EX,OLD,SOURCE,VALUES,READOUT,DEV=old.EX,old.OLD,old.SOURCE,old.VALUES,old.READOUT,old.DEV
DEPTH=OLD.previous.DEPTH
REPORT=old.REPORT.with_name("qwen15b_rank128_sparse_down_tiles")
WORK=old.WORK.with_name(REPORT.name)
OUT,STRICT=REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM="rank128_real_vjp_down_tiles53920"
TARGET=WORK/ARM
REMOVED=53920
DELTA=REMOVED*TILE
LAYERS=tuple(range(3,25))
META="qwen_down_tiles.json"
WIDTH=1536
read=old.read


def freeze():
    base=read(OLD.EXCHANGE.REPORT/"construction.json")
    check=read(OLD.EXCHANGE.REPORT/"qualification_receipt.json")
    prior=read(old.REPORT/"plan.json")
    nprobe,raw,_,counts=DEPTH.prior.calibration.inputs()
    if check["qualification"]!="pass" or check["parameters"]!=base["parameters"] or counts["fit"]!=3584:
        raise ValueError("Unchanged qualified base and registered VJP fit required")
    excludes=((VALUES.REPORT/"plan.json","data"),(SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
              (SOURCE.history.qp.REPORT/"plan.json","samples"),(SOURCE.history.REPORT/"plan.json","samples"),
              (SOURCE.REPORT/"plan.json","data"),(OLD.PRIOR.REPORT/"plan.json","samples"),(OLD.previous.BASE.REPORT/"plan.json","data"),
              (OLD.EXCHANGE.BASE_FOLD.REPORT/"plan.json","data"),(EX.TAIL.REPORT/"plan.json","data"),
              (OLD.EXCHANGE.REPORT/"plan.json","data"),(OLD.previous.REPORT/"plan.json","data"),
              (OLD.REPORT/"plan.json","data"),(EX.prior.REPORT/"plan.json","data"),(EX.REPORT/"plan.json","data"),
              (old.history.rejected.REPORT/"plan.json","data"),(old.history.REPORT/"plan.json","data"),(old.REPORT/"plan.json","data"))
    ids,prefixes,hosts,used=set(),set(),set(),set()
    for path,key in excludes:
        for domains in read(path)[key].values():
            for docs in domains.values():
                for x in docs:
                    if "id" in x:
                        ids.add(x["id"])
                        prefixes.add(x["normalized_prefix_sha256"])
                    if "host" in x:hosts.add(x["host"])
                    used.update(VALUES.shingles(x["input_ids"]))
    for groups in raw.values():
        for docs in groups.values():
            for x in docs:used.update(VALUES.shingles(x))
    old_natural=OLD.EXCHANGE.REPORT/"fresh_capacity_screen/protocol.json"
    with (patch.object(SOURCE.fresh.S.scorer,"OUT",old_natural.parent),
          patch.object(SOURCE.fresh.S.replay,"save",lambda *_args,**_kwargs:None)):
        _,past,_=SOURCE.fresh.S.replay.prepare_replay()
    for docs in past.values():
        for ident,ts in docs:
            ids.add(ident);used.update(VALUES.shingles(ts))
    for ident,ts in SOURCE.history.old_natural_inputs():ids.add(ident);used.update(VALUES.shingles(ts))
    paths={**VALUES.SOURCES,"web":[old.history.WORK/f"fresh_c4_validation_{k:02}_reservoir.jsonl" for k in (4,5)]}
    tok=Tokenizer.from_file(str(Path(base["path"])/"tokenizer.json"))
    fresh={d:[] for d in OLD.PRIOR.DOMAINS}
    for d,sources in paths.items():
        per=12 if d=="web" else 2
        for j,path in enumerate((*sources,sources[0])):
            quota=per if j<len(sources) else len(sources)*per-len(fresh[d])
            if not quota:continue
            salt=f"qwen-sparse-down-tile-v1/{d}/{path}/"
            rows=[json.loads(l) for l in path.read_text().splitlines()]
            count=0
            for r in sorted(rows,key=lambda row:digest((salt+row["id"]).encode()).digest()):
                k=digest(VALUES.text_key(r["text"]).encode()).hexdigest()
                if r["id"] in ids or k in prefixes or r.get("host") in hosts:continue
                seq=tok.encode(r["text"],add_special_tokens=False).ids[:256]
                sh=VALUES.shingles(seq)
                if len(seq)!=256 or sh & used:continue
                fresh[d].append({"id":r["id"],"path":str(path),"input_ids":seq,"normalized_prefix_sha256":k,
                                 **({"host":r["host"]} if "host" in r else {}),
                                 "source_text_sha256":digest(r["text"].encode()).hexdigest()})
                ids.add(r["id"]);prefixes.add(k);used.update(sh)
                if "host" in r:hosts.add(r["host"])
                count+=1
                if count==quota:break
            if count!=quota and (d=="web" or j==len(sources)):
                raise ValueError(f"Unseen C4/language probe supply exhausted for {d}")
    refs=(Path(__file__),Path("src/drydistill/qwen_ffn_down_tiles.py"),Path(READOUT.__file__),Path(DEPTH.__file__),
          Path(DEPTH.prior.calibration.__file__),OLD.EXCHANGE.REPORT/"construction.json",
          OLD.EXCHANGE.REPORT/"qualification_receipt.json",EX.REPORT/"construction.json",old_natural,
          *(p for p,_ in excludes),*(p for files in paths.values() for p in files))
    plan={"source_sha256":{str(p):sha256(p) for p in refs},"start":base,"teacher":prior["teacher"],
          "teacher_parameters":prior["teacher_parameters"],"parameters":base["parameters"]-DELTA,
          "added_scalars_removed":DELTA,"tiles":REMOVED,"int32_metadata_bytes":4*REMOVED,
          "equal_attention35_BF16_payload_budget":2*752640,
          "data":{"fit":{d:[{"input_ids":x} for x in group["fit"]] for d,group in raw.items()},"blind_probe":fresh},
          "unchanged":"Original full logical hidden, every FFN gate/up and intermediate width, every attention block, "
                      "V, RoPE, vocabulary and original native input/output share. Store remaining BF16 down entries "
                      "physically 1D; dynamic runtime reconstructs exact original matrix shape with zeros. No precision quantization.",
          "selection":"Original 3584 registered FIT inputs only. For each actual physical layer 4-25, take fixed roughly "
                      "equal 2450/2451 counts of noncrossing 16-coefficient down tiles in row-major order. "
                      "Native observed SwiGLU and actual target NLL VJP across 151936-token softmax inform separable "
                      "mean-squared energy prescreen, with max over seven individual domains. Cap candidate per row 8 tiles. "
                      "Take exactly twice the final layer count of candidates; rerank by complete per-token 16-entry "
                      "summed down residual and squared true-label projected residual, plus squared signed document term. "
                      "Within each domain equally weigh actual documents, normalize by mean candidate risk, 50/50 local "
                      "and readout, take worst domain. Keep final tile count, at most 4 per output row. No folds or tested labels.",
          "validation":"Down dense zeros tensor is auditable temporary witness. Same physical file budget near QK35, "
                       "new C4 24 docs (two independent 12-host reservoirs) and six domains 24 docs, same registered original "
                       "short PROBE. Original .005 each domain NLL/.002 macro/.003 each full KL thresholds unchanged. "
                       "Qualified 3.1762 and near-equal-byte QK35 actual matched cases. All deeper gates only if qualified.",
          "vocab_split_cost_audit":{"intact_output_exact_rows":124635,"intact_shared_low_factor_coefficients":{"rows":25170,"rank":128},
                                   "unencodable_logical_ids":271,"unique_unencodable_only_exact_rows":1,
                                   "input_only_saving_exact_output":0}}
    lock=REPORT/"plan.json"
    if lock.exists():
        if read(lock)!=plan:raise ValueError("Frozen sparse Down tile protocol changed")
    else:save(lock,plan)
    return plan,raw


@torch.inference_mode()
def shortlist(weight,by_domain,needed):
    total=weight.numel()//TILE
    full=weight.float().square()
    cost=torch.zeros(total,device=DEV)
    for rows in by_domain.values():
        x=torch.stack([r["features"].float().square().mean(0) for r in rows]).mean(0)
        g=torch.stack([r["gradient"].float().square().mean(0) for r in rows]).mean(0)
        g=.5*g+.5*g.mean()
        score=(full*x[None]*g[:,None]).flatten()[:total*TILE].reshape(total,TILE).sum(-1)
        cost=torch.maximum(cost,score/score.mean().clamp_min(1e-30))
    starts=torch.arange(total,device=DEV)*TILE
    delta=starts//weight.shape[1]!=(starts+TILE-1)//weight.shape[1]
    sorted_=cost.masked_fill(delta,torch.inf).argsort(stable=True).tolist()
    used=defaultdict(int); pool=[]
    for k in sorted_:
        i=(k*TILE)//weight.shape[1]
        if used[i]>=8:continue
        pool.append(k)
        used[i]+=1
        if len(pool)==2*needed:break
    if len(pool)!=2*needed or delta[pool].any():
        raise ValueError("The fixed shortlist did not fit enough noncrossing physical tiles")
    return torch.tensor(pool,device=DEV)


@torch.inference_mode()
def rerank(weight,by_domain,ids,quota):
    k=ids[:,None]*TILE+torch.arange(TILE,device=DEV)
    rows=k[:,0]//weight.shape[1]
    cols=k%weight.shape[1]
    w=weight.float().flatten()[k]
    all_domain=[]
    for docs in by_domain.values():
        pieces=[]
        for c,h,v in zip(cols.split(128),rows.split(128),w.split(128),strict=True):
            local=[];readout=[]
            for x in docs:
                z=(x["features"].float()[:,c]*v[None]).sum(-1)
                g=z*x["gradient"].float()[:,h]
                local.append((z*x["normalizer"][:,None]).square().mean(0))
                readout.append(g.square().mean(0)+g.mean(0).square())
            pieces.append(torch.stack((torch.stack(local).mean(0),torch.stack(readout).mean(0))))
        merged=torch.cat(pieces,dim=1)
        all_domain.append((merged/merged.mean(-1,keepdim=True).clamp_min(1e-30)).mean(0))
    risk=torch.stack(all_domain).amax(0)
    order=risk.argsort(stable=True).tolist()
    out=defaultdict(int)
    coordinates=rows.tolist()
    picked=[]
    for j in order:
        key=coordinates[j]
        if out[key]>=4:continue
        picked.append(j);out[key]+=1
        if len(picked)==quota:break
    if len(picked)!=quota:raise ValueError("The immutable maximum-four output-row tile constraint broke fixed quota")
    chosen=ids[picked].sort().values
    return chosen,{"selection_risk":risk[picked].tolist(),"maximum_output_row_tiles":max(out.values()),
                   "selected_output_rows":len(out),"source_shortlist_tiles":len(ids)}


@torch.inference_mode()
def materialize(weight,tiles):
    reduced=weight.clone()
    coords=tiles[:,None]*TILE+torch.arange(TILE,device=tiles.device)
    flat=reduced.view(-1)
    flat[coords.flatten()]=0
    remove=torch.zeros(len(flat),dtype=torch.bool,device=tiles.device)
    remove[coords.flatten()]=True
    return reduced,weight.flatten()[~remove].contiguous()


def native(device):
    r=read(REPORT/"construction.json")
    path=Path(r["path"])
    for f,digest_ in r["files"].items():
        if sha256(path/f)!=digest_:
            raise ValueError(f"Physical frozen FFN sparse file changed {f}")
    if sha256(SOURCE.STATE)!=r["original_staged_runtime_sha256"]:
        raise ValueError("Original qualified runtime vocabulary recovery checksum differed")
    model=load_ffn_down_tiles(path,device,SOURCE.STATE)
    if sum(p.numel() for p in model.parameters())!=r["parameters"]:
        raise ValueError("No true persisted BF16 parameter saving through normal loader")
    return model


def export(plan,chosen,packed):
    src=Path(plan["start"]["path"])
    TARGET.mkdir(exist_ok=True)
    tensors=load_file(src/"model.safetensors")
    changes={f"model.layers.{i}.mlp.down_proj.weight":w.detach().cpu().contiguous() for i,w in packed.items()}
    if sum(tensors[k].numel()-v.numel() for k,v in changes.items())!=DELTA:
        raise ValueError("Persistent BF16 pack no longer has the fixed numerical shape gain")
    tensors.update(changes)
    for file in (*DEPTH.prior.ASSETS,"vocabulary.safetensors","config.json"):
        shutil.copyfile(src/file,TARGET/file)
    save(TARGET/"mapping.json",{**read(src/"mapping.json"),"parameters":plan["parameters"]})
    temp=TARGET/"model.pending"
    save_file(tensors,temp,metadata={"format":"pt"})
    temp.replace(TARGET/"model.safetensors")
    save_file({str(i):t.cpu().to(torch.int32) for i,t in chosen.items()},TARGET/INDICES)
    save(TARGET/META,{"format":"original-shape-bf16-down-tiles-v1","tile_scalar_count":TILE,
                      "logical_shapes":"From original config and intermediate_sizes","physical_changed_layers":list(LAYERS)})
    files={f:sha256(TARGET/f) for f in (*DEPTH.prior.FILES,"vocabulary.safetensors")}
    save(TARGET/SOURCE.MANIFEST,{**read(SOURCE.RELEASE),"tensor_and_mapping_sha256":files,"parameters":plan["parameters"]})
    before=sum(f.stat().st_size for f in src.iterdir() if f.is_file())
    after=sum(f.stat().st_size for f in TARGET.iterdir() if f.is_file())
    actual_count=sum(w.numel() for w in tensors.values())+sum(w.numel() for w in load_file(TARGET/"vocabulary.safetensors").values())
    if actual_count!=plan["parameters"] or before-after<plan["equal_attention35_BF16_payload_budget"]:
        raise ValueError(f"Exact directory/BF16 budget below reference {actual_count} {before-after}")
    paths={**files,INDICES:sha256(TARGET/INDICES),META:sha256(TARGET/META)}
    original=load_file(src/"model.safetensors")
    reread=load_file(TARGET/"model.safetensors")
    if not all(reread[k].view(torch.int16).equal(v.view(torch.int16)) for k,v in tensors.items()):
        raise ValueError("Physical shortened tensor storage readback changed BF16 bits")
    identical=sum(k not in changes and reread[k].view(torch.int16).equal(v.view(torch.int16)) for k,v in original.items())
    if identical!=len(original)-len(changes):
        raise ValueError("Unexpected remaining tensors changed")
    save(REPORT/"construction.json",{**plan["start"],"path":str(TARGET),"files":paths,"parameters":actual_count,
         "actual_directory_bytes_before":before,"actual_directory_bytes_after":after,"actual_directory_savings":before-after,
         "unchanged_tensor_count":identical,"physically_packed_down_shapes":{k:list(v.shape) for k,v in changes.items()},
         "native_int32_tile_lookup_bytes":sum(((original[k].numel()+TILE-1)//TILE)*4 for k in changes),
         "explicit_stored_indices_payload":4*REMOVED,"input_complement_manifest_sha256":sha256(TARGET/SOURCE.MANIFEST)})


def run(plan,registered):
    from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value
    source=plan["start"]["path"]
    net=load_qwen_rank128_compact_value.__wrapped__(source,DEV,SOURCE.STATE)
    net.requires_grad_(False)
    weights={i:net.model.layers[i].mlp.down_proj.weight.detach() for i in LAYERS}
    with patch.multiple(DEPTH,DEVICE=DEV,LAYERS=LAYERS):
        captured,VJP=DEPTH.fit_traces(net,registered)
    chosen,packed,zeros,stats={},{},{},{}
    for i,layer in enumerate(LAYERS):
        quota=REMOVED//len(LAYERS)+(i<REMOVED%len(LAYERS))
        context=DEPTH.prior.by_domain(captured,layer)
        weight=weights[layer]
        pool=shortlist(weight,context,quota)
        tiles,fit=rerank(weight,context,pool,quota)
        dense,payload=materialize(weight,tiles)
        with torch.inference_mode():
            each={}
            for domain,clips in context.items():
                energy,loss=0.,0.
                for c in clips:
                    features=c["features"]
                    y=F.linear(features,weight).float()
                    z=F.linear(features,dense).float()-y
                    energy+=float(y.square().sum());loss+=float(z.square().sum())
                each[domain]=(loss/max(energy,1e-20))**.5
        chosen[layer],packed[layer],zeros[layer]=tiles,payload,dense
        stats[str(layer+1)]={**fit,"physical_tile_count":quota,"relative_native_FIT_O_RMS_per_domain":each,
            "removed_max_abs":float(weight.view(-1)[tiles[:,None]*TILE+torch.arange(TILE,device=DEV)].abs().max())}
        print("True derivative/response packed BF16 Down",layer+1,quota,max(each.values()),flush=True)
    del captured
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"native_fit_VJP_readout":VJP,
          "per_layer":stats,"exact_selected_tile_indices":{str(i):x.tolist() for i,x in chosen.items()}})
    export(plan,chosen,packed)
    reduced=native(DEV)
    for i,w in zeros.items():
        if not torch.equal(reduced.model.layers[i].mlp.down_proj.materialize().view(torch.int16),w.view(torch.int16)):
            raise ValueError("Actual native unpack did not reproduce the fixed full-shape BF16 zero witness")
        net.model.layers[i].mlp.down_proj.weight=nn.Parameter(w,requires_grad=False)
    prompt=torch.tensor(registered["web"]["fit"][0][:64],device=DEV)[None]
    with torch.inference_mode():
        a=net(input_ids=prompt,use_cache=True)
        b=reduced(input_ids=prompt,use_cache=True)
        exact=torch.equal(a.logits.view(torch.int16),b.logits.view(torch.int16))
        cache=all(torch.equal(u.view(torch.int16),v.view(torch.int16))
                  for x,y in zip(a.past_key_values.layers,b.past_key_values.layers,strict=True)
                  for u,v in ((x.keys,y.keys),(x.values,y.values)))
        greedy=reduced.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),do_sample=False,max_new_tokens=8)
    if not exact or not cache or greedy.shape!=(1,72):
        raise ValueError("Actual reduced BF16 physical model does not reproduce the zero witness")
    save(REPORT/"generation_probe.json",{"original_full_shape_Down_zero_witness_bitwise":True,
         "same_vocab_logits":list(b.logits.shape),"all_native_KV_bitwise":True,
         "greedy_tail_ids":greedy[0,-8:].tolist(),"construction_sha256":sha256(REPORT/"construction.json")})
    del net,a,b,zeros,weights
    teacher=OLD.EXCHANGE.QUALIFIED.native(DEV)
    parent=load_qwen_rank128_compact_value(source,DEV,SOURCE.STATE)
    comparison=EX.native(DEV)
    arms={"qualified_3p1762":parent,"near_equal_attention35":comparison,"packed_low_risk_down":reduced}
    tests=(("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
           ("original_probe",{(d,j+1):v for d,s in registered.items() for j,v in enumerate(s["probe"])}))
    output={}
    for label,seq in tests:
        ref=READOUT.run_reference(teacher,seq,DEV)
        raw={k:READOUT.measure(v,k,DEV,seq,ref) for k,v in arms.items()}
        del ref
        stats=VALUES.by_domain(seq,raw)
        gates={k:VALUES.verdict({d:{"constrained":x[k]} for d,x in stats.items()}) for k in arms}
        file=REPORT/f"{label}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(file,[x for rows in raw.values() for x in rows])
        output[label]={"native_probe_each_domain":stats,"gates":gates,"raw_sha256":sha256(file)}
        print("Fixed heldout down-tile physical",label,gates,flush=True)
    admit=all(r["gates"]["packed_low_risk_down"]["passed"] for r in output.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],
         "native_probes":output,"fit_schedule_sha256":sha256(REPORT/"fit_schedule.json"),
         "admitted_for_export":admit,"admitted_for_natural_qualification":admit})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","export","fresh","run","utility"))
    args=p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if args.action in ("freeze","export"):
        settings=freeze()
        if args.action=="export" and not (REPORT/"static_rank_transfer.json").exists():
            run(*settings)
    else:
        with patch.multiple(SOURCE,REPORT=REPORT,WORK=WORK,OUT=OUT,STRICT=STRICT,ARM=ARM,native=native):
            SOURCE.continue_gate(args.action)
