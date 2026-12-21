"""Compare same-width physical masks with document-robust swaps around a real slice."""

import argparse
from contextlib import ExitStack
import gc
from hashlib import sha256 as raw_sha
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import cross_entropy, linear, silu
from tokenizers import Tokenizer

import score_qwen15b_ffn224_constrained_merges as pilot
import score_qwen15b_ffn_weighted_merge_224 as endpoint
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = endpoint.REPORT.with_name("qwen15b_rank128_ffn224_document_swaps")
OUT, STRICT = REPORT/"fresh_capacity_screen", REPORT/"strict_prior_natural"
WORK = endpoint.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_ffn584_document_swaps"
DEVICE, DEPTH, LAYERS, READOUT = pilot.DEVICE, pilot.DEPTH, pilot.LAYERS, pilot.READOUT
SWAPS, SHORT = 2, 64
read = endpoint.read


def freeze():
    before = read(pilot.REPORT/"plan.json")
    plan = read(endpoint.REPORT/"plan.json")
    old = read(endpoint.REPORT/"fit_schedule.json")
    if before["fixed_physical_removed_channels"]!={k:r["removed"] for k,r in old["layers"].items()}:
        raise ValueError("The original fixed physical width or indexed mask changed")
    _, previous_inputs, docs, count = DEPTH.prior.calibration.inputs()
    if docs!=plan["fit_documents"] or count!=plan["token_counts"]:
        raise ValueError("The original independent labels changed")
    tokenize = Tokenizer.from_file(str(Path(plan["start"]["path"])/"tokenizer.json"))
    seen, ids, text_old = set(),set(),set()
    for values in previous_inputs.values():
        for part in values.values():
            for record in part:
                seen.update(pilot.shingles(record))
    for subset in before["data"].values():
        for rows in subset.values():
            for record in rows:
                ids.add(record["id"])
                text_old.add(record["normalized_prefix_sha256"])
                seen.update(pilot.shingles(record["input_ids"]))
    hold = {}
    for domain, paths in pilot.SOURCES.items():
        hold[domain] = []
        for path in paths:
            base = [json.loads(line) for line in path.read_text().splitlines()]
            def order(row):
                return raw_sha(f"qwen224-physical-swaps-independent-v1/{domain}/{path}/{row['id']}".encode()).digest()
            n = 0
            for r in sorted(base,key=order):
                key = raw_sha(pilot.text_key(r["text"]).encode()).hexdigest()
                if r["id"] in ids or key in text_old:
                    continue
                tokens = tokenize.encode(r["text"],add_special_tokens=False).ids[:pilot.WINDOW]
                pieces = pilot.shingles(tokens)
                if len(tokens)!=pilot.WINDOW or pieces & seen:
                    continue
                hold[domain].append({"id":r["id"],"path":str(path),"input_ids":tokens,"normalized_prefix_sha256":key,
                                     "source_text_sha256":raw_sha(r["text"].encode()).hexdigest()})
                seen.update(pieces)
                ids.add(r["id"])
                text_old.add(key)
                n += 1
                if n==pilot.PER_SOURCE:
                    break
            if n!=pilot.PER_SOURCE:
                raise ValueError(f"Fresh fully de-duplicated {domain} source has only {n} full probes: {path}")
    refs = (Path(__file__),Path(pilot.__file__),Path(endpoint.__file__),Path(DEPTH.__file__),Path(READOUT.__file__),
            pilot.REPORT/"plan.json",endpoint.REPORT/"plan.json",endpoint.REPORT/"fit_schedule.json",
            endpoint.qualified.REPORT/"qualification_receipt.json",*(p for a in pilot.SOURCES.values() for p in a))
    return {"source_sha256":{str(p):sha256(p) for p in refs},"start":plan["start"],"anchor":plan["anchor"],
            "teacher":plan["teacher"],"teacher_parameters":plan["teacher_parameters"],"parameters":plan["parameters"],
            "additional_parameters_removed":plan["additional_parameters_removed"],
            "incremental_parameters_removed":plan["incremental_parameters_removed"],
            "source_mask":before["fixed_physical_removed_channels"],"same_width_swaps_per_layer":SWAPS,
            "sample_inputs":{"fit":before["data"]["fit"],"blind_probe":hold},
            "fit_scope":"Reuse exactly the registered 28-document, 7168-token prior fit. Full BF16 target-NLL VJP around the "
                        "real straight mask with no folds. Compute all original removed SwiGLU scalars from the actual sliced "
                        "layer input and their original BF16 rows. Prior 3.109334% fold supports may not be newly cut. Tie and "
                        "logical vocabulary modes unchanged. New blind probe excludes both previous 28-document cohorts "
                        "plus original FIT/PROBE by IDs, normalized text, and matching 32-token windows.",
            "rule":"In each layer shortlist the 64 safest live existing channels using maximum over separate FIT documents "
                   "of rectified signed cut NLL plus half the per-position readout RMS. Pair each with every old deleted "
                   "channel. Within a pair use the actual signed restore-minus-delete direction and its summed squared "
                   "per-position impulse. Greedily take the available pair minimizing max per-doc predicted harm plus "
                   "0.25*max mean per-domain harm +0.125*mean harm, where harm is current true slice-vs-parent NLL "
                   "plus all chosen signed derivatives plus half the root of the sum of chosen pair impulse energies. "
                   "Stable one-indexed layer/rows ties. Enforce exactly two independent swaps each layer. No new folding.",
            "static_control":"Same two exchange pairs per layer. Restore two old deletions with highest product of BF16 "
                             "gate-row, up-row and down-column FP32 L2 norms. Delete two live encodable unprotected channels "
                             "with lowest product. Stable physical ID ties. Same mask shape and parent weights.",
            "decision":"Both newly fixed 28-document seven-domain probe and original disjoint probe must satisfy per-domain "
                       "true-label NLL <=0.005 nats, equal-domain macro <=0.002 and per-domain full-vocab KL <=0.003. "
                       "Only with both pass may export and open the same new natural and strict 800+utility rules."},previous_inputs


def physical_rows(originals, masks):
    keep, down = {},{}
    for i in LAYERS:
        full = originals[i]["down_proj"]
        mask = torch.ones(full.shape[1],device=DEVICE,dtype=torch.bool)
        mask[torch.tensor(masks[i],device=DEVICE)] = False
        keep[i] = mask.nonzero().flatten()
        down[i] = full[:,keep[i]].contiguous()
    return keep,down


def install_for_derivatives(model, originals, keep, down):
    # Equivalent native slicing without inference tensors saved for backward.
    for i in LAYERS:
        mlp = model.model.layers[i].mlp
        for name in ("gate_proj","up_proj","down_proj"):
            w = down[i] if name=="down_proj" else originals[i][name].index_select(0,keep[i]).contiguous()
            target = torch.nn.Linear(w.shape[1],w.shape[0],bias=False,device="meta")
            target.weight = torch.nn.Parameter(w,requires_grad=False)
            setattr(mlp,name,target)
        mlp.intermediate_size = len(keep[i])


def collect(model, originals, masked, fit):
    current, output, scores = {},{},[]
    def attach(i, stack):
        mlp = model.model.layers[i].mlp
        old_gone = torch.tensor(masked[i],device=DEVICE)
        gate = originals[i]["gate_proj"].index_select(0,old_gone).contiguous()
        up = originals[i]["up_proj"].index_select(0,old_gone).contiguous()
        def on_input(_module,args):
            x = args[0][0,:-1].detach()
            with torch.no_grad():
                current[i] = {"restore_feature": (silu(linear(x,gate))*linear(x,up)).contiguous()}
        def on_activation(_module,args):
            current[i]["cut_feature"] = args[0][0,:-1].detach().contiguous()
        def on_output(_module,_args,result):
            out = result if result.requires_grad else result.detach().requires_grad_(True)
            current[i]["out"] = out
            return out
        stack.enter_context(mlp.gate_proj.register_forward_pre_hook(on_input))
        stack.enter_context(mlp.down_proj.register_forward_pre_hook(on_activation))
        stack.enter_context(mlp.down_proj.register_forward_hook(on_output))
    with torch.enable_grad(), ExitStack() as stack:
        for i in LAYERS:
            attach(i,stack)
        for key, seq in fit.items():
            labels = torch.tensor(seq,device=DEVICE)
            hidden = model.model(input_ids=labels[None],use_cache=False).last_hidden_state[0,:-1]
            chunks = []
            for x,y in zip(hidden.split(READOUT.CHUNK),labels[1:].split(READOUT.CHUNK),strict=True):
                logits = model.lm_head(x)
                if logits.dtype!=torch.bfloat16 or logits.shape!=(len(y),READOUT.VOCAB):
                    raise ValueError("Full original vocabulary target NLL is required for actual physical sensitivity")
                chunks.append(cross_entropy(logits.float(),y,reduction="none"))
            loss = torch.cat(chunks).mean()
            gradient = torch.autograd.grad(loss,[current[i]["out"] for i in LAYERS])
            for i,g in zip(LAYERS,gradient,strict=True):
                current[i].pop("out")
                current[i]["gradient"] = g[0,:-1].detach().contiguous()
            output[key] = current.copy()
            current.clear()
            scores.append(float(loss.detach()))
            print("Real straight mask full-label VJP",key,len(seq)-1,flush=True)
    return output,np.array(scores,dtype=float)


@torch.inference_mode()
def draft(originals, index, masks, kept, down, prior_support, captured):
    gone = torch.tensor(masks[index],device=DEVICE)
    full = originals[index]["down_proj"].float()
    dropped, alive = full[:,gone],down[index].float()
    drops, restored, worst = [],[],[]
    for records in captured.values():
        t = records[index]
        grad = t["gradient"].float()
        removal = -(grad@alive)*t["cut_feature"].float()
        restore = (grad@dropped)*t["restore_feature"].float()
        drops.append(removal)
        restored.append(restore)
        worst.append(removal.sum(0).clamp_min(0)+.5*removal.square().sum(0).sqrt())
    forbid = torch.zeros(full.shape[1],device=DEVICE,dtype=torch.bool)
    forbid[torch.from_numpy(prior_support[index]).to(DEVICE)] = True
    ranked = torch.stack(worst).amax(0).masked_fill(forbid[kept[index]],torch.inf)
    live = ranked.argsort(stable=True)[:SHORT].sort().values
    pairs, moment = [],[]
    for a,b in zip(restored,drops,strict=True):
        impulse = a[:,:,None]+b[:,live][:,None,:]
        pairs.append(impulse.sum(0).flatten())
        moment.append(impulse.square().sum(0).flatten())
    return (np.repeat(np.array(masks[index]),SHORT),np.tile(kept[index][live].cpu().numpy(),len(gone)),
            torch.stack(pairs).cpu().numpy().astype(float),torch.stack(moment).cpu().numpy().astype(float))


def choose(designs, block, sequences):
    doc_domains = [np.array([j for j,k in enumerate(sequences) if k[0]==domain]) for domain in pilot.DOMAINS]
    changes = {i:[] for i in LAYERS}
    selectable = {i:np.ones(len(designs[i][0]),dtype=bool) for i in LAYERS}
    schedule = []
    actual = block.copy()
    accumulated = np.zeros_like(block)
    for _ in range(len(LAYERS)*SWAPS):
        proposals = []
        for i in LAYERS:
            if len(changes[i])==SWAPS:
                continue
            restores, drops, signed, energy = designs[i]
            harm = (actual[:,None]+signed) + .5*np.sqrt(accumulated[:,None]+energy)
            cost = harm.max(0)+.25*np.stack([harm[g].mean(0) for g in doc_domains]).max(0)+.125*harm.mean(0)
            cost[~selectable[i]] = np.inf
            pick = int(cost.argmin())
            proposals.append((float(cost[pick]),i,int(restores[pick]),int(drops[pick]),pick))
        risk,i,r,d,j = min(proposals)
        if not np.isfinite(risk):
            raise ValueError("Fixed per-layer paired-exchange budget is infeasible")
        restores,drops,direction,energy = designs[i]
        selectable[i] &= (restores!=r)&(drops!=d)
        changes[i].append((r,d))
        actual += direction[:,j]
        accumulated += energy[:,j]
        schedule.append({"layer":i+1,"restore":r,"remove":d,"worst_joint_fit_risk":risk})
    return changes,schedule,actual


@torch.inference_mode()
def static_swaps(originals, masks, kept, protected):
    out = {}
    for i in LAYERS:
        state = originals[i]
        score = state["gate_proj"].float().norm(dim=1)*state["up_proj"].float().norm(dim=1)*state["down_proj"].float().norm(dim=0)
        forbid = torch.zeros_like(score,dtype=torch.bool)
        forbid[torch.from_numpy(protected[i]).to(DEVICE)] = True
        old = torch.tensor(sorted(masks[i]),device=DEVICE)
        restore = old[score[old].argsort(descending=True,stable=True)[:SWAPS]].tolist()
        live = kept[i]
        delete = live[score[live].masked_fill(forbid[live],torch.inf).argsort(stable=True)[:SWAPS]].tolist()
        out[i] = list(zip(restore,delete,strict=True))
    return out


def new_mask(original, actions):
    out = {}
    for i in LAYERS:
        restore,remove = [{x[j] for x in actions[i]} for j in (0,1)]
        source = set(original[i])
        if len(restore)!=SWAPS or len(remove)!=SWAPS or not restore<=source or remove & source:
            raise ValueError("Duplicate or nonphysical channel exchange")
        out[i] = sorted((source-restore)|remove)
        if len(out[i])!=len(original[i]):
            raise ValueError("Paired orthogonal mask arithmetic changed an FFN layer width")
    return out


def run(plan, ancient):
    with patch.object(DEPTH.prior.capacity,"REPORT",endpoint.qualified.REPORT):
        model = DEPTH.prior.capacity.load_native.__wrapped__(DEVICE)
    model = endpoint.qualified.attach_input_complement(model)
    model.requires_grad_(False)
    originals = {i:{n:getattr(model.model.layers[i].mlp,n).weight.detach() for n in ("down_proj","gate_proj","up_proj")}
                 for i in LAYERS}
    preserved = endpoint.prior_support(originals)
    sources = {i:plan["source_mask"][str(i+1)] for i in LAYERS}
    kept, down = physical_rows(originals,sources)
    fit = pilot.sequence_inputs(plan["sample_inputs"]["fit"])
    parent = pilot.nll(model,fit)
    install_for_derivatives(model,originals,kept,down)
    trace, anchor_fit = collect(model,originals,sources,fit)
    designs = {i:draft(originals,i,sources,kept,down,preserved,trace) for i in LAYERS}
    swaps,schedule,expected = choose(designs,anchor_fit-parent,fit)
    static = static_swaps(originals,sources,kept,preserved)
    del trace,designs
    gc.collect()
    new = new_mask(sources,swaps)
    naive = new_mask(sources,static)
    with torch.inference_mode():
        widths = {"old_mask":(kept,down),"static_norm_swap":physical_rows(originals,naive),
                  "document_swaps":physical_rows(originals,new)}
    fit_results = {}
    for label,(keep,weights) in widths.items():
        DEPTH.prior.install(model,originals,keep,weights)
        fit_results[label] = (pilot.nll(model,fit)-parent).tolist()
    count = sum(x.numel() for x in model.parameters())
    if count!=plan["parameters"] or len(schedule)!=len(LAYERS)*SWAPS:
        raise ValueError("Measured native shape has a different fixed budget")
    lock = REPORT/"fit_schedule.json"
    save(lock,{"protocol_sha256":sha256(REPORT/"plan.json"),"frozen_original_per_layer":plan["source_mask"],
               "physical_new_document_mask":{str(i+1):v for i,v in new.items()},
               "physical_static_control_mask":{str(i+1):v for i,v in naive.items()},
               "prior_protected_columns":{str(i+1):v.tolist() for i,v in preserved.items()},
               "static_swap_pairs":{str(i+1):v for i,v in static.items()},"fit_order":[list(k) for k in fit],
               "document_swap_schedule":schedule,"fit_nll_delta_native":fit_results,"fit_predicted_new_delta":expected.tolist(),
               "fit_actual_prediction_mae":float(np.abs(expected-fit_results["document_swaps"]).mean())})
    print("Frozen 44 physical document swaps",count,flush=True)
    new_seq = pilot.sequence_inputs(plan["sample_inputs"]["blind_probe"])
    old_seq = {(d,j+1):t for d,roles in ancient.items() for j,t in enumerate(roles["probe"])}
    panels = {}
    for label,sequences in (("new_blind_probe",new_seq),("original_probe",old_seq)):
        with torch.inference_mode():
            reference = endpoint.qualified.native(DEVICE)
            cache = READOUT.run_reference(reference,sequences,DEVICE)
            del reference
            raw = {}
            for name,(keep,weights) in widths.items():
                DEPTH.prior.install(model,originals,keep,weights)
                raw[name] = READOUT.measure(model,name,DEVICE,sequences,cache)
            del cache
        path = REPORT/f"{label}_per_position.csv"
        DEPTH.prior.csv_save(path,[row for batch in raw.values() for row in batch])
        stats = pilot.by_domain(sequences,raw)
        decision = pilot.verdict({d:{"constrained":v["document_swaps"]} for d,v in stats.items()})
        panels[label] = {"native_probe_each_domain":stats,"admission":decision,"raw_sha256":sha256(path)}
        print("Physical document mask",label,decision,flush=True)
    shape = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    allowed = all(v["admission"]["passed"] for v in panels.values())
    save(REPORT/"static_rank_transfer.json",{"intermediate_sizes_after":shape,"fit_schedule_sha256":sha256(lock),
         "same_vm_loaded_parameter_count":count,"native_probes":panels,"admitted_for_export":allowed})
    if allowed:
        with patch.multiple(DEPTH,REPORT=REPORT,WORK=WORK,ARM=ARM,DELTA=endpoint.DELTA):
            DEPTH.persist(model,plan,shape)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("export","fresh","freeze","run","utility"))
    opts = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if opts.action=="export":
        plan, old = freeze()
        lock = REPORT/"plan.json"
        if lock.exists() and read(lock)!=plan:
            raise ValueError("Frozen exact same-width physical rule changed")
        if not lock.exists():
            save(lock,plan)
        if (REPORT/"static_rank_transfer.json").exists():
            raise ValueError("Fixed mask comparison already completed")
        run(plan,old)
    else:
        with patch.multiple(endpoint,REPORT=REPORT,OUT=OUT,STRICT=STRICT,WORK=WORK,ARM=ARM):
            endpoint.follow(opts.action)
