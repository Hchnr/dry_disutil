"""Fit bounded layer switches for the single fixed 224-channel Qwen FFN mask."""

import argparse
import gc
from hashlib import sha256 as raw_sha
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from tokenizers import Tokenizer
import torch
from torch.nn.functional import cross_entropy

import score_qwen15b_ffn_weighted_merge_224 as endpoint
from drydistill.eval_data import sha256
from drydistill.eval_run import save


DEPTH = endpoint.DEPTH
READOUT = DEPTH.prior.readout
REPORT = endpoint.REPORT.with_name("qwen15b_rank128_ffn224_constrained_merges")
OUT, STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
WORK = endpoint.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_ffn584_constrained_merges"
DEVICE = endpoint.DEVICE
LAYERS = endpoint.LAYER
WINDOW, PER_SOURCE, MAX_ACTIVE = 256, 2, 11
DOMAINS = ("web","en","ar","hi","ja","ru","zh")
SOURCES = {"web":[Path("data/compression_cross_domain/wiki_c4_validation.jsonl"),
                   Path("data/smollm2_joint_vocab_ffn/wiki_c4_fresh.jsonl")],
           **{d:[Path(f"data/wiki40b_body_exchange_native_utf8/{d}.jsonl"),
                  Path(f"data/opus100_envelope_validation/{d}.jsonl")] for d in DOMAINS[1:]}}
SOURCES["ja"][1] = Path("data/wmt24pp_vocab_eval/ja_JP.jsonl")
read = endpoint.read


def text_key(text):
    return " ".join(text.casefold().split())[:180]


def shingles(ids, length=32):
    return {tuple(ids[i:i+length]) for i in range(len(ids)-length+1)}


def independent_data(old):
    old_tokens = set()
    for domain in old.values():
        for split in domain.values():
            for ids in split:
                old_tokens.update(shingles(ids))
    tokenizer = Tokenizer.from_file(str(Path(read(endpoint.qualified.REPORT/"construction.json")["path"])/"tokenizer.json"))
    used_ids, used_text = set(),set()
    stages = {role:{d:[] for d in DOMAINS} for role in ("fit","blind_probe")}
    for role,domains in stages.items():
        for domain, selected in domains.items():
            for source in SOURCES[domain]:
                rows = [json.loads(line) for line in source.read_text().splitlines()]
                def priority(row):
                    return raw_sha(f"qwen224-constrained-v1/{role}/{domain}/{source}/{row['id']}".encode()).digest()
                candidates = sorted(rows,key=priority)
                count = 0
                for row in candidates:
                    key = text_key(row["text"])
                    if row["id"] in used_ids or key in used_text:
                        continue
                    ids = tokenizer.encode(row["text"],add_special_tokens=False).ids[:WINDOW]
                    if len(ids)!=WINDOW:
                        continue
                    pieces = shingles(ids)
                    if pieces & old_tokens:
                        continue
                    selected.append({"id":row["id"],"path":str(source),"input_ids":ids,
                                     "source_text_sha256":raw_sha(row["text"].encode()).hexdigest(),
                                     "normalized_prefix_sha256":raw_sha(key.encode()).hexdigest()})
                    used_ids.add(row["id"])
                    used_text.add(key)
                    old_tokens.update(pieces)
                    count += 1
                    if count==PER_SOURCE:
                        break
                if count!=PER_SOURCE:
                    raise ValueError(f"Cannot freeze {PER_SOURCE} disjoint {role} {domain} documents from {source}")
    return stages


def freeze():
    old_plan = read(endpoint.REPORT/"plan.json")
    old_selection = read(endpoint.REPORT/"fit_schedule.json")
    _, training, docs, counts = DEPTH.prior.calibration.inputs()
    if (old_plan["fit_documents"]!=docs or old_plan["token_counts"]!=counts
            or old_selection["plan_sha256"]!=sha256(endpoint.REPORT/"plan.json")
            or len(old_selection["allocation"])!=endpoint.CUT):
        raise ValueError("Previous same-mask template or isolated data replay changed")
    new = independent_data(training)
    files = (Path(__file__),Path(endpoint.__file__),Path(DEPTH.__file__),Path(READOUT.__file__),
             Path(DEPTH.prior.__file__),endpoint.REPORT/"plan.json",endpoint.REPORT/"fit_schedule.json",
             endpoint.REPORT/"probe_per_position.csv",endpoint.qualified.REPORT/"qualification_receipt.json",
             *(path for items in SOURCES.values() for path in items))
    plan = {"source_sha256":{str(f):sha256(f) for f in files},"start":old_plan["start"],
            "anchor":old_plan["anchor"],"teacher":old_plan["teacher"],"teacher_parameters":old_plan["teacher_parameters"],
            "parameters":old_plan["parameters"],"additional_parameters_removed":old_plan["additional_parameters_removed"],
            "incremental_parameters_removed":old_plan["incremental_parameters_removed"],
            "fixed_physical_removed_channels":{key:v["removed"] for key,v in old_selection["layers"].items()},
            "data":new,"input_positions":{r:sum(len(z["input_ids"]) for docs in d.values() for z in docs) for r,d in new.items()},
            "japanese_source_availability":"Before freezing data or loading weights, original OPUS-JA validation had only one "
                                           "256-token eligible document in total. Use the existing pinned WMT24++ JA source instead.",
            "scope":"Identical 224 gate/up/down mask, exact 151936 tokenizer/output, original BF16 update template. "
                    "Reconstruct prior updates from the archived original FIT and ordered row/predictor pairs. Use each real "
                    "single-layer endpoint around the physically sliced model to measure actual per-document full-softmax "
                    "next-token losses on the new FIT without computing or applying training weight gradients. Two 256-token "
                    "documents per source, two sources per domain, for each fit/held-aside partition. Exact IDs, normalized "
                    "text prefixes and 32-token windows are disjoint between partitions and old scored training sequences.",
            "selector":"One deterministic binary-coefficient SciPy MILP with 1–11 active prior layers. For each document "
                       "compute the actual isolated BF16 fold NLL increment over the same physical straight mask, denoted d. "
                       "Each predicted domain NLL increment vs qualified parent <=0.005+t, equal-domain macro <=0.002+t, "
                       "and each document predicted fold increment over straight <=0.002+t. Minimize nonnegative common "
                       "slack t plus one eighth of the average NLL fold increment and 1e-7 per active layer. "
                       "The actual simultaneous BF16 candidate is measured without choosing another combination or dose.",
            "decision":"The new independent mixed-domain replay and original disjoint PROBE must both pass the same frozen "
                       "true-label NLL <=0.005 nats per domain, <=0.002 nats equal-domain macro, KL <=0.003 nats per domain. "
                       "Only then persist physical weights, run original fresh capacity gates and strict 800, then original utility."}
    return plan,training,old_selection


def replay_template(model, originals, training, old):
    protected = endpoint.prior_support(originals)
    with patch.object(DEPTH,"DEVICE",DEVICE):
        fit,receipt = DEPTH.fit_traces(model,training)
    widths, straight, full = {},{},{}
    with torch.inference_mode():
        for i in LAYERS:
            frozen = old["layers"][str(i+1)]
            remove = torch.tensor(frozen["removed"],device=DEVICE)
            down = originals[i]["down_proj"]
            selector = torch.ones(down.shape[1],dtype=torch.bool,device=DEVICE)
            selector[remove] = False
            widths[i] = selector.nonzero().flatten()
            straight[i] = down[:,widths[i]].contiguous()
            if not frozen["protected_fold_accepted"]:
                full[i] = straight[i]
                continue
            deleted, support, weights, *_ = endpoint.draft(DEPTH.prior.by_domain(fit,i),originals[i],protected[i])
            options = {(int(a),int(b)):j for j,(a,b) in enumerate(zip(deleted,support,strict=True))}
            paired = [options[a,b] for a,b in zip(frozen["removed"],frozen["support"],strict=True)]
            kept = torch.tensor(frozen["support"],device=DEVICE)
            loc = torch.searchsorted(widths[i],kept)
            changed = straight[i].clone()
            changed[:,loc] = weights[:,paired]
            if not changed.isfinite().all():
                raise ValueError("Frozen template replay yielded invalid values")
            full[i] = changed
    del fit
    gc.collect()
    return widths,straight,full,receipt


def sequence_inputs(data):
    return {(d,j+1): r["input_ids"] for d,rows in data.items() for j,r in enumerate(rows)}


@torch.inference_mode()
def nll(model, inputs):
    scores = []
    for ids in inputs.values():
        labels = torch.tensor(ids,device=DEVICE)
        hidden = model.model(input_ids=labels[None],use_cache=False).last_hidden_state[0,:-1]
        losses = []
        for values,target in zip(hidden.split(READOUT.CHUNK),labels[1:].split(READOUT.CHUNK),strict=True):
            logits = model.lm_head(values)
            if logits.dtype!=torch.bfloat16 or logits.shape!=(len(target),READOUT.VOCAB):
                raise ValueError("Measured document risk requires the real BF16 model and full tokenizer")
            losses.append(cross_entropy(logits.float(),target,reduction="none"))
        scores.append(float(torch.cat(losses).mean(dtype=torch.float64)))
    return np.array(scores,dtype=float)


def optimize(reference, straight, directional, inputs):
    fixed = straight-reference
    by_domain = {d:np.array([i for i,key in enumerate(inputs) if key[0]==d]) for d in DOMAINS}
    mean, slope = np.array([fixed[idx].mean() for idx in by_domain.values()]),np.stack([directional[idx].mean(0) for idx in by_domain.values()])
    m = directional.shape[1]
    coeff = np.concatenate([slope,slope.mean(0,keepdims=True),directional],axis=0)
    upper = np.r_[.005-mean,.002-mean.mean(),np.full(len(fixed),.002)]
    nrows = len(coeff)
    design = np.r_[np.c_[coeff,-np.ones(nrows)],np.r_[np.ones(m),0][None,:]]
    objective = np.r_[.125*slope.mean(0)+1e-7,1.]
    outcome = milp(objective,integrality=np.r_[np.ones(m),0],
                   bounds=Bounds(np.zeros(m+1),np.r_[np.ones(m),np.inf]),
                   constraints=LinearConstraint(design,np.r_[np.full(nrows,-np.inf),1],np.r_[upper,MAX_ACTIVE]),
                   options={"mip_rel_gap": 0.0})
    if not outcome.success:
        raise ValueError(f"The one registered finite-difference optimization failed: {outcome.message}")
    coefficients = np.rint(outcome.x[:m]).astype(int)
    if not 1<=coefficients.sum()<=MAX_ACTIVE:
        raise ValueError("The solved finite-difference candidate exceeds its fixed structural trust region")
    return coefficients, {"objective":float(outcome.fun),"slack":float(outcome.x[m]),
                          "straight_domain_inc":dict(zip(DOMAINS,mean.tolist(),strict=True)),
                          "predicted_domain_inc":dict(zip(DOMAINS,(mean+slope@coefficients).tolist(),strict=True))}


def by_domain(sequences, raw):
    return {d:{label:READOUT.describe([r for r in records if r["domain"]==d]) for label,records in raw.items()}
            for d in dict.fromkeys(k[0] for k in sequences)}


def verdict(stats):
    nll = [t["constrained"]["delta_nll_vs_qualified"] for t in stats.values()]
    macro = sum(nll)/len(nll)
    gate = {"domains_true_nll":max(nll)<=.005,"equal_domain_macro_nll":macro<=.002,
            "domains_full_softmax_KL":max(t["constrained"]["anchor_softmax_kl_mean"] for t in stats.values())<=.003}
    return {"gate":gate,"macro_delta":macro,"domain_delta_nll":dict(zip(stats,nll,strict=True)),"passed":all(gate.values())}


def construct(plan, training, prior):
    with patch.object(DEPTH.prior.capacity,"REPORT",endpoint.qualified.REPORT):
        model = DEPTH.prior.capacity.load_native.__wrapped__(DEVICE)
    model = endpoint.qualified.attach_input_complement(model)
    model.requires_grad_(False)
    originals = {i:{n:getattr(model.model.layers[i].mlp,n).weight.detach() for n in ("down_proj","gate_proj","up_proj")}
                 for i in LAYERS}
    widths, straight, full, replay = replay_template(model,originals,training,prior)
    eligible = [i for i in LAYERS if prior["layers"][str(i+1)]["protected_fold_accepted"]]
    fit = sequence_inputs(plan["data"]["fit"])
    reference_fit = nll(model,fit)
    DEPTH.prior.install(model,originals,widths,straight)
    base = nll(model,fit)
    differences = []
    for i in eligible:
        module = model.model.layers[i].mlp.down_proj
        module.weight = torch.nn.Parameter(full[i],requires_grad=False)
        difference = nll(model,fit)-base
        differences.append(difference)
        module.weight = torch.nn.Parameter(straight[i],requires_grad=False)
        print("True isolated BF16 fold",i+1,float(difference.mean()),flush=True)
    directions = np.stack(differences,axis=1)
    coefficients, selection = optimize(reference_fit,base,directions,fit)
    select = {i for i,z in zip(eligible,coefficients,strict=True) if z}
    chosen = {i:full[i] if i in select else straight[i] for i in LAYERS}
    DEPTH.prior.install(model,originals,widths,chosen)
    actual = nll(model,fit)
    with torch.inference_mode():
        actual_count = sum(p.numel() for p in model.parameters())
        if actual_count!=plan["parameters"]:
            raise ValueError("The fixed native BF16 model is not the correct mask budget")
    raw_fit = []
    for j,(domain,index) in enumerate(fit):
        raw_fit.append({"domain":domain,"document":index,"id":plan["data"]["fit"][domain][index-1]["id"],
                        "source_reference":float(reference_fit[j]),"slice":float(base[j]),"multi_fold":float(actual[j]),
                        "directional_prediction":float(base[j]+directions[j]@coefficients),
                        **{f"fold_layer_{i+1}":float(directions[j,k]) for k,i in enumerate(eligible)}})
    DEPTH.prior.csv_save(REPORT/"fit_single_layer_marginals.csv",raw_fit)
    fit_lock = REPORT/"fit_schedule.json"
    save(fit_lock,{"protocol_sha256":sha256(REPORT/"plan.json"),"source_template_fit_replay":replay,"optimizer":selection,
                   "active_one_indexed_layers":[i+1 for i in sorted(select)],
                   "fit_augmented_interference_mean_absolute":float(np.abs(actual-base-directions@coefficients).mean()),
                   "real_fit_per_document_sha256":sha256(REPORT/"fit_single_layer_marginals.csv")})
    print("FIT frozen choice",sorted(i+1 for i in select),selection,flush=True)

    new_probe = sequence_inputs(plan["data"]["blind_probe"])
    old_probe = {(d,j+1):ids for d,s in training.items() for j,ids in enumerate(s["probe"])}
    shape = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    scale_stats = {}
    for label, seq in (("new_blind_probe",new_probe),("original_probe",old_probe)):
        with torch.inference_mode():
            # A fresh native uncut anchor retains the original topology for paired scoring.
            reference = endpoint.qualified.native(DEVICE)
            cache = READOUT.run_reference(reference,seq,DEVICE)
            del reference
            raw = {}
            for arm,updates in (("same_mask_slice",straight),("all_weighted_merges",full),("constrained",chosen)):
                DEPTH.prior.install(model,originals,widths,updates)
                raw[arm] = READOUT.measure(model,arm,DEVICE,seq,cache)
            del cache
        path = REPORT/f"{label}_per_position.csv"
        DEPTH.prior.csv_save(path,[x for stream in raw.values() for x in stream])
        stats = by_domain(seq,raw)
        scale_stats[label] = {"native_probe_each_domain":stats,"admission":verdict(stats),"raw_sha256":sha256(path)}
        print("Native fixed gate",label,scale_stats[label]["admission"],flush=True)
    passed = all(r["admission"]["passed"] for r in scale_stats.values())
    save(REPORT/"static_rank_transfer.json",{"intermediate_sizes_after":shape,"same_vm_loaded_parameter_count":actual_count,
         "fit_schedule_sha256":sha256(fit_lock),"native_probes":scale_stats,"admitted_for_export":passed})
    if passed:
        with patch.multiple(DEPTH,REPORT=REPORT,WORK=WORK,ARM=ARM,DELTA=endpoint.DELTA):
            DEPTH.persist(model,plan,shape)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("export","fresh","freeze","run","utility"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if args.action=="export":
        plan,training,old = freeze()
        lock = REPORT/"plan.json"
        if lock.exists() and read(lock)!=plan:
            raise ValueError("The sole 224-channel constrained fit protocol changed")
        if not lock.exists():
            save(lock,plan)
        if (REPORT/"static_rank_transfer.json").exists():
            raise ValueError("The fixed endpoint already completed real independent scoring")
        construct(plan,training,old)
    else:
        with patch.multiple(endpoint,REPORT=REPORT,OUT=OUT,STRICT=STRICT,WORK=WORK,ARM=ARM):
            endpoint.follow(args.action)
