"""Test equal-width joint least squares with per-document label protection."""

import argparse
from hashlib import sha256 as raw_sha
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import Bounds, LinearConstraint, minimize
from tokenizers import Tokenizer
import torch

import score_qwen15b_ffn224_constrained_merges as cohorts
import score_qwen15b_ffn224_document_swaps as traces
import score_qwen15b_ffn_weighted_merge_224 as endpoint
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = endpoint.REPORT.with_name("qwen15b_rank128_ffn224_readout_qp")
OUT, STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
WORK = endpoint.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_ffn584_readout_qp"
DEVICE, DEPTH, READOUT, LAYERS = cohorts.DEVICE, cohorts.DEPTH, cohorts.READOUT, cohorts.LAYERS
BLOCK, RIDGE, MAX_STEP = 64, .05, .02
read = endpoint.read


def freeze():
    plan = read(endpoint.REPORT/"plan.json")
    archived = read(endpoint.REPORT/"fit_schedule.json")
    _, original, fingerprint, counts = DEPTH.prior.calibration.inputs()
    if fingerprint!=plan["fit_documents"] or counts!=plan["token_counts"] or archived["plan_sha256"]!=sha256(endpoint.REPORT/"plan.json"):
        raise ValueError("The exact prior physical mask or original independent probe changed")
    protected_scopes = (cohorts.REPORT/"plan.json",traces.REPORT/"plan.json")
    older = read(protected_scopes[0])["data"]
    recent = read(protected_scopes[1])["sample_inputs"]
    document_ids, text_hash, seen = set(),set(),set()
    for a in original.values():
        for scope in a.values():
            for t in scope:
                seen.update(cohorts.shingles(t))
    for cases in (older,recent):
        for groups in cases.values():
            for items in groups.values():
                for row in items:
                    document_ids.add(row["id"])
                    text_hash.add(row["normalized_prefix_sha256"])
                    seen.update(cohorts.shingles(row["input_ids"]))
    tokenizer = Tokenizer.from_file(str(Path(plan["start"]["path"])/"tokenizer.json"))
    selected = {part:{d:[] for d in cohorts.DOMAINS} for part in ("fit","blind_probe")}
    for scope,groups in selected.items():
        for domain,samples in groups.items():
            for path in cohorts.SOURCES[domain]:
                docs = [json.loads(line) for line in path.read_text().splitlines()]
                def order(r):
                    return raw_sha(f"qwen224-qpreadout-v1/{scope}/{domain}/{path}/{r['id']}".encode()).digest()
                n = 0
                for row in sorted(docs,key=order):
                    t = raw_sha(cohorts.text_key(row["text"]).encode()).hexdigest()
                    if row["id"] in document_ids or t in text_hash:
                        continue
                    ids = tokenizer.encode(row["text"],add_special_tokens=False).ids[:cohorts.WINDOW]
                    window = cohorts.shingles(ids)
                    if len(ids)!=cohorts.WINDOW or window & seen:
                        continue
                    samples.append({"id":row["id"],"path":str(path),"input_ids":ids,"normalized_prefix_sha256":t,
                                    "source_text_sha256":raw_sha(row["text"].encode()).hexdigest()})
                    document_ids.add(row["id"])
                    text_hash.add(t)
                    seen.update(window)
                    n += 1
                    if n==cohorts.PER_SOURCE:
                        break
                if n!=cohorts.PER_SOURCE:
                    raise ValueError(f"New calibration/held-out pool is exhausted for {scope} {domain} {path}")
    refs = (Path(__file__),Path(cohorts.__file__),Path(traces.__file__),Path(endpoint.__file__),Path(READOUT.__file__),
            *protected_scopes,endpoint.REPORT/"plan.json",endpoint.REPORT/"fit_schedule.json",
            endpoint.qualified.REPORT/"qualification_receipt.json",*(p for r in cohorts.SOURCES.values() for p in r))
    return {"source_sha256":{str(f):sha256(f) for f in refs},"start":plan["start"],"anchor":plan["anchor"],
            "teacher":plan["teacher"],"teacher_parameters":plan["teacher_parameters"],"parameters":plan["parameters"],
            "incremental_parameters_removed":plan["incremental_parameters_removed"],
            "additional_parameters_removed":plan["additional_parameters_removed"],"samples":selected,
            "parent_physical_mask":{k:v["removed"] for k,v in archived["layers"].items()},
            "frozen_paired_retained_columns":{k:v["support"] for k,v in archived["layers"].items()},
            "local_objective":"Actual BF16 224-channel straight-slice topology. Use the 224 frozen pairs, including the 7 "
                              "previously zero-folded directions in layer 22, with unchanged old 3.109334% protected weights. "
                              "Fit the complete removed down output jointly from retained channels. Each fixed direction is "
                              "the removed down column times a signed coefficient with maximum 2% of the original kept "
                              "column norm. Compute Hessian from activation Gram multiplied elementwise by projected "
                              "direction Gram. Divide each document/layer local quadratic by measured removed energy before "
                              "averaging. Add ridge 5% of the average Hessian diagonal in each layer. Round once to BF16.",
            "anchor_and_constraints":"Use the exact current straight model mean-target VJP with all 151936 logits to compute "
                                     "the signed response for every proposed coefficient. Solve one box-constrained least "
                                     "squares, adding simultaneous signed directional NLL limits of 0 per domain mean, "
                                     "+0.001 per document mean and +0.003 per consecutive 64-target block mean. The "
                                     "unconstrained control uses the identical Hessian, support, 2% box, ridge and data, "
                                     "and omits label constraints. Compare each with the actual same-mask straight baseline.",
            "data":"New disjoint 28-document, 7,168-input FIT and equally sized new independent seven-domain probe. "
                   "No exact IDs, text prefixes or 32-token runs from earlier FIT/PROBE sources enter these splits. "
                   "Two source documents from each of two corpora for each domain in each split. Earlier outputs do not enter the solver.",
            "native_gate":"New disjoint seven-domain blind probe and original PROBE both keep per-domain true-label NLL "
                          "increase <=0.005, equal-domain macro <=0.002 and per-domain full-vocab KL <=0.003 nats. "
                          "Only then persist the constrained artifact and apply original independent natural/800/utility gates."},original


@torch.inference_mode()
def system(model, originals, removed, kept, straight, trace, support):
    hessians,linears,signs,blocks,entries = [],[],[],[],{}
    for i in LAYERS:
        idx = torch.tensor(removed[i],device=DEVICE)
        predictors = torch.tensor(support[i],device=DEVICE)
        slots = torch.searchsorted(kept[i],predictors)
        if not torch.equal(kept[i][slots],predictors):
            raise ValueError("A fixed predictor must survive the true physical cut")
        w = originals[i]["down_proj"][:,idx].float()
        current = getattr(model.model.layers[i].mlp,"down_proj").weight[:,slots].float()
        limits = MAX_STEP*current.norm(dim=0)/w.norm(dim=0).clamp_min(1e-20)
        u = w*limits
        gram = w.T@w
        coeff_gram, cross_gram = u.T@u,u.T@w
        C,b,doc_directions,block_directions = [],[],[],[]
        for layers in trace.values():
            p = layers[i]
            drop = p["restore_feature"].float()
            stationary = p["cut_feature"][:,slots].float()
            energy = ((drop.T@drop)*gram).sum().clamp_min(1e-10)
            C.append(((stationary.T@stationary)*coeff_gram/energy).double().cpu().numpy())
            b.append((((stationary.T@drop)*cross_gram).sum(1)/energy).double().cpu().numpy())
            changes = (p["gradient"].float()@u)*stationary
            doc_directions.append(changes.sum(0).double().cpu().numpy())
            block_directions.extend((x.sum(0)*len(changes)/len(x)).double().cpu().numpy() for x in changes.split(BLOCK))
        C = np.mean(C,axis=0)
        ridge = RIDGE*float(np.diag(C).mean())
        hessians.append((C+C.T)*.5+np.eye(len(C))*max(ridge,1e-10))
        linears.append(np.mean(b,axis=0))
        signs.append(np.array(doc_directions))
        blocks.append(np.array(block_directions))
        entries[i] = {"indices":slots,"direction":u,"original":straight[i][:,slots],"ridge":ridge}
    return block_diag(*hessians),np.concatenate(linears),np.concatenate(signs,axis=1),np.concatenate(blocks,axis=1),entries


def optimize(gram, desired, documents, blocks, fit, constrained):
    domain_rows = np.stack([documents[[j for j,k in enumerate(fit) if k[0]==d]].mean(0) for d in cohorts.DOMAINS])
    matrix = np.concatenate([domain_rows,documents,blocks],axis=0)
    ceiling = np.r_[np.zeros(len(cohorts.DOMAINS)),np.full(len(documents),.001),np.full(len(blocks),.003)]
    constraints = LinearConstraint(matrix,np.full(len(ceiling),-np.inf),ceiling) if constrained else ()
    scale = 1/max(np.linalg.norm(desired),1e-9)
    def cost(x):
        return scale*(.5*x@gram@x-desired@x)
    def derivative(x):
        return scale*(gram@x-desired)
    result = minimize(cost,np.zeros(len(desired)),jac=derivative,method="SLSQP",bounds=Bounds(-1.,1.),
                      constraints=constraints,options={"ftol":1e-12,"maxiter":350})
    if not result.success or (constrained and float((matrix@result.x-ceiling).max())>1e-7):
        raise ValueError(f"Fixed bounded joint solve did not converge: {result.message}")
    return result.x, {"objective":float(result.fun)/scale,"solver_iterations":int(result.nit),
                      "predicted_doc_fold_delta":(documents@result.x).tolist(),"predicted_block_fold_delta":(blocks@result.x).tolist(),
                      "predicted_domain_fold_delta":dict(zip(cohorts.DOMAINS,(domain_rows@result.x).tolist(),strict=True)),
                      "max_original_constraint_excess":float((matrix@result.x-ceiling).max()),
                      "normalized_hessian_condition":float(np.linalg.cond(gram))}


@torch.inference_mode()
def rounded(straight, entries, coef):
    weights,dose,n = {},{},0
    for i in LAYERS:
        p = entries[i]
        slots, delta, previous = p["indices"],p["direction"],p["original"]
        length = len(slots)
        a = torch.tensor(coef[n:n+length],device=DEVICE,dtype=torch.float32)
        n += length
        result = (previous.float()+delta*a).bfloat16()
        live = straight[i].clone()
        live[:,slots] = result
        weights[i] = live
        change = result.float()-previous.float()
        physical = change.norm(dim=0)/previous.float().norm(dim=0).clamp_min(1e-20)
        dose[str(i+1)] = {"columns_changed":int((change!=0).any(0).sum()),"max_column_fraction":float(physical.max()),
                          "before_bf16_bound":MAX_STEP,"coefficients":a.tolist()}
    if n!=len(coef):
        raise ValueError("A solved direction was not represented in an existing physical column")
    return weights,dose


def build(plan, original):
    with patch.object(DEPTH.prior.capacity,"REPORT",endpoint.qualified.REPORT):
        model = DEPTH.prior.capacity.load_native.__wrapped__(DEVICE)
    model = endpoint.qualified.attach_input_complement(model)
    model.requires_grad_(False)
    old = {i:{name:getattr(model.model.layers[i].mlp,name).weight.detach() for name in ("gate_proj","up_proj","down_proj")}
           for i in LAYERS}
    remaining = endpoint.prior_support(old)
    masks = {i:plan["parent_physical_mask"][str(i+1)] for i in LAYERS}
    support = {i:plan["frozen_paired_retained_columns"][str(i+1)] for i in LAYERS}
    if any(set(support[i]) & set(remaining[i]) for i in LAYERS):
        raise ValueError("Earlier formally qualified BF16 compensation was changed")
    kept,straight = traces.physical_rows(old,masks)
    fit = cohorts.sequence_inputs(plan["samples"]["fit"])
    base = cohorts.nll(model,fit)
    traces.install_for_derivatives(model,old,kept,straight)
    t, fit_slice = traces.collect(model,old,masks,fit)
    gram,desired,doc_directions,block_directions,entries = system(model,old,masks,kept,straight,t,support)
    del t
    gc.collect()
    arms = {"same_mask_slice":straight}
    records = {}
    for label,protect in (("unconstrained_output_fold",False),("readout_guarded_fold",True)):
        x, solver = optimize(gram,desired,doc_directions,block_directions,fit,protect)
        arms[label],dose = rounded(straight,entries,x)
        DEPTH.prior.install(model,old,kept,arms[label])
        real = cohorts.nll(model,fit)
        records[label] = {"solver":solver,"writeback":dose,"actual_fit_label_delta":(real-base).tolist(),
                          "actual_word_fold_delta":(real-fit_slice).tolist(),
                          "fit_first_order_prediction_mae":float(np.abs(real-fit_slice-doc_directions@x).mean())}
        print("Fixed actual same-mask constrained QP",label,solver["solver_iterations"],solver["predicted_domain_fold_delta"],flush=True)
    count = sum(p.numel() for p in model.parameters())
    if count!=plan["parameters"]:
        raise ValueError("Native fixed mask parameter budget changed")
    lock = REPORT/"fit_schedule.json"
    record = {"protocol_sha256":sha256(REPORT/"plan.json"),"fit_order":[list(k) for k in fit],
              "actual_straight_delta":(fit_slice-base).tolist(),"variants":records}
    save(lock,record)
    with (REPORT/"fit_direction_system.npz").open("wb") as f:
        np.savez_compressed(f,hessian=gram,linear=desired,documents=doc_directions,blocks=block_directions)
    probe = cohorts.sequence_inputs(plan["samples"]["blind_probe"])
    original_probe = {(d,j+1):t for d,r in original.items() for j,t in enumerate(r["probe"])}
    outcomes = {}
    for panel, sequences in (("new_blind_probe",probe),("original_probe",original_probe)):
        with torch.inference_mode():
            reference = endpoint.qualified.native(DEVICE)
            cache = READOUT.run_reference(reference,sequences,DEVICE)
            del reference
            raw = {}
            for label,state in arms.items():
                DEPTH.prior.install(model,old,kept,state)
                raw[label] = READOUT.measure(model,label,DEVICE,sequences,cache)
            del cache
        path = REPORT/f"{panel}_per_position.csv"
        DEPTH.prior.csv_save(path,[x for r in raw.values() for x in r])
        stat = cohorts.by_domain(sequences,raw)
        decision = cohorts.verdict({d:{"constrained":a["readout_guarded_fold"]} for d,a in stat.items()})
        outcomes[panel] = {"native_probe_each_domain":stat,"admission":decision,"raw_sha256":sha256(path)}
        print("Same-budget sentence constrained probe",panel,decision,flush=True)
    shape = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    allowed = all(v["admission"]["passed"] for v in outcomes.values())
    save(REPORT/"static_rank_transfer.json",{"intermediate_sizes_after":shape,"same_vm_loaded_parameter_count":count,
         "fit_schedule_sha256":sha256(lock),"fit_direction_system_sha256":sha256(REPORT/"fit_direction_system.npz"),
         "native_probes":outcomes,"admitted_for_export":allowed})
    if allowed:
        with patch.multiple(DEPTH,REPORT=REPORT,WORK=WORK,ARM=ARM,DELTA=endpoint.DELTA):
            DEPTH.persist(model,plan,shape)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("export","fresh","freeze","run","utility"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if action=="export":
        plan, old = freeze()
        lock = REPORT/"plan.json"
        if lock.exists() and read(lock)!=plan:
            raise ValueError("Fixed second-order label-constrained physical experiment changed")
        if not lock.exists():
            save(lock,plan)
        if (REPORT/"static_rank_transfer.json").exists():
            raise ValueError("Fixed exact causal comparison already completed")
        build(plan,old)
    else:
        with patch.multiple(endpoint,REPORT=REPORT,OUT=OUT,STRICT=STRICT,WORK=WORK,ARM=ARM):
            endpoint.follow(action)
