"""Choose new physical FFN cuts by the risk of an already-merged BF16 prediction."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import score_qwen15b_ffn_input_complement as qualified
import score_qwen15b_ffn_depth_extend as depth

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import attach_input_complement

REPORT = qualified.REPORT.with_name("qwen15b_rank128_ffn_matched_merges")
OUT = REPORT / "fresh_capacity_screen"
WORK = depth.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_ffn360_matched_merge"
ANCHOR = qualified.ANCHOR
DEVICE = "cuda:1"
LAYERS = depth.LAYERS
CUT, MAX_CUT, MIN_CUT, SHORTLIST, OPTIONS = 96, 8, 2, 64, 2
DELTA = CUT * 3 * depth.prior.capacity.HIDDEN
LIMIT = .02
read = depth.read


def freeze():
    recipe = read(qualified.REPORT / "plan.json")
    base = read(qualified.REPORT / "construction.json")
    proof = read(qualified.REPORT / "qualification_receipt.json")
    _, training, docs, counts = depth.prior.calibration.inputs()
    old_source = qualified.base.REPORT
    if proof["qualification"] != "pass" or proof["parameters"] != base["parameters"] or counts != {"fit": 3584, "probe": 3584}:
        raise ValueError("The certified exact original vocabulary and FIT/PROBE are required")
    refs = (Path(__file__), Path(depth.__file__), Path(depth.prior.__file__), Path(qualified.__file__),
            Path(depth.prior.calibration.__file__), qualified.REPORT / "qualification_receipt.json",
            qualified.REPORT / "construction.json", old_source / "fold_fit_decision.json", depth.prior.RECEIPT)
    return {"source_sha256": {str(p): sha256(p) for p in refs}, "anchor": recipe["anchor"], "teacher": recipe["teacher"],
            "teacher_parameters":recipe["teacher_parameters"], "start":base, "parameters":base["parameters"]-DELTA,
            "additional_parameters_removed":recipe["additional_parameters_removed"]+DELTA,
            "incremental_parameters_removed":DELTA,"fit_documents":docs,"token_counts":counts,
            "fixed_layer_capacity":{"total_channels":CUT,"first_layer":4,"last_layer":25,"min_per_layer":MIN_CUT,"max_per_layer":MAX_CUT},
            "method":"Load the exact qualified input-complement parent, preserving its vocabulary and output head. "
                     "Protect both earlier fold supports from deletion or modification. Take 64 lowest true-label VJP "
                     "drop risks per layer. For each consider two matching retained channels by equal-domain weighted "
                     "absolute activation correlation, outside the shortlist and previous support. Use a one-predictor "
                     "least-squares coefficient and cap the retained down-column change at two percent before BF16. "
                     "Compute the candidate risk after the actual rounded update from full-model NLL VJP and local "
                     "down projection, not from separate pointwise activation error. Mix half within-merge and half "
                     "all-selected cross-layer gradient energy. Combine this with local response and signed total. "
                     "Allocate exactly 96 physical deletes, at least two per layer and at most eight; never reuse a "
                     "retained predictor. Guard each layer's actual BF16 update against the unmerged mask on all FIT "
                     "domains, reverting only that layer's fold if a domain worsens. No held-out data influence choices.",
            "minimum_improving_fitted_layers":1,
            "fit_local_cut_guard":"Each FIT domain actual native projection squared relative error nonincreasing, "
                                  "at least one improved. Actual per-column update norm ≤2.7%.",
            "advancement":"Original independent training numeric thresholds true label ΔNLL ≤.005 nats each domain, "
                          "equal-domain macro ≤.002, full-vocab qualified KL ≤.003. Then fresh original noninferiority "
                          "vs the fully qualified 3.080678% anchor, followed by original strict 800 and original utility."},training


def earlier_protection(actual):
    source = read(qualified.base.REPORT / "fold_fit_decision.json")
    protected = {}
    for i, row in actual.items():
        key = str(i + 1)
        taken = source["removed_current_physical_channels"][key]
        older = source["protected_prior_fold_current_columns"][key]
        update = source["fit_before_probe_by_layer"][key]
        before = np.delete(np.arange(row["down_proj"].shape[1] + len(taken)), taken)
        prior = set(older)
        if update["fit_only_acceptance"]:
            prior.update(update["fixed_predictor_physical_rows"])
        original = np.array(sorted(prior),dtype=int)
        positions = np.searchsorted(before,original)
        if not np.array_equal(before[positions],original):
            raise ValueError("A previous fold location does not map into the real current narrowed layer")
        protected[i] = positions
    return protected


@torch.inference_mode()
def layer_design(groups, state, protected):
    weight = state["down_proj"].float()
    forbidden = torch.zeros(weight.shape[1], device=DEVICE, dtype=torch.bool)
    forbidden[torch.as_tensor(protected,device=DEVICE)] = True
    domain_risk = []
    for clips in groups.values():
        rows = []
        for t in clips:
            value = t["features"].float() * (t["gradient"].float() @ weight)
            rows.append(value.sum(0).abs() + value.square().sum(0).sqrt())
        domain_risk.append(torch.stack(rows).mean(0))
    risk = torch.stack(domain_risk).amax(0).masked_fill(forbidden,torch.inf)
    short = risk.argsort(stable=True)[:SHORTLIST].sort().values
    # The survivor pool stays disjoint from every prospective deletion.
    forbidden[short] = True
    weighted = torch.cat([t["features"].float() * t["normalizer"][:,None] /
                          sum(len(r["features"]) for r in clips)**.5 for clips in groups.values() for t in clips])
    squared = weighted.square().sum(0).clamp_min(1e-20)
    product = weighted[:, short].T @ weighted
    correlation = (product.abs() / squared[short,None].sqrt()/squared[None].sqrt())
    partners = correlation.masked_fill(forbidden[None],-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:OPTIONS]
    deleted = short.repeat_interleave(OPTIONS)
    kept = partners.flatten()
    coeff = product.gather(1,partners).flatten()/squared[kept]
    drop_w, keep_w = weight[:,deleted], weight[:,kept]
    delta = drop_w * coeff
    cap = (LIMIT * keep_w.norm(dim=0) / delta.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
    modified = (keep_w + delta * cap).bfloat16()
    exact_delta = modified.float() - keep_w
    local, readout, signed = [], [], []
    local_norm = drop_w.square().sum(0)
    fit_norm = exact_delta.square().sum(0)
    dot = (drop_w*exact_delta).sum(0)
    for clips in groups.values():
        d_f = torch.cat([t["features"][:,deleted].float() * t["normalizer"][:,None] for t in clips])
        k_f = torch.cat([t["features"][:,kept].float() * t["normalizer"][:,None] for t in clips])
        error = (d_f.square()*local_norm + k_f.square()*fit_norm - 2*d_f*k_f*dot).mean(0)
        impulses = [((t["gradient"].float()@exact_delta) * t["features"][:,kept].float()
                     -(t["gradient"].float()@drop_w) * t["features"][:,deleted].float()) for t in clips]
        local.append(error.clamp_min(0))
        readout.append(torch.cat(impulses)/len(impulses)**.5)
        signed.append(sum(s.sum(0) for s in impulses)/len(impulses))
    return (deleted.cpu().numpy(),kept.cpu().numpy(),modified,torch.stack(local).cpu().numpy(),
            readout,torch.stack(signed).cpu().numpy())


@torch.inference_mode()
def allocation(designs):
    groups = len(next(iter(designs.values()))[4])
    matrices = []
    for g in range(groups):
        x = torch.cat([designs[i][4][g] for i in LAYERS],dim=-1)
        matrices.append((x.T @ x).double().cpu().numpy())
    matrix=np.stack(matrices)
    signed=np.concatenate([designs[i][5] for i in LAYERS],axis=1)
    local=np.concatenate([designs[i][3] for i in LAYERS],axis=1)
    diag=np.diagonal(matrix,axis1=1,axis2=2).copy()
    scale=np.maximum(diag.mean(axis=1,keepdims=True),1e-20)
    local=.25*local/np.maximum(local.mean(axis=1,keepdims=True),1e-20)
    matrix*=.375/scale[:,:,None]
    independent=.375*diag/scale + local
    signed*=.25/np.sqrt(scale)
    score_cumulative=np.zeros(groups)
    first_cumulative=np.zeros(groups)
    cross=np.zeros_like(diag)
    diag0=np.diagonal(matrix,axis1=1,axis2=2).copy()
    picks={i:[] for i in LAYERS}
    allowed=np.ones(diag.shape[1],dtype=bool)
    schedule=[]
    positions={layer:j*SHORTLIST*OPTIONS for j,layer in enumerate(LAYERS)}

    def best(layer):
        first=positions[layer]
        sl=slice(first,first+SHORTLIST*OPTIONS)
        joint=score_cumulative[:,None] + diag0[:,sl]+2*cross[:,sl]+independent[:,sl]
        drift=first_cumulative[:,None]+signed[:,sl]
        costs=(np.sqrt(np.maximum(joint,0))+np.abs(drift)).max(0)
        costs[~allowed[sl]]=np.inf
        pick=int(costs.argmin())
        return float(costs[pick]),layer,pick

    def update(item):
        value,layer,j=item
        if not np.isfinite(value):
            raise ValueError("No unique eligible physical merge remains")
        first=positions[layer]
        index=first+j
        drop,keep=designs[layer][:2]
        score_cumulative[:]+=diag0[:,index]+2*cross[:,index]+independent[:,index]
        first_cumulative[:]+=signed[:,index]
        cross[:]+=matrix[:,:,index]
        allowed[first:first+SHORTLIST*OPTIONS]&=(drop!=drop[j])&(keep!=keep[j])
        picks[layer].append(j)
        schedule.append({"layer":layer+1,"removed":int(drop[j]),"survives":int(keep[j]),"frozen_joint_risk":value})

    for _ in range(MIN_CUT):
        for layer in LAYERS:
            update(best(layer))
    for _ in range(CUT-MIN_CUT*len(LAYERS)):
        update(min(best(layer) for layer in LAYERS if len(picks[layer])<MAX_CUT))
    return picks,schedule


def construct(plan,training):
    model=qualified.native(DEVICE)
    model.requires_grad_(False)
    readout=depth.prior.readout
    originals={i:{name:getattr(model.model.layers[i].mlp,name).weight.detach()
                  for name in ("down_proj","gate_proj","up_proj")} for i in LAYERS}
    protected=earlier_protection(originals)
    with patch.object(depth,"DEVICE",DEVICE):
        fit,receipt=depth.fit_traces(model,training)
    designs={}
    for i in LAYERS:
        designs[i]=layer_design(depth.prior.by_domain(fit,i),originals[i],protected[i])
        print("Pre-compensated merge candidates",i+1,len(designs[i][0]),flush=True)
    picks,schedule=allocation(designs)
    weights,unchanged,folded,rows={}, {}, {}, {}
    with torch.inference_mode():
        for i in LAYERS:
            drop,keep,modified=designs[i][:3]
            selected=picks[i]
            delete=torch.as_tensor(drop[selected],device=DEVICE)
            surviving=torch.as_tensor(keep[selected],device=DEVICE)
            w=originals[i]["down_proj"]
            mask=torch.ones(w.shape[1],dtype=torch.bool,device=DEVICE)
            mask[delete]=False
            widths=mask.nonzero().flatten()
            base=w[:,widths].contiguous()
            changed=base.clone()
            slots=torch.searchsorted(widths,surviving)
            changed[:,slots]=modified[:,selected]
            report=depth.prior.residual_stats(depth.prior.by_domain(fit,i),w,widths,changed)
            actual_ratio=(changed[:,slots].float()-base[:,slots].float()).norm(dim=0)/base[:,slots].float().norm(dim=0)
            gate=(all(r["change_pct"]<=0 for r in report.values()) and any(r["change_pct"]<0 for r in report.values())
                  and float(actual_ratio.max())<=.027)
            weights[i],unchanged[i],folded[i]=widths,base,changed if gate else base
            rows[str(i+1)]={"removed_physical_swiglu_channels":delete.tolist(),"paired_kept_columns":surviving.tolist(),
                           "previously_protected_columns":protected[i].tolist(),"fit_domain_actual_BF16_output":report,
                           "fit_only_accepted":bool(gate),"max_actual_update_ratio":float(actual_ratio.max()),
                           "removed_channels":len(delete)}
            print("Fit-only confirmed paired compression",i+1, len(delete),gate,flush=True)
    del fit, designs
    gc.collect()
    lock=REPORT/"fit_merged_selection.json"
    save(lock,{"plan_sha256":sha256(REPORT/"plan.json"),"fit_true_label_vjp":receipt,"locked_joint_schedule":schedule,
               "layers":rows,"accepted_layers":sum(x["fit_only_accepted"] for x in rows.values())})
    if sum(x["fit_only_accepted"] for x in rows.values())<plan["minimum_improving_fitted_layers"]:
        raise ValueError("No real BF16 paired fold met the frozen FIT acceptance checks")
    seq={(d,j+1):ids for d,s in training.items() for j,ids in enumerate(s["probe"])}
    with torch.inference_mode():
        cache=readout.run_reference(model,seq,DEVICE)
        depth.prior.install(model,originals,weights,unchanged)
        raw1=readout.measure(model,"same_mask_slice",DEVICE,seq,cache)
        depth.prior.install(model,originals,weights,folded)
        raw2=readout.measure(model,"chosen_merge",DEVICE,seq,cache)
    stats={}
    for k in training:
        a,b=[readout.describe([r for r in values if r["domain"]==k]) for values in (raw1,raw2)]
        stats[k]={"slice":a,"merge":b,"merge_minus_slice_nll":b["mean_nll"]-a["mean_nll"]}
    del cache
    depth.prior.csv_save(REPORT/"probe_per_position.csv",[*raw1,*raw2])
    nll=[v["merge"]["delta_nll_vs_qualified"] for v in stats.values()]
    aggregate=sum(nll)/len(nll)
    gates={"domains_true_nll":max(nll)<=.005,"equal_domain_macro_nll":aggregate<=.002,
           "domains_full_softmax_KL":max(v["merge"]["anchor_softmax_kl_mean"] for v in stats.values())<=.003}
    actual=[l.mlp.gate_proj.out_features for l in model.model.layers]
    save(REPORT/"static_rank_transfer.json",{"intermediate_sizes_after":actual,"fit_merge_selection_sha256":sha256(lock),
         "probe_raw_sha256":sha256(REPORT/"probe_per_position.csv"),"native_probe_each_domain":stats,
         "true_macro_nll_delta_nats_vs_qualified_3p081":aggregate,"frozen_independent_checks":gates,
         "admitted_for_export":all(gates.values())})
    print("Exact merged true-label independent probe",gates,aggregate,nll,flush=True)
    if all(gates.values()):
        with patch.multiple(depth,REPORT=REPORT,WORK=WORK,ARM=ARM,DELTA=DELTA):
            depth.persist(model,plan,actual)


def native(device):
    with patch.object(depth.prior.capacity,"REPORT",REPORT):
        model=depth.prior.capacity.load_native(device)
    return attach_input_complement(model)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","export"))
    action=parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan,training=freeze()
    lock=REPORT/"plan.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("The fixed merged-axis candidate changed")
    if not lock.exists():
        save(lock,plan)
    if action=="export":
        if (REPORT/"static_rank_transfer.json").exists():
            raise ValueError("The fixed candidate already reached its probe verdict")
        construct(plan,training)
