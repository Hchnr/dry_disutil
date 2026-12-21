"""Test one larger physical FFN mapping with label-sensitive matched merges."""

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import confirm_qwen15b_vocab_low_columns as formal
import score_qwen15b_ffn_matched_merges as qualified
import score_qwen15b_vocab_low_columns as fresh

from drydistill.eval_data import sha256
from drydistill.eval_run import save


DEPTH = qualified.depth
REFERENCE = "qualified_3p109334_matched_merge"
REPORT = qualified.REPORT.with_name("qwen15b_rank128_ffn_weighted_merge_224")
OUT = REPORT / "fresh_capacity_screen"
STRICT = REPORT / "strict_prior_natural"
WORK = qualified.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_ffn584_weighted_merge"
DEVICE = qualified.DEVICE
CUT, MIN, MAX = 224, 4, 16
DELTA = CUT * 3 * DEPTH.prior.capacity.HIDDEN
LAYER = qualified.LAYERS
SHORT, OPTIONS, LIMIT = qualified.SHORTLIST, qualified.OPTIONS, qualified.LIMIT
read = qualified.read
anchor = SimpleNamespace(REPORT=qualified.REPORT,native=qualified.native,
                         last_factorial_exclusions=qualified.qualified.last_factorial_exclusions)


def freeze():
    start = read(qualified.REPORT/"construction.json")
    proof = read(qualified.REPORT/"qualification_receipt.json")
    prior = read(qualified.REPORT/"plan.json")
    _, training, docs, counts = DEPTH.prior.calibration.inputs()
    if (proof["qualification"]!="pass" or proof["parameters"]!=start["parameters"]
            or counts!={"fit":3584,"probe":3584}):
        raise ValueError("The exact 360-channel parent and registered training scopes are required")
    for file,digest in proof["source_sha256"].items():
        if sha256(qualified.REPORT/file)!=digest:
            raise ValueError("Changed evidence linking the exact fully qualified 360-channel parent")
    files = (Path(__file__),Path(qualified.__file__),Path(DEPTH.__file__),Path(DEPTH.prior.__file__),
             Path(DEPTH.prior.calibration.__file__),qualified.REPORT/"plan.json",qualified.REPORT/"construction.json",
             qualified.REPORT/"fit_merged_selection.json",qualified.REPORT/"qualification_receipt.json")
    return {"source_sha256":{str(f):sha256(f) for f in files},"anchor":prior["anchor"],"teacher":prior["teacher"],
            "teacher_parameters":prior["teacher_parameters"],"start":start,"parameters":start["parameters"]-DELTA,
            "additional_parameters_removed":prior["additional_parameters_removed"]+DELTA,
            "incremental_parameters_removed":DELTA,"fit_documents":docs,"token_counts":counts,
            "allocation":{"channels":CUT,"layers_one_based":[4,25],"minimum_layer":MIN,"maximum_layer":MAX,
                          "label_risk_shortlist":SHORT,"predictors_per_delete":OPTIONS,"max_BF16_pre_round_norm_ratio":LIMIT},
            "definition":"Preserve every prior support column and all landed vocabulary factors and QKV. Reuse 360-stage "
                         "full-label worst-domain VJP shortlisting, two activation-correlated potential predictors, and "
                         "coupled global signed/covariance allocation. The new conservative rate limit is four to sixteen "
                         "full SwiGLU channels per layer. Fit the single compensation coefficient with equal-domain input "
                         "and label-direction weights. Within each domain use local squared row normalization times "
                         "(0.5 + 0.5 clip((g_t dot W_removed)^2 / mean, max=4)). Limit each chosen BF16 predictor change "
                         "to 2% before rounding then derive allocation scores from the actual rounded residual. "
                         "Use same FIT local BF16 guards and publish the frozen same-mask straight-slice PROBE. "
                         "Reuse the pre-existing disjoint FIT and PROBE scopes, with no new training text or iterations.",
            "gate":"Each PROBE NLL increment <=0.005 nats, equally weighted macro <=0.002, and each full-vocab KL <=0.003. "
                   "If admitted for physical export, test previously unseen natural cohorts vs this qualified 3.109334% parent, "
                   "using +0.5% exposed RU/ZH and +0.25% ordinary Arabic/C4, then original 800 strict and original utility."},training


def prior_support(originals):
    old = read(qualified.REPORT/"fit_merged_selection.json")["layers"]
    support = {}
    for i in LAYER:
        record = old[str(i+1)]
        gone = record["removed_physical_swiglu_channels"]
        survived = np.delete(np.arange(originals[i]["down_proj"].shape[1]+len(gone)), gone)
        protect = set(record["previously_protected_columns"])
        if record["fit_only_accepted"]:
            protect.update(record["paired_kept_columns"])
        original = np.array(sorted(protect),dtype=int)
        live = np.searchsorted(survived,original)
        if not np.array_equal(survived[live],original):
            raise ValueError("A prior qualified fold column was displaced or misread")
        support[i] = live
    return support


@torch.inference_mode()
def draft(groups, state, protected):
    w = state["down_proj"].float()
    forbidden = torch.zeros(w.shape[1],device=DEVICE,dtype=torch.bool)
    forbidden[torch.as_tensor(protected,device=DEVICE)] = True
    domains = []
    for clips in groups.values():
        risk = []
        for trace in clips:
            h = trace["features"].float() * (trace["gradient"].float()@w)
            risk.append(h.sum(0).abs()+h.square().sum(0).sqrt())
        domains.append(torch.stack(risk).mean(0))
    shortlist = torch.stack(domains).amax(0).masked_fill(forbidden,torch.inf).argsort(stable=True)[:SHORT].sort().values
    forbidden[shortlist] = True
    normalized = torch.cat([t["features"].float()*t["normalizer"][:,None] /
                            sum(len(r["features"]) for r in clips)**.5 for clips in groups.values() for t in clips])
    norm = normalized.square().sum(0).clamp_min(1e-20)
    cov = normalized[:,shortlist].T @ normalized
    corr = cov.abs()/(norm[shortlist,None]*norm[None,:]).sqrt()
    predictors = corr.masked_fill(forbidden[None],-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:OPTIONS]
    deleted, kept = shortlist.repeat_interleave(OPTIONS), predictors.flatten()
    drop, keep = w[:,deleted], w[:,kept]
    numerator, denominator = [], []
    for clips in groups.values():
        fx = torch.cat([t["features"][:,kept].float()*t["normalizer"][:,None] for t in clips])
        fy = torch.cat([t["features"][:,deleted].float()*t["normalizer"][:,None] for t in clips])
        direction = torch.cat([t["gradient"].float()@drop for t in clips]).square()
        direction = .5 + .5 * (direction / direction.mean(0).clamp_min(1e-20)).clamp_max(4)
        numerator.append((direction*fx*fy).mean(0))
        denominator.append((direction*fx.square()).mean(0))
    coeff = torch.stack(numerator).sum(0) / torch.stack(denominator).sum(0).clamp_min(1e-20)
    update = drop * coeff
    dose = (LIMIT*keep.norm(dim=0)/update.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
    modified = (keep+update*dose).bfloat16()
    change = modified.float()-keep
    local, readout, signed = [], [], []
    drop_sq, change_sq, cross = drop.square().sum(0), change.square().sum(0),(drop*change).sum(0)
    for clips in groups.values():
        fx = torch.cat([t["features"][:,kept].float()*t["normalizer"][:,None] for t in clips])
        fy = torch.cat([t["features"][:,deleted].float()*t["normalizer"][:,None] for t in clips])
        error = (fy.square()*drop_sq+fx.square()*change_sq-2*fx*fy*cross).mean(0)
        impulses = [((t["gradient"].float()@change)*t["features"][:,kept].float()
                    -(t["gradient"].float()@drop)*t["features"][:,deleted].float()) for t in clips]
        local.append(error.clamp_min(0))
        readout.append(torch.cat(impulses)/len(impulses)**.5)
        signed.append(sum(v.sum(0) for v in impulses)/len(impulses))
    return (deleted.cpu().numpy(),kept.cpu().numpy(),modified,torch.stack(local).cpu().numpy(),
            readout,torch.stack(signed).cpu().numpy())


def native(device):
    with patch.object(DEPTH.prior.capacity,"REPORT",REPORT):
        model = DEPTH.prior.capacity.load_native(device)
    return qualified.attach_input_complement(model)


def construct(plan,training):
    with patch.object(DEPTH.prior.capacity,"REPORT",qualified.REPORT):
        model = DEPTH.prior.capacity.load_native.__wrapped__(DEVICE)
    model = qualified.attach_input_complement(model)
    model.requires_grad_(False)
    originals = {i:{name:getattr(model.model.layers[i].mlp,name).weight.detach()
                    for name in ("down_proj","gate_proj","up_proj")} for i in LAYER}
    protected = prior_support(originals)
    with patch.object(DEPTH,"DEVICE",DEVICE):
        fit,receipt = DEPTH.fit_traces(model,training)
    drafts = {i:draft(DEPTH.prior.by_domain(fit,i),originals[i],protected[i]) for i in LAYER}
    print("Weighted same-depth physical pair proposals",len(drafts),SHORT*OPTIONS,flush=True)
    with patch.multiple(qualified,CUT=CUT,MIN_CUT=MIN,MAX_CUT=MAX):
        picks,schedule = qualified.allocation(drafts)
    width,straight,merged,records = {},{},{},{}
    with torch.inference_mode():
        for i in LAYER:
            delete, keep, candidates = drafts[i][:3]
            selected = picks[i]
            gone = torch.as_tensor(delete[selected],device=DEVICE)
            predictors = torch.as_tensor(keep[selected],device=DEVICE)
            w = originals[i]["down_proj"]
            mask = torch.ones(w.shape[1],device=DEVICE,dtype=torch.bool)
            mask[gone] = False
            ids = mask.nonzero().flatten()
            base = w[:,ids].contiguous()
            changed = base.clone()
            slots = torch.searchsorted(ids,predictors)
            changed[:,slots] = candidates[:,selected]
            checks = DEPTH.prior.residual_stats(DEPTH.prior.by_domain(fit,i),w,ids,changed)
            max_dose = float(((changed[:,slots].float()-base[:,slots].float()).norm(dim=0)/base[:,slots].float().norm(dim=0)).max())
            use = all(r["change_pct"]<=0 for r in checks.values()) and any(r["change_pct"]<0 for r in checks.values()) and max_dose<=.027
            width[i],straight[i],merged[i] = ids,base,changed if use else base
            records[str(i+1)] = {"removed":gone.tolist(),"support":predictors.tolist(),"protected_parent_support":protected[i].tolist(),
                                 "fit_local_by_domain":checks,"protected_fold_accepted":use,"actual_max_bf16_ratio":max_dose}
    del fit,drafts
    gc.collect()
    checked = sum(v["protected_fold_accepted"] for v in records.values())
    lock = REPORT/"fit_schedule.json"
    save(lock,{"plan_sha256":sha256(REPORT/"plan.json"),"fitting":receipt,"safe_fit_fold_layers":checked,"layers":records,"allocation":schedule})
    seq = {(d,j+1):ids for d,s in training.items() for j,ids in enumerate(s["probe"])}
    readout = DEPTH.prior.readout
    with torch.inference_mode():
        cache = readout.run_reference(model,seq,DEVICE)
        DEPTH.prior.install(model,originals,width,straight)
        first = readout.measure(model,"same_mask_slice",DEVICE,seq,cache)
        DEPTH.prior.install(model,originals,width,merged)
        second = readout.measure(model,"weighted_merge",DEVICE,seq,cache)
    del cache
    stats = {}
    for d in training:
        a,b = [readout.describe([r for r in raw if r["domain"]==d]) for raw in (first,second)]
        stats[d] = {"slice":a,"merge":b,"merge_minus_slice_nll":b["mean_nll"]-a["mean_nll"]}
    DEPTH.prior.csv_save(REPORT/"probe_per_position.csv",[*first,*second])
    shapes = [l.mlp.gate_proj.out_features for l in model.model.layers]
    nll = [v["merge"]["delta_nll_vs_qualified"] for v in stats.values()]
    macro = sum(nll)/len(nll)
    gate = {"domains_true_nll":max(nll)<=.005,"equal_domain_macro_nll":macro<=.002,
            "domains_full_softmax_KL":max(v["merge"]["anchor_softmax_kl_mean"] for v in stats.values())<=.003}
    verdict = {"intermediate_sizes_after":shapes,"fit_sha256":sha256(lock),"native_probe_each_domain":stats,
               "probe_raw_sha256":sha256(REPORT/"probe_per_position.csv"),"same_vm_loaded_parameter_count":sum(p.numel() for p in model.parameters()),
               "true_macro_nll_delta_nats_vs_qualified_3p109334":macro,"frozen_independent_checks":gate,"admitted_for_export":all(gate.values())}
    if verdict["same_vm_loaded_parameter_count"]!=plan["parameters"]:
        raise ValueError("The actual BF16 native installed matrices fail the preregistered budget")
    save(REPORT/"static_rank_transfer.json",verdict)
    print("Weighted same-mask independent PROBE",gate,macro,nll,flush=True)
    if verdict["admitted_for_export"]:
        with patch.multiple(DEPTH,REPORT=REPORT,WORK=WORK,ARM=ARM,DELTA=DELTA):
            DEPTH.persist(model,plan,shapes)


def register_fresh():
    construction = read(REPORT/"construction.json")
    static = read(REPORT/"static_rank_transfer.json")
    if not static["admitted_for_export"] or construction["parameters"]!=static["same_vm_loaded_parameter_count"]:
        raise ValueError("The real production model has not cleared the original PROBE")
    files = (Path(__file__),REPORT/"plan.json",REPORT/"construction.json",REPORT/"fit_schedule.json",
             REPORT/"static_rank_transfer.json",anchor.REPORT/"qualification_receipt.json")
    scope = {"source_sha256":{str(x):sha256(x) for x in files},"candidate":construction,
             "base":read(anchor.REPORT/"construction.json"),"new_natural_gate":"Exposed RU/ZH +0.5%, ordinary Arabic / C4 +0.25%, "
             "paired upper versus physically qualified 3.109334% same vocabulary reference. No change to subsequent gates."}
    OUT.mkdir(exist_ok=True)
    p = OUT/"preregistered_scope.json"
    if p.exists() and read(p)!=scope:
        raise ValueError("The same frozen weighted physical entity must be used")
    if not p.exists():
        save(p,scope)


def follow(action):
    this = SimpleNamespace(REPORT=REPORT,WORK=WORK,OUT=OUT,ARM=ARM,DEVICE=DEVICE,anchor=anchor,native=native,read=read)
    if action=="fresh":
        with patch.multiple(fresh,experiment=this,REPORT=REPORT,OUT=OUT,DEVICE=DEVICE,BASE=REFERENCE,
                            SALT="qwen15b-ffn-weighted-224-independent-v1",collect_rule=register_fresh):
            fresh.screen("run")
        return
    with patch.object(formal.screen,"OUT",OUT),patch.multiple(formal,trial=this,REPORT=REPORT,OUT=STRICT):
        with patch.multiple(formal.gates.evaluator,ARM=ARM,FOUR=anchor.REPORT,REPORT=REPORT,OUT=STRICT,BASE=REFERENCE,
                            prepare=formal.prepare,native=formal.model):
            formal.gates.evaluator.run(SimpleNamespace(action=action,work=WORK,report=REPORT,device=DEVICE))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("export","fresh","freeze","run","utility"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if action=="export":
        plan,training = freeze()
        p = REPORT/"plan.json"
        if p.exists() and read(p)!=plan:
            raise ValueError("The fixed physical weighted-merge experiment changed")
        if not p.exists():
            save(p,plan)
        if (REPORT/"static_rank_transfer.json").exists():
            raise ValueError("The sole fixed export has already reached its independent probe verdict")
        construct(plan,training)
    else:
        follow(action)
