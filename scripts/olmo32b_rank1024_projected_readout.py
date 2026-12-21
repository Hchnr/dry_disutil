"""Reselect only a small residual subspace under the fixed 1024-dimensional budget."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import olmo32b_rank1280_tail_guard as earlier
import torch


base, shared, first, anchors, witnesses = earlier.base, earlier.shared, earlier.first, earlier.anchors, earlier.witnesses
REPORT = anchors.REPORT / "nested_rank1024_projected_risk"
OUT = anchors.OUT / "nested_rank1024_projected_risk"
PARENT_REPORT = earlier.REPORT / earlier.ROLES[1]
PARENT = earlier.OUT / earlier.ROLES[1]
ROLES = ("nested_refit_1024", "projected_posteriors_1024")
RANK, PROTECT, OLD_RANK, TAIL, WIDTH = 1024,960,1280,8192,5120
RISK_QUANTILE, MAX_WEIGHT_GROWTH = .95,.25
TARGET = 30_802_534_656


def freeze(devices):
    previous=base.read(earlier.REPORT/"protocol.json")
    outcome=base.read(earlier.REPORT/"outcome.json")
    admitted=PARENT_REPORT/"original_utility/quality_gate_decisions.json"
    checked=base.read(admitted)[earlier.ROLES[1]]
    seal=base.read(PARENT/first.accepted.MANIFEST)
    source=base.read(first.PARENT/first.accepted.MANIFEST)
    if (previous["rank"]!=OLD_RANK or outcome["selected"]!=earlier.ROLES[1] or
            outcome["original_utility"]!="pass" or checked["qualification"]!="pass" or
            seal["physical_parameters"]-(OLD_RANK-RANK)*(TAIL+WIDTH)!=TARGET):
        raise ValueError("The accepted nested rank-1280 source or locked 1024 budget changed")
    head=base.read(PARENT/first.INDEX)["weight_map"]["lm_head.weight"]
    changes={head,first.INDEX,first.LAYOUT,"overlay.json"}
    if any(source["files"][k]!=v for k,v in seal["files"].items() if k not in changes):
        raise ValueError("Unexpected difference between the accepted source body and the physical export base")
    refs=(Path(__file__),Path(earlier.__file__),Path(first.__file__),Path(anchors.__file__),
          earlier.REPORT/"protocol.json",earlier.REPORT/"outcome.json",admitted,PARENT/first.accepted.MANIFEST,
          first.PARENT/first.accepted.MANIFEST,PARENT/"tokenizer.json",shared.REPORT/"protocol.json",
          first.accepted.GLOBAL/"protocol.json",first.accepted.GLOBAL/"teacher"/"fresh_c4.jsonl",
          *(PARENT_REPORT/"development"/f"{task}.jsonl" for task in shared.TASKS),PARENT_REPORT/"fresh_c4.jsonl")
    plan={"devices":list(map(str,devices)),"roles":ROLES,"parameters":TARGET,
          "source_rank":OLD_RANK,"rank":RANK,"fixed_parent_directions":PROTECT,
          "researched_directions":RANK-PROTECT,"parent_complement":OLD_RANK-PROTECT,
          "risk_quantile":RISK_QUANTILE,"max_relative_row_weight":MAX_WEIGHT_GROWTH,
          "fit":previous["fit"],"check":previous["check"],"tail":previous["tail"],
          "nested_control":"Take dominant 1024 of the accepted 1280 BF16 axes. Fit true exact-list "
                           "output weight minus the four fixed BF16 anchors against the rounded basis.",
          "projected_candidate":"Freeze dominant 960 parent BF16 axes. Recover their whitened orthonormal span, "
                                "project out of the remaining 320 parent axes, and orthonormalize that complement. "
                                "Choose the remaining 64 by a bounded posterior-risk-weighted covariance of the "
                                "true anchored residual restricted to that existing span.",
          "risk":"On the original FIT forward states compute complete-head true probability times positive "
                 "increase in squared native logit error from accepted 1280 to nested 1024. "
                 "Average equal-domain scores normalized by their respective total. Use 1+0.25 times risk divided "
                 "by its 95th percentile and clipped to [0,1]. This stabilizes ordinary PCA loss and selects no "
                 "new axes from outside the accepted 1280 span. Refit actual BF16 coefficients and fixed mass bias.",
          "selection":"Both arms receive identical old development checks. Predesignated weighted candidate first, "
                      "nested control only if the weighted arm fails. Open exactly the chosen arm's old three "
                      "independent text panels if eligible, then the full original downstream utility on all pass.",
          "source_sha256":{str(p):shared.sha256(p) for p in refs}}
    lock=REPORT/"protocol.json"
    if lock.exists():
        if base.read(lock)!=plan:
            raise ValueError("The frozen projected-risk rank-1024 design changed")
    else:
        shared.save(lock,plan)
    return plan


def fit_coefficients(white,factor,basis):
    directions=basis.float() @ factor
    normal=torch.linalg.cholesky(directions @ directions.T)
    coefficient=torch.cholesky_solve((white @ directions.T).T,normal).T.bfloat16().contiguous()
    error=(white-coefficient.float() @ directions).square().sum()
    return coefficient,float(error / white.square().sum())


def response_risk(model,parent,control,frames,tail):
    native=[]
    for domain,hidden in frames.items():
        risk = hidden.new_zeros((TAIL,),dtype=torch.float32)
        p_mass = risk.clone()
        for h in hidden.split(192):
            out=model.lm_head(h).float()
            exact=out.index_select(-1,tail)
            weight=(exact-out.logsumexp(-1,keepdim=True)).exp()
            original=parent(h).index_select(-1,tail).float()
            narrowed=control(h).index_select(-1,tail).float()
            harm=((narrowed-exact).square()-(original-exact).square()).clamp_min(0)
            risk += (weight*harm).sum(0)
            p_mass += weight.sum(0)
        native.append((risk,p_mass))
    risks=torch.stack([r/r.sum().clamp_min(1e-35) for r,_ in native]).mean(0)
    scale=risks.quantile(RISK_QUANTILE).clamp_min(1e-35)
    normalized=(risks/scale).clamp(0,1)
    weights=1+MAX_WEIGHT_GROWTH*normalized
    return risks,weights, {"risk_p95":float(scale),"weight_min":float(weights.min()),
                           "weight_mean":float(weights.mean()),"weight_max":float(weights.max()),
                           "effective_risk_rows":float(risks.square().sum().clamp_min(1e-35).reciprocal()),
                           "fit_posterior_mass_in_tail":[float(p.sum()) for _,p in native]}


def reselect(parent,white,factor,weights):
    fixed=parent.basis[-PROTECT:].detach().contiguous()
    fixed_white=fixed.float() @ factor
    common=torch.linalg.qr(fixed_white.T.contiguous(),mode="reduced").Q
    residual=parent.basis[:-PROTECT].float() @ factor
    complement=residual-(residual @ common) @ common.T
    room=torch.linalg.qr(complement.T.contiguous(),mode="reduced").Q
    if room.shape!=(WIDTH,OLD_RANK-PROTECT) or float((common.T @ room).abs().max())>2e-4:
        raise ValueError("The remaining accepted span must be orthogonal to retained principal axes")
    within=white @ room
    covariance=within.T @ (within * weights[:,None])
    eigenvalues,eigenvectors=torch.linalg.eigh((covariance+covariance.T)*.5)
    directions=room @ eigenvectors[:,-(RANK-PROTECT):]
    new=torch.linalg.solve_triangular(factor.T.contiguous(),directions,upper=True).T.bfloat16().contiguous()
    basis=torch.cat((new,fixed),dim=0)
    proof={"projected_available_axes":room.shape[1],"common_bf16_rows":len(fixed),
           "min_selected_eigenvalue":float(eigenvalues[-(RANK-PROTECT)]),
           "padded_span_max_intersection":float((common.T @ room).abs().max())}
    return basis,proof


def build(plan, model, device):
    started=perf_counter()
    parent=witnesses.stored_head(PARENT,device)
    tail=torch.tensor(plan["tail"],device=device)
    if parent.basis.shape!=(OLD_RANK,WIDTH) or not parent.logical_rows.argsort()[-TAIL:].equal(tail):
        raise ValueError("The approved exact tail and PCA orientation changed")
    frames,_=first.capture(model,plan["fit"])
    _,z=first.posterior(frames,model.lm_head.weight)
    truth=model.lm_head.weight[tail]
    factor=torch.linalg.cholesky(anchors.metric(frames))
    origin=(parent.weight[parent.ancestors].float()*parent.anchor_gains.float()[:,:,None]).sum(1)
    white=(truth.float()-origin) @ factor
    basis=parent.basis[-RANK:].detach().contiguous()
    control,control_error=fit_coefficients(white,factor,basis)
    base_values,uniform=earlier.calibrated(parent,basis,control,frames,z,truth)
    risk,weight,observed=response_risk(model,parent,uniform,frames,tail)
    changed,subspace=reselect(parent,white,factor,weight)
    revision,new_error=fit_coefficients(white,factor,changed)
    focused_values,_=earlier.calibrated(parent,changed,revision,frames,z,truth)
    if not changed[-PROTECT:].equal(basis[-PROTECT:]):
        raise ValueError("The common 960 BF16 directions must be identical")
    receipts={}
    heads={"accepted_1280":parent}
    manifest=base.read(first.PARENT/first.accepted.MANIFEST)
    for role,values in zip(ROLES,(base_values,focused_values),strict=True):
        expected=manifest["physical_parameters"]-model.lm_head.weight.numel()+sum(t.numel() for t in values.values())
        if expected!=TARGET or any(t.dtype!=torch.bfloat16 or not t.isfinite().all() for t in values.values()):
            raise ValueError("Unexpected physical readout or nonfinite BF16 payload")
        with patch.object(first,"OUT",OUT):
            receipts[role]=first.export(role,manifest,values,torch.cat((parent.logical_rows,parent.ancestors.flatten())).int(),
                                        expected)
        reconstructed=heads[role]=witnesses.stored_head(OUT/role,device)
        for key,tensor in values.items():
            recovered=getattr(reconstructed,key.rsplit(".",1)[1])
            if not recovered.view(torch.int16).equal(tensor.view(torch.int16)):
                raise ValueError(f"Native BF16 factor did not round-trip: {key}")
        if not reconstructed.logical_rows.equal(parent.logical_rows) or not reconstructed.ancestors.equal(parent.ancestors):
            raise ValueError("A retained exact row index changed")
        print("Native physical rank1024",role,expected,flush=True)
    checked,_=first.capture(model,plan["check"])
    diagnostic=earlier.prior.untouched_native_check(model,checked,heads,tail)
    shared.save(REPORT/"construction.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                                            "roles":receipts,"risk":observed,"subspace":subspace,
                                            "top_risk_rows":tail[risk.argsort(descending=True,stable=True)[:128]].tolist(),
                                            "white_squared_residual_fraction":dict(zip(ROLES,(control_error,new_error))),
                                            "check":diagnostic,"fit_causal_inputs":sum(map(len,frames.values())),
                                            "check_causal_inputs":sum(map(len,checked.values())),
                                            "build_seconds":perf_counter()-started})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices",type=int,nargs=2,default=(5,6))
    args=cli.parse_args()
    if set(args.devices)!={5,6}:
        cli.error("Use the exclusively allocated GPU pair 5/6")
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for i in sorted(args.devices):
            lock=locks.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices=[torch.device(f"cuda:{i}") for i in args.devices]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        plan=freeze(devices)
        with patch.multiple(earlier,REPORT=REPORT,OUT=OUT,ROLES=ROLES,TARGET=TARGET,
                            PARENT_REPORT=PARENT_REPORT,build=build):
            earlier.run(plan,devices)
