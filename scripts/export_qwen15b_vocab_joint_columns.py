"""Jointly select and fit exact-vocabulary columns under the real trained readout."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import export_qwen15b_vocab_fisher_columns as diagonal
import export_qwen15b_vocab_low_columns as shared
from prepare_qwen15b_weight_parent_runtime import STATE
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import EMBED, read
from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = diagonal.REPORT.with_name("qwen15b_vocab_joint_columns")
WORK = diagonal.WORK.with_name("qwen15b_vocab_joint_columns")
ARM = "rank128_exact_joint_columns9"
DEVICE, WIDTH, DICT = diagonal.DEVICE, diagonal.WIDTH, diagonal.DICT
DROPPED, PROTECTED, CUT = diagonal.DROPPED, diagonal.PROTECTED, diagonal.CUT
ANCHOR, anchor = diagonal.ANCHOR, diagonal.anchor
STEPS, TRUST, BIAS, RIDGE = 8, .20, .25, .05


def freeze():
    plan,training=diagonal.freeze()
    previous=read(diagonal.REPORT/"construction.json")
    qualified=plan["qualified_base"]
    decision=read(diagonal.REPORT/"fresh_capacity_screen/decision.json")
    if previous["parameters"]!=plan["parameters"] or decision["passed_to_old_strict"]:
        raise ValueError("The one joint candidate must match the frozen failed diagonal budget")
    sources=(Path(__file__),Path(diagonal.__file__),Path(shared.__file__),
             diagonal.REPORT/"plan.json",diagonal.REPORT/"construction.json",diagonal.REPORT/"static_distribution.json",
             diagonal.REPORT/"fresh_capacity_screen/decision.json")
    plan["source_sha256"].update({str(p):sha256(p) for p in sources})
    plan["matched_same_parameter_diagonal"]=previous
    plan["rule"]=("Keep exactly the prior protected true exact rows, data, candidate-axis shortlist, old near rows, "
                  "and charged tensor budget. Use full FIT physical-alias posterior and true-label first-order "
                  "score from the qualified model. In each language/corpus, evaluate covariance of pairs of "
                  "projected logit disturbances under the frozen readout posterior, not only the individual "
                  "variances. Add one axis at a time by the lowest worst-domain absolute cumulative "
                  "true-label first-order bias plus half cumulative fully coupled Fisher variance. "
                  "Then jointly fit the 1527x9 BF16 predictor with eight fixed preconditioned conjugate-gradient "
                  "steps solving the centered full-softmax Fisher approximation under unchanged FIT hidden "
                  "states. Add a per-domain mean logit shift penalty and fixed scaled ridge, cap each update "
                  "column at 20% of the Euclidean predictor norm, and round once to BF16. Compare real unmodified "
                  "PROBE full-vocabulary target NLL/KL to the Euclidean predictor for exactly these same nine "
                  "coordinates, after construction. No historical scored Arabic natural document or target participates.")
    plan["steps_trust_bias_relative_ridge"]={"cg_steps":STEPS,"per_column_update_cap":TRUST,
                                           "centered_mean_penalty":BIAS,"relative_ridge":RIDGE}
    plan["preserved_parameter_count"]=qualified["parameters"]-CUT
    return plan,training


@torch.inference_mode()
def select_joint(old,columns,exposures,protected,full):
    # Candidate rows hold their original geometry here; only the selection objective changes.
    cov = shared.covariance(old)
    reg = shared.RIDGE*cov.diag().mean()
    regular = cov + torch.eye(WIDTH,device=DEVICE,dtype=torch.float64)*reg
    precision = torch.cholesky_inverse(torch.linalg.cholesky(regular))
    delta = -full @ (precision[:,columns]/precision[columns,columns]).float()
    delta.masked_fill_(protected[:,None],0)
    domain_details=[]
    for groups in exposures.values():
        h=torch.cat([x[0] for x in groups])[:,columns]
        p=torch.cat([x[1] for x in groups])
        labels=torch.cat([x[2] for x in groups])
        mu=p@delta
        tv=delta.index_select(0,labels.clamp_max(len(full)-1))
        tv.masked_fill_((labels>=len(full))[:,None],0)
        g=((mu-tv)*h).mean(0)
        f=((p@delta.square()-mu.square()).clamp_min(0)*h.square()).mean(0)
        domain_details.append((h,p,mu,g,f))
    linear=torch.stack([v[3] for v in domain_details])
    diagonal_risk=torch.stack([v[4] for v in domain_details])
    subset=[]
    diag_trajectory=[]
    running_linear=torch.zeros(len(linear),device=DEVICE)
    running_cov=torch.zeros_like(running_linear)
    marginal=torch.zeros_like(linear)
    possible=torch.ones(linear.shape[1],device=DEVICE,dtype=torch.bool)
    for step in range(DROPPED):
        g=running_linear[:,None]+linear
        f=running_cov[:,None]+diagonal_risk+2*marginal
        score=(g.abs()+.5*f.clamp_min(0)).amax(0)
        chosen=int(score.masked_fill(~possible,torch.inf).argmin())
        subset.append(chosen)
        possible[chosen]=False
        diag_trajectory.append({"ordinal":step+1,"selected_axis":int(columns[chosen]),
                                "joint_worst_domain_nats":float(score[chosen]),
                                "joint_nll_linear_by_domain":g[:,chosen].tolist(),
                                "joint_fisher_by_domain":f[:,chosen].tolist()})
        running_linear=g[:,chosen]
        running_cov=f[:,chosen]
        cross=[]
        for h,p,mu,_,_ in domain_details:
            raw=p@(delta*delta[:,chosen,None])
            cov_term=raw-mu[:,chosen,None]*mu
            cross.append((cov_term*h*h[:,chosen,None]).mean(0))
        marginal+=torch.stack(cross)
        print("Locked joint softmax axis",step+1,int(columns[chosen]),float(score[chosen]),flush=True)
    return regular,cov,columns[subset].sort().values,diag_trajectory


class JointSoftmax:
    """Evaluate unchanged exact-row probabilities and their jointly perturbed logits."""

    def __init__(self,x,y,groups):
        self.x=x
        self.y=y
        self.groups=groups
        self.parts=len(groups)
        self.bias_gradient=tuple(x.T@(p.T@h)/len(h) for h,p in groups)
        self.diag=sum((x.square().T@p.mean(0))[:,None] * h.square().mean(0)[None,:]
                      for h,p in groups) / self.parts
        self.ridge=(RIDGE*self.diag.mean()).clamp_min(1e-9)
        self.preconditioner=(self.diag+self.ridge).clamp_min(1e-9)
        self.y_scores=tuple(h @ y.T for h,p in groups)

    def multiply(self,r,full=False):
        force=torch.zeros_like(r)
        for i,(h,p) in enumerate(self.groups):
            err=(h@r.T)@self.x.T
            if full:
                err-=self.y_scores[i]
            mean=(p*err).sum(1)
            center=p*(err-mean[:,None])
            domain=self.x.T@(center.T@h)/len(h)
            force+=domain+BIAS*mean.mean()*self.bias_gradient[i]
        result=force/self.parts
        return result if full else result+self.ridge*r

    def exact_posterior_nll(self,r):
        data=[]
        for i,(h,p) in enumerate(self.groups):
            err=(h@r.T)@self.x.T-self.y_scores[i]
            # FIT true labels are all protected or unchanged legacy approximate IDs.
            mean=(p*err).sum(1)
            logz=torch.log1p((p*torch.expm1(err)).sum(1))
            data.append({"true_label_nll_delta":float(logz.mean()),"full_reference_KL":float((logz-mean).mean())})
        return data


@torch.inference_mode()
def solve_joint(x,y,groups,original):
    metric=JointSoftmax(x,y,groups)
    r0=original.float()
    gradient=metric.multiply(r0,full=True)
    residual=-gradient
    z=residual/metric.preconditioner
    direction=z.clone()
    change=torch.zeros_like(r0)
    rz=(residual*z).sum()
    convergence=[]
    for _ in range(STEPS):
        hd=metric.multiply(direction)
        step=rz/(direction*hd).sum().clamp_min(1e-20)
        change+=step*direction
        residual-=step*hd
        newz=residual/metric.preconditioner
        nxt=(residual*newz).sum()
        direction=newz+(nxt/rz.clamp_min(1e-20))*direction
        rz=nxt
        convergence.append(float(residual.norm()))
    cap=(TRUST*r0.norm(dim=0)/change.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
    learned=(r0+change*cap).bfloat16()
    return learned,{"initial_residual_norm":float(gradient.norm()),"residual_by_fixed_CG_step":convergence,
                    "regularization":float(metric.ridge),"clipped_columns":int((cap<1).sum()),
                    "actual_bf16_relative_update":((learned.float()-r0).norm(dim=0)/r0.norm(dim=0)).tolist(),
                    "exact_train_posterior_euclidean_predictor":metric.exact_posterior_nll(r0),
                    "exact_train_posterior_joint_predictor":metric.exact_posterior_nll(learned.float())}


@torch.inference_mode()
def full_survey(plan,training):
    source=Path(plan["qualified_base"]["path"])
    check_files(source,plan["qualified_base"]["files"])
    oldcheck=Path(plan["matched_same_parameter_diagonal"]["path"])
    check_files(oldcheck,plan["matched_same_parameter_diagonal"]["files"])
    state=load_file(source/"model.safetensors")
    exact=state[EMBED]
    mapping=read(source/"mapping.json")
    old=read(diagonal.REPORT/"static_distribution.json")
    protect=load_file(oldcheck/"vocabulary.safetensors")["protected_rows"].long()
    protected=torch.zeros(len(exact),dtype=torch.bool,device=DEVICE)
    protected[protect.to(DEVICE)]=True
    model=anchor.native(DEVICE)
    recordings,regen,mandatory=diagonal.posterior(model,training,mapping)
    if not protected.equal(regen):
        raise ValueError("The joint same-budget control does not share the prior fixed protection mask")
    del model
    gc.collect()
    allrows=exact.to(DEVICE).float()
    pool=torch.tensor(old["shortlist_coordinates"],device=DEVICE)
    ridge,cov,columns,selection=select_joint(exact,pool,recordings,protected,allrows)
    keep=torch.ones(WIDTH,dtype=torch.bool,device=DEVICE)
    keep[columns]=False
    remain=keep.nonzero().flatten()
    simple=torch.linalg.solve(ridge[remain][:,remain],cov[remain][:,columns]).bfloat16()
    x=allrows[~protected][:,remain].contiguous()
    y=allrows[~protected][:,columns].contiguous()
    groups=[(torch.cat([v[0] for v in data])[:,columns].contiguous(),
             torch.cat([v[1] for v in data])[:,~protected].contiguous()) for data in recordings.values()]
    learned,fit=solve_joint(x,y,groups,simple)
    save_file({"euclidean_predictor":simple.cpu()},WORK/"same_nine_euclidean_predictor.safetensors")
    norms,errors={},{}
    for title,project in (("euclidean_bf16",simple),("joint_bf16",learned)):
        predicted=(x@project.float()).bfloat16().float()
        err=(predicted-y).square().sum(1)
        energies=allrows[~protected].square().sum(1)
        errors[title]=float((err.sum()/allrows.square().sum()).sqrt())
        norms[title]=shared.quantiles((err/energies.clamp_min(1e-20)).sqrt())
    axis=load_file(STATE)["indices"][:,-1]
    parents=int((axis[axis>=DICT]-DICT).unique().numel())
    proof={"physical_exact_rows":len(exact),"globally_dropped_coordinate_ids":columns.tolist(),
           "fixed_true_exact_parent_count":parents,"restored_full_exact_rows":len(protect),
           "mandatory_exact_rows":mandatory,"static_weight_rmse":errors,"changed_row_RMS_quantiles":norms,
           "fit_domain_order":list(recordings),"fixed_joint_covariance_selection":selection,
           "learned_predictor":fit,"comparison_predictor_sha256":sha256(WORK/"same_nine_euclidean_predictor.safetensors"),
           "plan_sha256":sha256(REPORT/"plan.json")}
    save(REPORT/"static_distribution.json",proof)
    print("Joint BF16 predictor physical table geometry and original-FIT exact posterior",proof,flush=True)
    return state,mapping,proof,remain.cpu(),columns.cpu(),learned.cpu(),protect,torch.tensor([0]),torch.empty(0,dtype=torch.long)


def native(device):
    with patch.multiple(shared,REPORT=REPORT,WORK=WORK,ARM=ARM):
        return shared.native(device)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","construct"))
    action=p.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan,training=freeze()
    lock=REPORT/"plan.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("The one frozen joint output candidate changed")
    if not lock.exists():
        save(lock,plan)
    if action=="construct":
        if (REPORT/"construction.json").exists():
            raise ValueError("Refuse to replace the frozen joint output candidate")
        with patch.multiple(shared,REPORT=REPORT,WORK=WORK,ARM=ARM,DEVICE=DEVICE,
                            survey=lambda _:full_survey(plan,training)):
            shared.construct(plan)
