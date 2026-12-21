"""Select actual Qwen exact-vocabulary columns using seven-domain full-softmax signals."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

import export_qwen15b_vocab_low_columns as prior
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import EMBED, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = prior.REPORT.with_name("qwen15b_vocab_fisher_columns")
WORK = prior.WORK.with_name("qwen15b_vocab_fisher_columns")
ARM = "rank128_exact_fisher_columns9"
DEVICE, WIDTH, DICT = prior.DEVICE, prior.WIDTH, prior.DICT
DROPPED, PROTECTED, SHORTLIST = 9, 20127, 128
CUT = (124635 - PROTECTED) * DROPPED - (WIDTH - DROPPED) * DROPPED - DICT * WIDTH
anchor = prior.anchor
ANCHOR = anchor.ANCHOR


def freeze():
    anchor = prior.anchor
    model = read(anchor.REPORT / "construction.json")
    origin = read(anchor.REPORT / "plan.json")
    proof = read(anchor.REPORT / "qualification_receipt.json")
    failed = read(prior.REPORT / "fresh_capacity_screen/decision.json")
    _, data, documents, counts = anchor.base.prior.calibration.inputs()
    if (model["parameters"] != proof["parameters"] or proof["qualification"] != "pass" or failed["passed_to_old_strict"]
            or counts != {"fit": 3584, "probe": 3584}):
        raise ValueError("The qualified reference and preexisting training split must be fixed")
    refs = (Path(__file__),Path(prior.__file__),Path(anchor.__file__),
            Path(anchor.base.prior.calibration.__file__), anchor.REPORT/"qualification_receipt.json",
            anchor.REPORT/"construction.json",RECEIPT, prior.REPORT/"fresh_capacity_screen/decision.json")
    plan = {"source_sha256":{str(p):sha256(p) for p in refs},
       "qualified_base":model,"anchor":origin["anchor"],"teacher":origin["teacher"],
       "teacher_parameters":origin["teacher_parameters"],"parameters":model["parameters"]-CUT,
       "additional_parameters_removed":origin["additional_parameters_removed"]+CUT,
       "additional_net_BF16_parameters_removed":CUT,"dropped_exact_dimensions":DROPPED,
       "protected_exact_rows":PROTECTED,"training_documents":documents,"unique_training_input_tokens":counts,
       "original_dictionary_BF16_parameters_charged":DICT*WIDTH,
       "rule":"The only eligible training signals are original FIT documents, full logical BF16 teacher-like qualified "
              "logits and actual target labels. Globally protect every old exact parent, early token and the FIT target "
              "physical rows, then complete the fixed 20127 slots by maximum mean posterior probability by domain. "
              "Use the previously specified anchor weight conditioning to shortlist 128 predictable coordinate columns. "
              "On these exact columns, evaluate true-target first-order and softmax diagonal Fisher risk from observed "
              "full-original-vocabulary probabilities and final hidden states under the true reference; logical aliases are "
              "summed by exact physical row. Zero approximate or protected-row perturbations. Rank worst-domain "
              "absolute document-position-equivalent NLL first-order delta plus half mean logit variance; "
              "stable coordinate ties. Choose only nine. Fit a single joint FP64 ridge reconstruction with BF16 "
              "storage; keep all previous near rows and axes. Compute actual reloaded BF16 independent natural gates. "
              "The registered PROBE is diagnostic, never a construction or candidate selection signal.",
       "physical_scope":"Only narrow exact columns, shared BF16 predictor, protected original values and dictionary counted. "
                        "Read-only quality runtime deterministically materializes a transient full BF16 exact vocabulary."}
    return plan,data


@torch.inference_mode()
def posterior(model, training, mapping):
    # Establish fixed physical aliases once, preserving all original logical probability.
    rows = np.array(mapping["tail_to_prototype"],dtype=np.int64)
    n=mapping["physical_size"]
    active=np.flatnonzero(rows<n)
    physical_rows, first=np.unique(rows[active], return_index=True)
    if not np.array_equal(physical_rows,np.arange(n)):
        raise ValueError("Some exact rows have no known original logical ID")
    one=active[first]
    extra=active[np.isin(active,one,invert=True)]
    canonical=torch.tensor(one,device=DEVICE)
    extras=torch.tensor(extra,device=DEVICE)
    repeated=torch.tensor(rows[extra],device=DEVICE)
    hidden_and_probs=defaultdict(list)
    mandatory=torch.zeros(n,dtype=torch.bool,device=DEVICE)
    indices=model.get_output_embeddings().indices[:, -1]
    mandatory[(indices[indices>=DICT]-DICT).long()]=True
    early=torch.tensor(rows[:8192],device=DEVICE)
    mandatory[early[early<n]]=True
    for domain,split in training.items():
        for sample in split["fit"]:
            tokens=torch.tensor(sample,device=DEVICE)
            hidden=model.model(input_ids=tokens[None],use_cache=False).last_hidden_state[0,:-1]
            true=torch.tensor(rows[np.asarray(sample[1:])],device=DEVICE)
            mandatory[true[true<n]]=True
            mass=[]
            for h in hidden.split(128):
                logits=model.lm_head(h)
                if logits.dtype!=torch.bfloat16 or logits.shape!=(len(h),151936):
                    raise ValueError("Fisher scoring lost the original BF16 logical vocabulary")
                prob=logits.float().softmax(-1)
                exact=prob.index_select(1,canonical)
                exact.scatter_add_(1,repeated.unsqueeze(0).expand(len(h),-1),prob.index_select(1,extras))
                mass.append(exact)
            hidden_and_probs[domain].append((hidden.float(),torch.cat(mass),true))
        print("Recorded original full softmax probabilities",domain,sum(len(x[0]) for x in hidden_and_probs[domain]),flush=True)
    score=torch.stack([torch.cat([x[1] for x in group]).mean(0) for group in hidden_and_probs.values()]).amax(0)
    room=PROTECTED-int(mandatory.sum())
    if room<0:
        raise ValueError("Fixed exact row protection does not contain required FIT true labels and old parent rows")
    support=score.masked_fill(mandatory,-torch.inf).argsort(descending=True,stable=True)[:room]
    all_protected=mandatory.clone()
    all_protected[support]=True
    return hidden_and_probs,all_protected,int(mandatory.sum())


@torch.inference_mode()
def fisher_survey(plan,training):
    source=Path(plan["qualified_base"]["path"])
    check_files(source, plan["qualified_base"]["files"])
    if sha256(STATE)!=read(RECEIPT)["state_sha256"]:
        raise ValueError("Old decoded tail state changed")
    state=load_file(source/"model.safetensors")
    exact=state[EMBED]
    mapping=read(source/"mapping.json")
    model=prior.anchor.native(DEVICE)
    exposures,support,mandatory=posterior(model,training,mapping)
    del model
    cov=prior.covariance(exact)
    reg=prior.RIDGE*cov.diag().mean()
    regular=cov+torch.eye(WIDTH,device=DEVICE,dtype=torch.float64)*reg
    precision=torch.cholesky_inverse(torch.linalg.cholesky(regular))
    sensitivity=prior.first_metric(state)
    initial=sensitivity/precision.diagonal()
    pool=initial.argsort(stable=True)[:SHORTLIST].sort().values
    # E_j minus its singleton least-squares conditional prediction.
    e=exact.to(DEVICE).float()
    scaled_precision=precision[:,pool]/precision[pool,pool]
    delta=-(e @ scaled_precision.float())
    delta.masked_fill_(support[:,None],0)
    costs=[]
    per_domain={}
    for key,docs in exposures.items():
        terms,spread=[],[]
        for h,p,labels in docs:
            selected=h[:,pool]
            mean=p @ delta
            second=p @ delta.square()
            target=delta.index_select(0,labels.clamp_max(len(e)-1))
            target.masked_fill_((labels>=len(e))[:,None],0)
            terms.append((mean-target)*selected)
            spread.append((second-mean.square()).clamp_min(0)*selected.square())
        signed=torch.cat(terms).mean(0)
        fisher=torch.cat(spread).mean(0)
        cost=signed.abs()+.5*fisher
        costs.append(cost)
        per_domain[key]={"true_label_linear_term_nats":signed.tolist(),"softmax_logit_fisher_diagonal":fisher.tolist(),
                         "normed_risk_nats":cost.tolist()}
    worst=torch.stack(costs).amax(0)
    columns=pool[worst.argsort(stable=True)[:DROPPED]].sort().values
    del exposures,e,delta
    keep=torch.ones(WIDTH,device=DEVICE,dtype=torch.bool)
    keep[columns]=False
    kept=keep.nonzero().flatten()
    fit=torch.linalg.solve(regular[kept][:,kept],cov[kept][:,columns]).bfloat16().contiguous()
    n=len(exact)
    limit=n*len(columns)-fit.numel()-DICT*WIDTH-CUT
    if limit!=PROTECTED*DROPPED or int(support.sum())!=PROTECTED:
        raise ValueError("The fixed protected exact rows and charged learned budget did not match")
    errors,energy=[],[]
    for chunk in exact.split(4096):
        w=chunk.to(DEVICE)
        prediction=(w[:,kept].float() @ fit.float()).bfloat16()
        errors.append((prediction.float()-w[:,columns].float()).square().sum(1).cpu())
        energy.append(w.float().square().sum(1).cpu())
    err=torch.cat(errors)
    energies=torch.cat(energy)
    after=err.clone()
    after[support.cpu()]=0
    prev_parents=load_file(STATE)["indices"][:,-1]
    count=int((prev_parents[prev_parents>=DICT]-DICT).unique().numel())
    info={"physical_exact_rows":n,"globally_dropped_coordinate_ids":columns.tolist(),
          "fixed_true_exact_parent_count":count,"restored_full_exact_rows":PROTECTED,
          "mandatory_exact_rows":mandatory,"shortlist_coordinates":pool.tolist(),
          "theory_all_row_relative_rms_before_protection":float((err.sum()/energies.sum()).sqrt()),
          "native_BF16_full_exact_table_relative_rms":float((after.sum()/energies.sum()).sqrt()),
          "after_protection_row_relative_RMS_quantiles":prior.quantiles((after/energies.clamp_min(1e-20)).sqrt()),
          "worst_true_training_softmax_risk_nats":worst.tolist(),"true_readout_metrics":per_domain,
          "plan_sha256":sha256(REPORT/"plan.json")}
    save(REPORT/"static_distribution.json",info)
    print("Fisher-selected coordinates and protected/native BF16 error", columns.tolist(),count,mandatory,
          info["native_BF16_full_exact_table_relative_rms"], flush=True)
    return state,mapping,info,kept.cpu(),columns.cpu(),fit.cpu(),support.nonzero().flatten().cpu(),torch.tensor([0]),torch.empty(0,dtype=torch.long)


def native(device):
    with patch.multiple(prior,REPORT=REPORT,WORK=WORK,ARM=ARM):
        return prior.native(device)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","construct"))
    action=parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan,training=freeze()
    lock=REPORT/"plan.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("The one softmax-aware fixed rule changed")
    if not lock.exists():
        save(lock,plan)
    if action=="construct":
        if (REPORT/"construction.json").exists():
            raise ValueError("A completed single candidate must never be reselected")
        with patch.multiple(prior,REPORT=REPORT,WORK=WORK,ARM=ARM,DEVICE=DEVICE,
                            survey=lambda _ : fisher_survey(plan,training)):
            prior.construct(plan)
