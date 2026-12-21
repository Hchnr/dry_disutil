"""Test a zero-text equal-budget FFN restoration paid for by shared vocabulary rows."""

import argparse
import fcntl
import json
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open
import torch

import score_qwen15b_ffn_matched_merges as qualified
from scripts.eval_qwen05_smollm2_tokenizer_mapping import payload
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = qualified.REPORT.with_name("qwen15b_ffn224_vocab_alias_672")
GPU, DEVICE, ROWS, WIDTH = 1,"cuda:1",672,1536
FIRST_SOURCE_ID, FIRST_PROTECTED_ID, DICTIONARY = 8192,65536,256
BATCH, TOP = 256,8
SAFE_RMS = .15
read = qualified.read


def freeze():
    current = read(qualified.REPORT/"construction.json")
    failed = qualified.REPORT.with_name("qwen15b_rank128_ffn224_readout_qp")/"unconstrained_follow_up"
    previous = read(failed/"construction.json")
    if current["parameters"]-previous["parameters"]!=ROWS*WIDTH:
        raise ValueError("Exact FFN-to-vocabulary allocation budget changed")
    refs = (Path(__file__),qualified.REPORT/"construction.json",qualified.REPORT/"qualification_receipt.json",
            failed/"construction.json",Path(__file__).with_name("eval_qwen05_smollm2_tokenizer_mapping.py"),RECEIPT)
    plan = {"source_sha256":{str(f):sha256(f) for f in refs},"source":current,"prior_same_budget":previous,
            "exact_budget":{"retained_logical_rows":151936,"extra_paid_exact_rows":ROWS,"width":WIDTH,
                            "physical_parameters":previous["parameters"],"full_FFN_restore_from_prior":ROWS*WIDTH},
            "mapping_scope":"Only unique exact ordinary ASCII byte surfaces, at or above logical ID 65536, can pay. "
                            "Protect all non-ASCII material, specials, previous exact vocabulary aliases, and every used "
                            "legacy parent. Kept prototypes are distinct lexical ASCII exact rows. No held-out text or data.",
            "geometry":"Find eight nearest prototypes under joint equal-normalized first-block Q/K/V and final RMS gain "
                       "weighted mean square displacements. Sort candidate directed alias edges by actual FP64-verified "
                       "relative joint row error, and choose 672 directed aliases greedily with no outgoing edge from "
                       "selected prototypes. Independently compute the best fixed-state logit-only near neighbor with all "
                       "ASCII or all exact prototypes as a corresponding optimistic feasibility control. Certify an "
                       "output-only same-hidden NLL cap if twice sqrt(hidden width) times the gained row difference norm "
                       "is bounded by log(1.0025). This is a sufficient output condition, not an end-to-end guarantee.",
            "pre_scoring_viability":"Any real zero-data export requires all selected per-row joint RMS to be at most "
                                    "15% of original row norm. Otherwise this name is a negative fixed-budget static scout. "
                                    "Do not start an evaluation-guided rule change under this registration."}
    path = REPORT/"plan.json"
    REPORT.mkdir(exist_ok=True)
    if path.exists() and read(path)!=plan:
        raise ValueError("Fixed zero-text alias-readiness protocol changed")
    if not path.exists():
        save(path,plan)
    return read(path)


def source_inventory(plan):
    src = Path(plan["source"]["path"])
    for file,digest in plan["source"]["files"].items():
        if sha256(src/file)!=digest:
            raise ValueError("Verified compact parent weight fingerprint changed")
    if sha256(STATE)!=read(RECEIPT)["state_sha256"]:
        raise ValueError("Original decoded exact-parent map changed")
    tok = read(src/"tokenizer.json")
    mapping = read(src/"mapping.json")
    logical = np.array(mapping["tail_to_prototype"],dtype=int)
    size = mapping["physical_size"]
    counts = np.bincount(logical[logical<size],minlength=size)
    representatives = np.full(size,len(logical),dtype=int)
    np.minimum.at(representatives,logical[logical<size],np.flatnonzero(logical<size))
    specials = {x["id"] for x in tok["added_tokens"]}
    byte_vocab = {i:payload(s) for s,i in tok["model"]["vocab"].items()}
    plausible = re.compile(rb"[\x20-\x7E]{2,}")
    ascii = {i for i,r in byte_vocab.items() if plausible.fullmatch(r) and i not in specials}
    with safe_open(STATE,framework="pt") as file:
        index = file.get_tensor("indices")[:,-1]
        fathers = set((index[index>=DICTIONARY]-DICTIONARY).long().tolist())
    allowed = [r for r,t in enumerate(representatives) if counts[r]==1 and r not in fathers
               and t>=FIRST_PROTECTED_ID and t in ascii]
    prototypes = [r for r,t in enumerate(representatives) if t in ascii]
    upper = [r for r,t in enumerate(representatives) if t<FIRST_SOURCE_ID]
    with safe_open(src/"model.safetensors",framework="pt",device=DEVICE) as file:
        weights = file.get_tensor("model.embed_tokens.weight").float()
        out = file.get_tensor("model.norm.weight").float()
        gain = file.get_tensor("model.layers.0.input_layernorm.weight").float()
        terms = []
        for name in ("q_proj","k_proj","v_proj"):
            w = file.get_tensor(f"model.layers.0.self_attn.{name}.weight").float()*gain
            a = w.square().sum(0)
            terms.append(a/a.mean())
        input_scale = torch.stack(terms).mean(0)
    if len(allowed)<ROWS or weights.shape!=(size,WIDTH):
        raise ValueError("Exact row inventory cannot supply the planned allocation")
    return weights,out,input_scale,allowed,prototypes,upper,representatives


@torch.inference_mode()
def nearest(w, weighted, sources, targets, how_many):
    q = torch.as_tensor(sources,device=DEVICE)
    key = torch.as_tensor(targets,device=DEVICE)
    table = (w[key]*weighted).contiguous()
    norm = table.square().sum(1)
    winners, errors = [],[]
    for a in q.split(BATCH):
        u = w[a]*weighted
        dist = u.square().sum(1,keepdim=True)+norm-2*(u@table.T)
        dist.masked_fill_(a[:,None]==key[None],torch.inf)
        closest = torch.topk(dist,how_many,largest=False,sorted=True).indices
        selected = key[closest]
        # Direct double subtraction removes cancellation from near-identical BF16 rows.
        different = (w[a,None].double()-w[selected].double())*weighted.double()
        actual = different.square().sum(-1)
        order = actual.argsort(dim=1,stable=True)
        winners.append(selected.gather(1,order).cpu())
        errors.append(actual.gather(1,order).sqrt().cpu())
    return torch.cat(winners),torch.cat(errors)


@torch.inference_mode()
def survey(plan):
    w,gain,local,candidates,destinations,early,reps = source_inventory(plan)
    scaled = (.5*local+.5*gain.square()/gain.square().mean()).sqrt()
    ids,error = nearest(w,scaled,candidates,destinations,TOP)
    size = (w[candidates]*scaled).double().norm(dim=1).cpu()
    relative = error/size[:,None].clamp_min(1e-20)
    # The order is independent of any deployment texts or previously observed logits.
    per_source = {int(q):[int(i) for i in row] for q,row in zip(candidates,ids.tolist(),strict=True)}
    options = sorted((float(relative[j,k]),int(q),int(i)) for j,q in enumerate(candidates) for k,i in enumerate(per_source[q]))
    paid,prototypes,chosen = set(),set(),[]
    for risk,source,target in options:
        if source in paid or source in prototypes or target in paid:
            continue
        paid.add(source)
        prototypes.add(target)
        chosen.append({"removed_physical_row":source,"kept_physical_row":target,"removed_logical_id":int(reps[source]),
                       "kept_logical_id":int(reps[target]),"joint_relative_rms":risk})
        if len(chosen)==ROWS:
            break
    if len(chosen)!=ROWS:
        raise ValueError("The frozen directed-alias quota cannot be satisfied")
    _, best_output = nearest(w,gain,candidates,range(len(w)),TOP)
    upper = best_output[:,0]*WIDTH**.5
    bound = float(np.log(1.0025)/2)
    saved = 2*ROWS*WIDTH
    raw = {"plan_sha256":sha256(REPORT/"plan.json"),"eligible_high_id_ASCII_nonparent_rows":len(candidates),
           "available_ASCII_prototype_rows":len(destinations),"optimistic_any_exact_output_prototypes":len(w),
           "protected_early_distinct_rows":len(early),"row_budget":ROWS,"tensor_parameter_delta":ROWS*WIDTH,
           "exact_tensor_bytes_delta_before_integer_maps":saved,"plan_to_restore_FFN_params":ROWS*WIDTH,
           "joint_relative_rms_quantiles":np.quantile([r["joint_relative_rms"] for r in chosen],[0,.25,.5,.75,.9,.99,1]).tolist(),
           "single_best_any_exact_logit_uniform_bound_quantiles":np.quantile(upper.numpy(),[0,.01,.05,.25,.5,.95,1]).tolist(),
           "candidate_fixed_hidden_cap_logit_nats":bound,"optimistic_count_passing_output_only_cap":int((upper<=bound).sum()),
           "eligible_count_with_any_joint_rms_at_most_15pct":int((relative[:,0]<=SAFE_RMS).sum()),
           "selected_end_to_end_candidate_allowed":all(r["joint_relative_rms"]<=SAFE_RMS for r in chosen),
           "chosen_pairs":chosen}
    save(REPORT/"static_geometry.json",raw)
    print("Fixed ASCII alias geometry",{k:v for k,v in raw.items() if k!="chosen_pairs"},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","survey"))
    action = p.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    plan = freeze()
    if action=="survey":
        with Path(f"/tmp/dry_disutil_20261218/cuda{GPU}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(GPU)
            survey(plan)
