"""Bound a wider rank-128 vocabulary payment before attempting a physical export."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

import audit_qwen15b_ffn_vocab_alias_exchange as alias
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = alias.REPORT / "optimistic_span"
read = alias.read


def freeze():
    tested = read(alias.REPORT/"static_geometry.json")
    baseline = read(alias.REPORT/"plan.json")
    inc = baseline["exact_budget"]["full_FFN_restore_from_prior"]
    if tested["selected_end_to_end_candidate_allowed"] or tested["plan_sha256"]!=sha256(alias.REPORT/"plan.json"):
        raise ValueError("Expected the finalized infeasible pure-alias stage")
    refs = (Path(__file__),Path(alias.__file__),alias.REPORT/"plan.json",alias.REPORT/"static_geometry.json",alias.RECEIPT)
    result = {"source_sha256":{str(f):sha256(f) for f in refs},"source":baseline["source"],
              "required_parameter_reallocation":inc,"existing_rank":128,"existing_dictionary_directions":256,
              "required_demotions_without_new_BF16_bank_data":(inc+1408-1)//1408,
              "required_demotions_with_persisted_original_256_directions":(inc+256*1536+1408-1)//1408,
              "scope":"No text or older evaluation is read. Broader optimistic gained-output projection to all existing "
                      "128+256 directions using arbitrary unrounded dense coefficients. For a separate even looser bound "
                      "allow any one other exact row in addition, with arbitrary real gain, use its gained residual "
                      "after dense projection to the shared span. Neither oversized fit is an actual model or allowed budget. "
                      "Compare the best possible fixed-hidden output error under these specific broad parameter families."}
    REPORT.mkdir(exist_ok=True)
    path = REPORT/"plan.json"
    if path.exists() and read(path)!=result:
        raise ValueError("Fixed lofted span proof changed")
    if not path.exists():
        save(path,result)
    return result


@torch.inference_mode()
def audit(plan):
    w,gain,_,candidate,_,_,_ = alias.source_inventory(plan)
    with safe_open(Path(plan["source"]["path"])/"vocabulary.safetensors",framework="pt",device=alias.DEVICE) as fp:
        basis = fp.get_tensor("basis")
    with safe_open(alias.STATE,framework="pt",device=alias.DEVICE) as fp:
        bank = fp.get_tensor("directions")
    full = torch.cat((basis,bank)).double()*gain.double()
    left,spectrum,vec = torch.linalg.svd(full.T,full_matrices=False)
    rank = int((spectrum>spectrum[0]*1e-10).sum())
    basis = left[:,:rank].contiguous()
    previous = w*gain
    residual = []
    for part in previous.split(2048):
        a = part.double()
        residual.append((a-(a@basis)@basis.T).float())
    remains = torch.cat(residual)
    del residual
    norms = remains.norm(dim=1)
    direction_bank = remains/norms[:,None].clamp_min(1e-12)
    q = torch.tensor(candidate,device=alias.DEVICE)
    best = []
    for ids in q.split(alias.BATCH):
        direction = direction_bank[ids]
        value = (direction@direction_bank.T).abs()
        value.scatter_(1,ids[:,None],-torch.inf)
        proposals = value.topk(alias.TOP,dim=1).indices
        dst = previous[proposals].double()
        origin = previous[ids].double()
        src_resid = origin-(origin@basis)@basis.T
        dst_resid = dst-(dst@basis)@basis.T
        dot = (src_resid[:,None]*dst_resid).sum(-1)
        coef = dot/dst_resid.square().sum(-1).clamp_min(1e-20)
        actual = (src_resid[:,None]-coef[:,:,None]*dst_resid).norm(dim=-1)
        best.append(actual.amin(dim=1).cpu())
    with_parent = torch.cat(best).numpy()
    span = norms[q].cpu().numpy()
    denom = previous[q].norm(dim=1).cpu().numpy()
    bound = np.log(1.0025)/2
    def describe(values):
        absolute = values*np.sqrt(alias.WIDTH)
        orders = np.sort(values/np.maximum(denom,1e-20))
        return {"relative_gained_residual_quantiles":np.quantile(orders,[0,.01,.05,.25,.5,.95,1]).tolist(),
                "best_734_relative_gained_residual_upper":float(orders[733]),
                "best_1013_relative_gained_residual_upper":float(orders[1012]),
                "min_fixed_hidden_logit_bound_nats":float(absolute.min()),
                "count_with_output_only_uniform_0p25pct_certificate":int((absolute<=bound).sum())}
    result = {"plan_sha256":sha256(REPORT/"plan.json"),"tested_source_rows":len(candidate),"rank_from_existing_factors":rank,
              "number_exact_rows_in_optimistic_parent_bank":len(w)-1,"reference_softmax_half_margin_nats":float(bound),
              "full_dense_existing_span":describe(span),"full_dense_existing_span_plus_one_optimized_existing_parent":describe(with_parent)}
    save(REPORT/"bounds.json",result)
    print("Optimistic gained-output capacity bounds",result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","audit"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    p = freeze()
    if action=="audit":
        with Path(f"/tmp/dry_disutil_20261218/cuda{alias.GPU}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(alias.GPU)
            audit(p)
