"""Quantify how much the selected OLMo exchanges differ from independent-plane ranking."""

import argparse

import numpy as np
import torch
from transformers import AutoConfig

import eval_olmo_paired_parent_crossplane as exchange
import eval_olmo_paired_parent_rope_exchange as parent
import eval_olmo_vocab_paired_parent as source
from drydistill.eval_run import save
from drydistill.fusion_export import Weights
from query_layered_frontier import policy


@torch.inference_mode()
def audit():
    plan=exchange.freeze()
    selection=exchange.REPORT/"selection.json"
    observed=source.read(selection)
    source.verify(exchange.LOCK,observed["protocol_sha256"])
    masks=exchange.all_masks(source.read(source.OUT/"config.json"))
    teacher=Weights(source.TEACHER)
    cfg=AutoConfig.from_pretrained(source.TEACHER,local_files_only=True)
    phases=policy(cfg,exchange.LENGTHS[-1],"cpu")
    spin=torch.tensor([[0.,-1.],[1.,0.]],dtype=torch.float64)
    tables,rows={},[]
    for i,((frequency,scale),mask,kind) in enumerate(zip(phases,masks,cfg.layer_types,strict=True)):
        if kind not in tables:
            charts=[]
            for length in exchange.LENGTHS:
                d=torch.arange(length,dtype=torch.float64)
                phase=-d[:,None]*frequency.double()[None,:]/exchange.LENGTHS[-1]
                weights=(length-d)/(length*(length+1)/2)
                cosine,sine=phase.cos(),phase.sin()
                chart=[(weights@x)[None,:,None,None] for x in (cosine.square(),cosine*sine,sine.square())]
                charts.append(chart)
            tables[kind]=charts
        q,k=[parent.weighted_plane_gram(*pair) for pair in parent.weight_pairs(teacher,i,"cpu")]
        spun=spin@k
        energies=[]
        for cc,cs,ss in tables[kind]:
            rotated=cc*k+cs*(spun+spun.mT)+ss*(spun@spin.T)
            energies.append((q*rotated).sum((-1,-2))*(scale**4/128))
        keep=mask.view(2,32,2,64).all(0).all(1)
        miss=~mask.view(2,32,2,64).any(0).any(1)
        allowed=keep[:,:,None]&miss[:,None,:]
        both=torch.stack([v[:,None,:]-v[:,:,None] for v in energies])
        valid=allowed&(both>0).all(0)
        values,indices=both.amin(0).masked_fill(~valid,-torch.inf).flatten(1).max(1)
        for h in valid.flatten(1).any(1).nonzero().flatten().tolist():
            r,a=divmod(int(indices[h]),64)
            rows.append((float(values[h]),i,h,r,a))
    rows.sort(key=lambda r:(-r[0],*r[1:]))
    diag=rows[:exchange.CAP]
    ranked=observed["selected"]
    exact={(x["layer"],x["head"],x["drop"],x["restore"]) for x in ranked}
    matched={(i,h,r,a) for _,i,h,r,a in diag}
    head_selection={p[:2] for p in exact}
    head_control={p[:2] for p in matched}
    full=sum((np.subtract(x["score_before"],x["score_after"]) for x in ranked),start=np.zeros(2))
    isolated=-sum((np.asarray(x["diagonal_only_error_change"]) for x in ranked),start=np.zeros(2))
    output={
        "protocol_sha256":source.digest(exchange.LOCK),"selection_sha256":source.digest(selection),
        "method":"Read-only alternative isolated-plane score on the same initial geometry, one strictly "
                 "positive pair per head in both phase ensembles, at most the previously fixed count. "
                 "No new model and no selection based on quality.",
        "exact_swaps_in_common":len(exact & matched),"heads_in_common":len(head_selection & head_control),
        "compared_swap_counts":[len(exact),len(matched)],
        "chosen_full_squared_error_reduction":full.tolist(),"chosen_diagonal_component":isolated.tolist(),
        "chosen_cross_plane_component":(full-isolated).tolist(),
        "diagonal_control_heads_with_candidate":len(rows),"diagonal_ranking":[
            {"i":i,"h":h,"drop":r,"restore":a,"minimum_gain":v} for v,i,h,r,a in diag
        ],
    }
    save(exchange.REPORT/"diagonal_counterfactual.json",output)
    print({k:v for k,v in output.items() if k!="diagonal_ranking"},flush=True)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    audit()
