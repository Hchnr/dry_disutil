"""Fixed equal-budget factorial for the two static-to-sequential K-bundle swaps."""

from collections import defaultdict
from pathlib import Path

import torch

import score_qwen15b_attention_only_bundle35 as ex
from drydistill.eval_data import sha256
from drydistill.eval_run import save


R = ex.REPORT/"two_swap_diagnostic"
read = ex.read


def unpack(spec):
    return {(int(i),*bits) for i,rows in spec.items() for bits in rows}


def average(rows):
    valid=[r for r in rows if r["target_id"] is not None]
    return {"mean_ref_NLL_gap":sum(x["nll"]-x["reference_nll"] for x in valid)/len(valid),
            "mean_KL":sum(x["kl_reference_to_candidate_nats"] for x in valid)/len(valid)}


def run():
    plan=read(ex.REPORT/"plan.json")
    result=read(ex.REPORT/"static_rank_transfer.json")
    chosen=read(ex.REPORT/"fit_schedule.json")
    static=unpack(result["static_allocation"]); selected=unpack(chosen["frozen_real_allocation"])
    same=static&selected
    a,b=sorted(static-selected),sorted(selected-static)
    if len(same)!=33 or len(a)!=2 or len(b)!=2:
        raise ValueError("Expected the exact two recorded equal-budget swaps")
    R.mkdir(exist_ok=True)
    refs=(Path(__file__),Path(ex.__file__),Path(ex.prior.__file__),ex.REPORT/"plan.json",ex.REPORT/"fit_schedule.json",
          ex.REPORT/"static_rank_transfer.json")
    rules={"source_sha256":{str(x):sha256(x) for x in refs},"static_only":a,"sequential_only":b,
           "scope":"Only already observed old and new English/C4 texts. Hold 33 common key bundles fixed, "
                   "replace each old bundle by corresponding lexicographic new bundle independently. Balance parameter "
                   "count, FFN, original Q/K BF16 shape and all other tensors, reuse original reference. Mechanism only, "
                   "no fit, scoring new text, model promotion or choosing a successor."}
    lock=R/"protocol.json"
    if lock.exists() and read(lock)!=rules:
        raise ValueError("Exact two-swap diagnostic changed")
    if not lock.exists():
        save(lock,rules)
    h=ex.OLD.value_loader.load_qwen_rank128_compact_value(plan["start"]["path"],ex.DEV,ex.SOURCE.STATE)
    qk={i:(x.self_attn.q_proj,x.self_attn.k_proj) for i,x in enumerate(h.model.layers)}
    ref=ex.OLD.EXCHANGE.QUALIFIED.native(ex.DEV)
    _,ori,_,_=ex.OLD.previous.DEPTH.prior.calibration.inputs()
    fixed={"original_probe":{(d,j+1):v for d,g in ori.items() if d in ("web","en") for j,v in enumerate(g["probe"])},
           "fresh_blind":{k:v for k,v in ex.VALUES.sequence_inputs(plan["data"]["blind_probe"]).items() if k[0] in ("web","en")}}
    strengths=(("00_static",(a[0],a[1])),("10_layer12",(b[0],a[1])),
               ("01_layer14",(a[0],b[1])),("11_joint",(b[0],b[1])))
    output={}
    for panel,seq in fixed.items():
        baseline=ex.READOUT.run_reference(ref,seq,ex.DEV)
        raws={}; stats={}
        for role,changed in strengths:
            physical=defaultdict(list)
            for i,k,z in sorted(same|set(changed)):
                physical[i].append((k,z))
            for i in range(1,28):
                ex.prior.set_layer(h,qk,i,physical[i],True)
            if sum(p.numel() for p in h.parameters())!=plan["parameters"]:
                raise ValueError("An equal-budget factorial counterfactual changed count")
            raw=ex.READOUT.measure(h,role,ex.DEV,seq,baseline)
            raws[role]=raw
            stats[role]={d:average([x for x in raw if x["domain"]==d]) for d in ("en","web")}
        rawout=R/f"{panel}_per_position.csv"
        ex.SOURCE.DEPTH.prior.csv_save(rawout,[r for rows in raws.values() for r in rows])
        for tag,arm in (("00_static","same_budget_QK35_static"),("11_joint","QK35_all_attention")):
            for d,v in stats[tag].items():
                old=result["native_probes"][panel]["native_probe_each_domain"][d][arm]
                if abs(v["mean_ref_NLL_gap"]-old["delta_nll_vs_qualified"])>1e-12 or abs(v["mean_KL"]-old["anchor_softmax_kl_mean"])>1e-12:
                    raise ValueError(f"Replayed {panel} {d} {arm} endpoint changed")
        factorial={}
        for d in ("en","web"):
            outcomes=[stats[a][d] for a,_ in strengths]
            factorial[d]={k:[v[1]-v[0],v[2]-v[0],v[3]-v[2]-v[1]+v[0]]
                          for k in outcomes[0] for v in [[z[k] for z in outcomes]]}
        output[panel]={"raw_sha256":sha256(rawout),"endpoints_exact_reproduce":True,"values":stats,
                       "increments_10_minus_00_01_minus_00_interaction":factorial}
        print(panel,stats,factorial,flush=True)
    save(R/"summary.json",{"original_qualification_unchanged":False,"native_panels":output,"protocol_sha256":sha256(lock)})


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
