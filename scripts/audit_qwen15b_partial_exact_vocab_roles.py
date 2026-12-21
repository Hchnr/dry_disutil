"""Held-out diagnostic: isolate input effects from head effects without new weights."""

import csv
from pathlib import Path

import torch

import score_qwen15b_partial_exact_vocab_rows as experiment
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT=experiment.REPORT/"input_output_causal_diagnostic"
read=experiment.read
DEV=experiment.DEV
S=experiment.SOURCE
READOUT=experiment.READOUT


def run():
    plan=read(experiment.REPORT/"plan.json")
    coverage=read(experiment.REPORT/"static_rank_transfer.json")
    selected={k for r in read(experiment.REPORT/"fit_schedule.json")["geometry_and_actual_FIT_posterior"]["selected"] for k in r["logical_ids"]}
    paths=(Path(__file__),Path(experiment.__file__),experiment.REPORT/"plan.json",experiment.REPORT/"construction.json",
           experiment.REPORT/"static_rank_transfer.json",experiment.REPORT/"fresh_blind_per_position.csv",experiment.REPORT/"original_probe_per_position.csv")
    REPORT.mkdir(exist_ok=True)
    lock=REPORT/"protocol.json"
    rule={"source_sha256":{str(f):sha256(f) for f in paths},"scope":"Only already observed C4 and English windows. "
          "Keep all body parameters identical. Share the two real loaded checkpoint's input and head modules only for "
          "transient causal arms: parent both, cropped both, cropped input plus original head, or original input plus "
          "cropped head. No new weights, selection, promotion, or one-sided deployed parameter comparison.",
          "report":"Same old 3.109-reference losses but subtract parent same-document values, plus positions before "
                   "any observed input crop and after an observed crop. Original endpoint token and score identity required."}
    if lock.exists() and read(lock)!=rule:raise ValueError("Fixed retrospective diagnostic changed")
    if not lock.exists():save(lock,rule)
    fresh={k:v for k,v in experiment.VALUES.sequence_inputs(plan["data"]["blind_probe"]).items() if k[0] in ("web","en")}
    _,original,_,_=experiment.OLD.previous.DEPTH.prior.calibration.inputs()
    old={(d,j+1):r for d,b in original.items() if d in ("web","en") for j,r in enumerate(b["probe"])}
    parent=experiment.load_qwen_rank128_compact_value(plan["start"]["path"],DEV,S.STATE)
    subset=experiment.native(DEV)
    reference=experiment.OLD.EXCHANGE.QUALIFIED.native(DEV)
    P=(parent.get_input_embeddings(),parent.get_output_embeddings())
    V=(subset.get_input_embeddings(),subset.get_output_embeddings())
    masks={"qualified_3p1762":(P[0],P[1]),"partial_vocab_shared":(V[0],V[1]),
           "input_only_selected_columns":(V[0],P[1]),"head_only_selected_columns":(P[0],V[1])}
    result={}
    for tag,samples in (("fresh_blind",fresh),("original_probe",old)):
        base=READOUT.run_reference(reference,samples,DEV)
        raws={}
        for name,(inp,head) in masks.items():
            subset.set_input_embeddings(inp);subset.set_output_embeddings(head)
            raws[name]=READOUT.measure(subset,name,DEV,samples,base)
        del base
        with (experiment.REPORT/f"{tag}_per_position.csv").open() as fp:
            oldraw={(r["model"],r["domain"],int(r["probe_document_one_indexed"]),int(r["input_position_zero_indexed"])):r
                    for r in csv.DictReader(fp) if r["model"] in ("qualified_3p1762","partial_vocab_shared") and r["domain"] in ("web","en")}
        for role in ("qualified_3p1762","partial_vocab_shared"):
            for r in raws[role]:
                k=(role,r["domain"],r["probe_document_one_indexed"],r["input_position_zero_indexed"])
                prev=oldraw[k]
                if r["input_id"]!=int(prev["input_id"]) or (r["target_id"] is not None and
                    (r["nll"]!=float(prev["nll"]) or r["kl_reference_to_candidate_nats"]!=float(prev["kl_reference_to_candidate_nats"]))):
                    raise ValueError(f"Native shared endpoint no longer reproduces scores for {k}")
        summary={}
        for d in ("web","en"):
            for name,records in raws.items():
                pair=list(zip(records,raws["qualified_3p1762"],strict=True))
                for group in ("all","before_any_crop","document_has_input_crop"):
                    keep=[]
                    for a,b in pair:
                        if a["domain"]!=d or a["target_id"] is None:continue
                        ids=samples[(d,a["probe_document_one_indexed"])]
                        pos=a["input_position_zero_indexed"]
                        if group=="before_any_crop" and any(x in selected for x in ids[:pos+1]):continue
                        if group=="document_has_input_crop" and all(x not in selected for x in ids):continue
                        assert (a["input_id"],a["target_id"],a["reference_nll"])==(b["input_id"],b["target_id"],b["reference_nll"])
                        keep.append((a,b))
                    if not keep:continue
                    summary[f"{d}/{group}/{name}"]={"targets":len(keep),
                         "mean_delta_KL_vs_parent":sum(a["kl_reference_to_candidate_nats"]-b["kl_reference_to_candidate_nats"] for a,b in keep)/len(keep),
                         "mean_delta_NLL_vs_parent":sum(a["nll"]-b["nll"] for a,b in keep)/len(keep)}
        f=REPORT/f"{tag}_per_position.csv"
        S.DEPTH.prior.csv_save(f,[r for a in raws.values() for r in a])
        result[tag]={"exact_original_endpoints":True,"groups":summary,"raw_sha256":sha256(f)}
        print("heldout role isolation",tag,[(k,v) for k,v in summary.items() if "/all/" in k],flush=True)
    save(REPORT/"summary.json",{"protocol_sha256":sha256(lock),"prior_promotion_decision_unchanged":True,"panels":result})


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
