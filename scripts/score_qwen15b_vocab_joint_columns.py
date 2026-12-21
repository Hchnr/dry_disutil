"""Verify actual matched-shape BF16 joint fitting and independent natural quality."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import export_qwen15b_vocab_joint_columns as trial
import score_qwen15b_vocab_low_columns as common
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from report_query_frontier import save as write_csv
from score_qwen15b_vocab_subspace import read

REPORT=trial.REPORT
OUT=REPORT/"fresh_capacity_screen"
DEVICE=trial.DEVICE
BASE=common.BASE
SALT="qwen15b-exact-joint-softmax9-independent-v1"
DIAGONAL=trial.diagonal.REPORT


def registration():
    refs=(Path(__file__),Path(trial.__file__),REPORT/"construction.json",REPORT/"plan.json",REPORT/"static_distribution.json",
          DIAGONAL/"fresh_capacity_screen/decision.json",DIAGONAL/"fresh_capacity_screen/protocol.json",
          trial.anchor.REPORT/"qualification_receipt.json")
    plan={"source_sha256":{str(p):sha256(p) for p in refs},"fixed_candidate":read(REPORT/"construction.json"),
          "same_parameter_diagonal_candidate":read(DIAGONAL/"construction.json"),
          "full_covariance_and_joint_fit":True,"same_protected_exact_rows":20127,
          "held_out_diagnostic":"Original registered PROBE windows, score actual rounded BF16 reconstruction with "
                 "the same nine omitted coordinates, protected rows, complete logits and true labels. "
                 "Neither this scoring nor natural evaluation affects the frozen training solution.",
          "fresh_gate":"New legacy tail exposed Russian and Chinese upper ≤+0.50%, ordinary Arabic and C4 ≤+0.25%, "
                 "against the real qualified 3.081% entity. Reserve completely new host/text and publication "
                 "rows. Unlock original strict 800 and general utility only through the same original gates."}
    OUT.mkdir(exist_ok=True)
    lock=OUT/"preregistered_joint_scope.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("The fresh joint vocabulary protocol changed")
    if not lock.exists():
        save(lock,plan)


@torch.inference_mode()
def install_control(model):
    plan=read(REPORT/"static_distribution.json")
    predictor=trial.WORK/"same_nine_euclidean_predictor.safetensors"
    if sha256(predictor)!=plan["comparison_predictor_sha256"]:
        raise ValueError("The frozen matched-shape Euclidean predictor changed")
    target=Path(read(REPORT/"construction.json")["path"])
    meta=load_file(target/"vocabulary.safetensors")
    incoming=model.get_input_embeddings()
    head=model.get_output_embeddings()
    old=incoming.weight
    if old is not head.weight:
        raise ValueError("The tied BF16 runtime table is not shared")
    keep=meta["kept_columns"].to(DEVICE).long()
    drop=meta["removed_columns"].to(DEVICE).long()
    fit=load_file(predictor)["euclidean_predictor"].to(DEVICE).float()
    # Same arithmetic, BF16 equation shape and per-chunk size as the physical reload.
    table=old.clone()
    for j,src in enumerate(old.split(4096)):
        values=(src.index_select(1,keep).float()@fit).bfloat16()
        table[j*4096:j*4096+len(src),drop]=values
    table[meta["protected_rows"].to(DEVICE).long()[:,None],drop[None,:]]=meta["protected_values"].to(DEVICE)
    incoming.weight=table
    head.weight=table


@torch.inference_mode()
def prove_probe():
    source=read(REPORT/"plan.json")
    _,raw,docs,counts=trial.anchor.base.prior.calibration.inputs()
    if docs!=source["training_documents"] or counts!=source["unique_training_input_tokens"]:
        raise ValueError("The same registered held-aside corpus must be used")
    eval_readout=trial.anchor.base.prior.readout
    seq={(name,i+1):ids for name,items in raw.items() for i,ids in enumerate(items["probe"])}
    qualified=trial.anchor.native(DEVICE)
    cache=eval_readout.run_reference(qualified,seq,DEVICE)
    del qualified
    gc.collect()
    model=trial.native(DEVICE)
    joint=eval_readout.measure(model,"joint_bf16_predictor",DEVICE,seq,cache)
    install_control(model)
    control=eval_readout.measure(model,"matched_euclidean_bf16_predictor",DEVICE,seq,cache)
    rows=[*joint,*control]
    dest=REPORT/"matched_predictor_probe.csv"
    write_csv(dest,rows)
    results={}
    for name in raw:
        a,b=(eval_readout.describe([r for r in v if r["domain"]==name]) for v in (joint,control))
        results[name]={"joint":a,"euclidean":b,
                       "joint_minus_euclidean_real_nll_nats":a["mean_nll"]-b["mean_nll"],
                       "joint_minus_euclidean_full_kl_nats":a["anchor_softmax_kl_mean"]-b["anchor_softmax_kl_mean"]}
    save(REPORT/"matched_predictor_probe.json",{"registration":counts,
         "scope":"Same axes, count, protected rows and BF16 arithmetic. Independent training PROBE only, no selection.",
         "mean_joint_minus_euclidean_real_nll_nats":sum(x["joint_minus_euclidean_real_nll_nats"] for x in results.values())/len(results),
         "raw_sha256":sha256(dest),"domains":results})
    print("Real BF16 same-axis predictor readout",[(k,v["joint_minus_euclidean_real_nll_nats"],
                                                   v["joint_minus_euclidean_full_kl_nats"]) for k,v in results.items()],flush=True)


def fresh(action):
    registration()
    link=REPORT/"static_rank_transfer.json"
    if not link.exists():
        link.symlink_to("static_distribution.json")
    with patch.multiple(common,experiment=trial,REPORT=REPORT,OUT=OUT,DEVICE=DEVICE,SALT=SALT,collect_rule=registration):
        common.screen(action)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("probe","freeze","run"))
    mode=p.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    prove_probe() if mode=="probe" else fresh(mode)
