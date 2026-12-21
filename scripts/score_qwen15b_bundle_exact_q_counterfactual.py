"""Replay existing full probes with shape-preserving Q on the same exact weights."""

from collections import defaultdict
import csv
from pathlib import Path

import torch

import audit_qwen15b_qk_bundle_query_arithmetic as arithmetic
import score_qwen15b_bundled_rope_ffn_exchange as previous
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = previous.REPORT / "query_arithmetic_heldout"
READOUT, VALUES, DEVICE = previous.READOUT,previous.VALUES,previous.DEVICE
read = previous.read
LABEL = "same_weights_temporary_full_Q"


def mean(values):
    return sum(values)/len(values)


def freeze():
    plan = read(previous.REPORT/"plan.json")
    archive = read(previous.REPORT/"static_rank_transfer.json")
    _, original, _, _ = previous.SOURCE.DEPTH.prior.calibration.inputs()
    panels = {"fresh_blind": VALUES.sequence_inputs(plan["data"]["blind_probe"]),
              "original_probe": {(d,j+1):v for d,r in original.items() for j,v in enumerate(r["probe"])}}
    files = (Path(__file__),Path(previous.__file__),Path(arithmetic.__file__),previous.REPORT/"construction.json",
             previous.REPORT/"generation_probe.json",previous.REPORT/"plan.json",previous.REPORT/"static_rank_transfer.json",
             arithmetic.REPORT/"summary.json",*(previous.REPORT/f"{p}_per_position.csv" for p in panels))
    lock = REPORT/"plan.json"
    fact = {"source_sha256":{str(f):sha256(f) for f in files},"physical_parameter_count":plan["parameters"],
            "new_texts":0,"old_confirmatory_status":"Both cohorts previously scored; audit only, no promotion.",
            "intervention":"Use identical committed Q/K/FFN checkpoint. For each of 12 altered layers, pad the Q "
                           "projection weight rows by zero transiently and retain the original 1536x1536 BF16 GEMM. "
                           "Original Q bias slots, all compact K and FFN, RoPE, weights, reference, exact old prompt "
                           "IDs and full causal scoring procedure are unchanged. Larger transient Q storage only.",
            "strict":"Do not change original gate. A score on these already observed samples only establishes the arithmetic contribution."}
    for panel in panels:
        if fact["source_sha256"][str(previous.REPORT/f"{panel}_per_position.csv")]!=archive["native_probes"][panel]["raw_sha256"]:
            raise ValueError("The exact old comparison rows changed")
    if lock.exists() and read(lock)!=fact:
        raise ValueError("The exact shape arithmetic retrospective protocol changed")
    if not lock.exists():
        save(lock,fact)
    return plan,panels,archive


def run(plan,panels,archive):
    REPORT.mkdir(exist_ok=True)
    net = previous.native(DEVICE)
    changed = read(previous.REPORT/"fit_schedule.json")["12_KV_shared_bundles"]
    for i in changed:
        a = net.model.layers[int(i)].self_attn
        a.q_proj = arithmetic.DenseShapeQuery(a.q_proj)
    if sum(p.numel() for p in net.parameters())!=plan["parameters"]:
        raise ValueError("Arithmetic intervention changed physical parameter count")
    teacher = previous.EXCHANGE.QUALIFIED.native(DEVICE)
    scores={}
    for panel, seq in panels.items():
        ref = READOUT.run_reference(teacher,seq,DEVICE)
        raw = READOUT.measure(net,LABEL,DEVICE,seq,ref)
        out = REPORT/f"{panel}_per_position.csv"
        previous.SOURCE.DEPTH.prior.csv_save(out,raw)
        stats = VALUES.by_domain(seq,{LABEL:raw})
        with (previous.REPORT/f"{panel}_per_position.csv").open() as fp:
            earlier = {(r["domain"],int(r["probe_document_one_indexed"]),int(r["input_position_zero_indexed"])):r
                       for r in csv.DictReader(fp) if r["model"]=="QK_bundle_and_FFN104"}
        by_doc = defaultdict(list)
        for row in raw:
            key = tuple(row[k] for k in ("domain","probe_document_one_indexed","input_position_zero_indexed"))
            old = earlier[key]
            if row["target_id"] is None:
                continue
            if (row["input_id"]!=int(old["input_id"]) or row["target_id"]!=int(old["target_id"])
                    or row["reference_nll"]!=float(old["reference_nll"])):
                raise ValueError("Same-checkpoint arithmetic pair changed reference or input IDs")
            by_doc[key[:2]].append((row["kl_reference_to_candidate_nats"]-float(old["kl_reference_to_candidate_nats"]),
                                   row["nll"]-float(old["nll"])))
        grouped = {d:{str(j):[mean([a for a,_ in v]),mean([b for _,b in v])] for (k,j),v in by_doc.items() if d==k}
                   for d in stats}
        orig = archive["native_probes"][panel]["native_probe_each_domain"]
        paired = {d:{"compact_path_previous_KL":orig[d]["QK_bundle_and_FFN104"]["anchor_softmax_kl_mean"],
                     "restore_original_Q_GEMM_KL":stats[d][LABEL]["anchor_softmax_kl_mean"],
                     "paired_differences_per_doc_KL_and_NLL":grouped[d]} for d in stats}
        gate = VALUES.verdict({d:{"constrained":s[LABEL]} for d,s in stats.items()})
        scores[panel] = {"raw_sha256":sha256(out),"same_reference_per_position_exact":True,
                         "admission_diagnostic_only":gate,"metrics_per_domain":stats,"paired":paired}
        print("Counterfactual transient original Q shape",panel,"C4",paired["web"],"gates",gate,flush=True)
    save(REPORT/"summary.json",{"source_plan_sha256":sha256(REPORT/"plan.json"),"physical_weights_unchanged":True,
         "raw_results":scores,"unchanged_primary_promotion":False})


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    run(*freeze())
