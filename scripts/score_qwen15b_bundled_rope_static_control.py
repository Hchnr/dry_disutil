"""Same-budget static bundle allocation on the already pinned prospective split."""

from collections import defaultdict
from pathlib import Path

import torch

import score_qwen15b_bundled_rope_majority_exchange as experiment
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = experiment.REPORT/"static_allocation_control"
LABEL = "QK30_FFN20_static_local"
read = experiment.read


def freeze():
    p=REPORT/"plan.json"
    src=experiment.REPORT/"plan.json"
    fixed={"main_plan_sha256":sha256(src),"source_sha256":{str(p):sha256(p) for p in
           (Path(__file__),Path(experiment.__file__),Path(experiment.old.__file__))},
           "method":"Use exact same 20 FFN, original-shape temporary BF16 Q and K, and original local six-head "
                    "causal response scores as the main trial. Deterministically take first 30 unique bundles in "
                    "the frozen local risk order with at most two per layer. No joint ranking, no new timing or tuning. "
                    "Apply the same fixed physical parameter total and the identically paired locked panels."}
    REPORT.mkdir(exist_ok=True)
    if p.exists() and read(p)!=fixed:
        raise ValueError("Standalone static-control protocol changed")
    if not p.exists():
        save(p,fixed)
    return read(src)


def run(plan):
    fit=read(experiment.REPORT/"fit_schedule.json")
    reference=experiment.old.EXCHANGE.QUALIFIED.native(experiment.DEV)
    net=experiment.old.value_loader.load_qwen_rank128_compact_value(plan["start"]["path"],experiment.DEV,experiment.SOURCE.STATE)
    experiment.restore_main_ffn(net,plan)
    weights={i:(a.self_attn.q_proj,a.self_attn.k_proj) for i,a in enumerate(net.model.layers)}
    chosen=defaultdict(list)
    for row in fit["local_risk"]:
        layer=row["layer"]-1
        if len(chosen[layer])<experiment.MAX_LAYER:
            chosen[layer].append((row["kv_group"],row["plane"]))
        if sum(map(len,chosen.values()))==experiment.BUNDLES:
            break
    for i,seq in chosen.items():
        if seq:
            experiment.set_layer(net,weights,i,seq,True)
    if sum(p.numel() for p in net.parameters())!=plan["parameters"]:
        raise ValueError("Physical static-adjacent control has different persisted tensor element count")
    _,original,_,_=experiment.old.previous.DEPTH.prior.calibration.inputs()
    original_seq={(d,j+1):r for d,g in original.items() for j,r in enumerate(g["probe"])}
    summary={}
    for label,seqs in (("fresh_blind",experiment.VALUES.sequence_inputs(plan["data"]["blind_probe"])),
                       ("original_probe",original_seq)):
        anchor=experiment.READOUT.run_reference(reference,seqs,experiment.DEV)
        raw=experiment.READOUT.measure(net,LABEL,experiment.DEV,seqs,anchor)
        del anchor
        path=REPORT/f"{label}_per_position.csv"
        experiment.SOURCE.DEPTH.prior.csv_save(path,raw)
        stats=experiment.VALUES.by_domain(seqs,{LABEL:raw})
        gate=experiment.VALUES.verdict({d:{"constrained":v[LABEL]} for d,v in stats.items()})
        summary[label]={"native_scores":stats,"decision":gate,"raw_sha256":sha256(path)}
        print(label,gate,flush=True)
    main={int(i):{tuple(b) for b in v} for i,v in fit["exact_selected_KV_planes"].items()}
    flips=sum(len(set(chosen.get(i,[])) ^ main.get(i,set())) for i in set(chosen)|set(main))//2
    save(REPORT/"summary.json",{"physical_parameters":plan["parameters"],"paired_assessments":summary,
         "assigned_K_axis_bundles_zero_based":chosen,"changed_bundles_vs_joint":flips})


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run"))
    args=p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    rules=freeze()
    if args.action=="run":
        run(rules)
