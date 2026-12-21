"""Recover a frozen shared-RMS FIT entity with contiguous safetensors arrays."""

import argparse
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch

import olmo7b_shared_rms_basis as study


@torch.inference_mode()
def recover(plan,evidence,device):
    model=study.shared.load_packed(plan["parent"],device)
    samples=study.capture(model,plan["calibration"])
    domains=study.old.DOMAINS
    counts={d:sum(r["domain"]==d for r in plan["calibration"]) for d in domains}
    weights=[.5/counts[r["domain"]] for r in plan["calibration"]]
    recovered={}
    for i in evidence["local_ranking"][:max(study.DOSES)]:
        basis,residual=study.fit_layer(model,i,samples[i],weights)
        check=study.local_risk(model,i,basis,samples[i])|{"joint_sample_covariance_residual":residual}
        if check!=evidence["local"][str(i)]:
            raise ValueError(f"Shape-only serialization recovery changed the frozen weights at layer {i}")
        work,side=basis
        recovered[i]=(work.cpu().contiguous(),
                      {k:(d.cpu().contiguous(),m.cpu().contiguous()) for k,(d,m) in side.items()})
    return recovered


def publish(plan,evidence,bank,device,count,primary):
    report=study.REPORT if primary else study.REPORT/f"dose_{count}_research"
    output=study.OUT if primary else study.OUT.with_name(study.OUT.name+f"_dose{count}_research")
    report.mkdir(parents=True,exist_ok=True)
    partial=output.with_name(output.name+".partial")
    if partial.exists():
        partial.rename(output.with_name(output.name+".failed_noncontiguous"))
    depths=evidence["local_ranking"][:count]
    params={i:bank[i] for i in depths}
    review=evidence|{"winner":count,"written_depths":depths,"admitted":False}
    with patch.multiple(study,REPORT=report,OUT=output):
        if (report/"physical_audit.json").exists():
            audit=study.read(report/"physical_audit.json")
        else:
            audit=study.export(plan,params)
        if study.qualify(plan,review,params,audit,device):
            raise ValueError("A closed research comparison cannot enter independent evaluation")
    study.save(report/"outcome.json",{"native_fit_pass":False,"archive_pass":False,"independent_opened":False,
                                     "original_opened":False,"eligible_for_original":False,
                                     "physical_parameters":audit["physical_parameters"],"fit_dose":count,
                                     "serialization_recovery_sha256":study.digest(Path(__file__))})
    print("Cold physical shared RMS",count,audit,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",type=int,choices=(4,5),default=4)
    args=parser.parse_args()
    plan=study.freeze()
    evidence=study.read(study.REPORT/"fit_selection.json")
    if evidence["admitted"] or evidence["protocol_sha256"]!=study.digest(study.REPORT/"protocol.json"):
        raise ValueError("This recovery is restricted to the predeclared, rejected FIT comparisons")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    with (study.old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        weights=recover(plan,evidence,device)
        gc.collect()
        torch.cuda.empty_cache()
        publish(plan,evidence,weights,device,evidence["winner"],True)
        if evidence["winner"]!=max(study.DOSES):
            publish(plan,evidence,weights,device,max(study.DOSES),False)


if __name__=="__main__":
    main()
