"""Replay the frozen byte-prefix fit with an accurate full-vocabulary group sum."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import fit_qwen05_aligned_byte_prefix_readout as study
from scripts.ifeval_run import sha


def run(gpu):
    study.freeze()
    lock=study.ROOT/"runtime_group_reduction.json"
    study.seal(lock,{"plan_sha256":sha(study.LOCK),"source_sha256":sha(Path(__file__)),
        "first_run_exec":66831,"previous_state":"Stopped on the first fit-prefix batch at the original 7e-6 full-V "
        "logsumexp agreement assertion, with no calibration fit or held scoring",
        "change":"Accumulate native BF16 logits with FP64 group logsumexp. Same group membership, exact "
        "target, heldout, fit optimizer, model parameters, and original partition tolerance."})
    projected=[]
    original=study.group_partition
    def precise(logits,ordering,count):
        rows=logits.double().index_select(-1,ordering).T.contiguous()
        maxima=torch.segment_reduce(rows,"max",lengths=count)
        each=torch.repeat_interleave(maxima,count,dim=0,output_size=rows.shape[0])
        sums=torch.segment_reduce(torch.exp(rows-each),"sum",lengths=count)
        result=(sums.log()+maxima).T
        if len(projected)<2:
            reference=logits.float().logsumexp(-1)
            old=original(logits,ordering,count)
            projected.append({"logit_shape":list(logits.shape),
                "float32_group_vs_direct_max_abs":float((old.logsumexp(-1)-reference).abs().max()),
                "float64_group_vs_direct_fp32_max_abs":float((result.logsumexp(-1)-reference).abs().max())})
            if len(projected)==2:
                study.seal(study.ROOT/"partition_recovery_witness.json",
                           {"recovery_protocol_sha256":sha(lock),"batches":projected})
        return result
    with patch.object(study,"group_partition",precise):
        study.run(gpu)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--gpu",type=int,default=5)
    args=a.parse_args()
    torch.set_num_threads(6)
    run(args.gpu)
