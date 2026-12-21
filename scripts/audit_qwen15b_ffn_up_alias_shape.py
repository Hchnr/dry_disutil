"""Check whether up-GEMM shape, at the same packed weights, explains Qwen alias loss."""

import csv
from collections import defaultdict
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import score_qwen15b_ffn_up_alias as ex
import torch
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value

REPORT=ex.REPORT/"same_pack_shape_diagnostic"
READOUT,VALUES=ex.READOUT,ex.VALUES
DEVICE=ex.DEVICE


def shape_weight(module):
    w=module.up_proj.weight
    result=w.new_zeros((module.width,w.shape[1]))
    result[module.kept_rows]=w
    return result


def shape_forward(module):
    def run(state):
        up=F.linear(state,shape_weight(module))
        refs=module.kept_rows[module.parent_rows]
        alias=(up[...,refs].float()*module.up_coefficients.float()).sum(-1).to(up.dtype)
        up.index_copy_(-1,module.target_rows,alias)
        return module.down_proj(module.act_fn(module.gate_proj(state))*up)
    return run


def contract(plan,old):
    sources=(Path(__file__),Path(ex.__file__),ex.REPORT/"plan.json",ex.REPORT/"construction.json",
             ex.REPORT/"static_rank_transfer.json",ex.REPORT/"new_blind_per_position.csv",ex.REPORT/"original_probe_per_position.csv")
    data={"source_sha256":{str(p):sha256(p) for p in sources},
          "seen_new_domains":list(plan["data"]["blind"]),"seen_original_domains":list(old),
          "device":DEVICE,
          "method":"Same frozen learned pack and 151936 plain logits. Compare packed base forward against using "
                   "the original up GEMM output width with all absent up weight rows zero, then reconstruct the "
                   "same targets using exactly the same stored BF16 coefficients and fixed FP32 ordered reduction. "
                   "Temporary full matrices are reconstructed only for the tested forward. No candidate fitting, "
                   "original gates and disposition unchanged."}
    current=REPORT/"protocol.json"
    if current.exists() and ex.read(current)!=data:
        raise ValueError("Frozen same-package arithmetic diagnostic changed")
    save(current,data)


@torch.inference_mode()
def arithmetic_parity(start,trained,seq):
    captured={}
    with ExitStack() as stack:
        def bind(i):
            def hook(_,inputs):
                captured[i]=inputs[0].detach()
            return hook
        for i in ex.LAYERS:
            stack.enter_context(start.model.layers[i].mlp.register_forward_pre_hook(bind(i)))
        start.model(input_ids=torch.tensor([seq],device=DEVICE),use_cache=False)
    audits={}
    for i,x in captured.items():
        module=trained.model.layers[i].mlp
        compact=module.up_proj(x)
        expanded=F.linear(x,shape_weight(module))[...,module.kept_rows]
        difference=(compact.float()-expanded.float()).abs()
        audits[str(i+1)]={"values":compact.numel(),
            "changed":int((compact.view(torch.int16)!=expanded.view(torch.int16)).sum()),
            "max_abs":float(difference.max()),"mean_abs":float(difference.mean()),
            "full_width_temporary_bytes":module.width*module.up_proj.weight.shape[1]*2}
    return audits


@torch.inference_mode()
def run():
    plan,old=ex.freeze()
    contract(plan,old)
    anchor=load_qwen_rank128_compact_value(plan["start"]["path"],DEVICE,ex.SOURCE.STATE)
    model=ex.native(DEVICE)
    ref=ex.OLD.EXCHANGE.QUALIFIED.native(DEVICE)
    check=arithmetic_parity(anchor,model,old["web"]["fit"][0][:96])
    panels={"new_blind":VALUES.sequence_inputs(plan["data"]["blind"]),
            "original_probe":{(d,j+1):seq for d,v in old.items() for j,seq in enumerate(v["probe"])}}
    result={}
    for panel,seq in panels.items():
        teacher=READOUT.run_reference(ref,seq,DEVICE)
        current=READOUT.measure(model,"native_learned_alias",DEVICE,seq,teacher)
        with ExitStack() as stack:
            for i in ex.LAYERS:
                up=model.model.layers[i].mlp
                stack.enter_context(patch.object(up,"forward",shape_forward(up)))
            full=READOUT.measure(model,"original_shape_learned_alias",DEVICE,seq,teacher)
        score=VALUES.by_domain(seq,{"native_learned_alias":current,"original_shape_learned_alias":full})
        gates={tag:VALUES.verdict({d:{"constrained":v[tag]} for d,v in score.items()})
               for tag in ("native_learned_alias","original_shape_learned_alias")}
        archive=ex.read(ex.REPORT/"static_rank_transfer.json")["native_probes"][panel]["native_probe_each_domain"]
        old_raw=defaultdict(list)
        with (ex.REPORT/f"{panel}_per_position.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["model"]==ex.ARM and row["nll"]:
                    old_raw[row["domain"],int(row["probe_document_one_indexed"])].append(
                        (float(row["nll"]),float(row["kl_reference_to_candidate_nats"])))
        measured=defaultdict(list)
        for row in current:
            if row["nll"] is not None:
                measured[row["domain"],row["probe_document_one_indexed"]].append((row["nll"],row["kl_reference_to_candidate_nats"]))
        if old_raw!=measured or any(abs(v["native_learned_alias"]["anchor_softmax_kl_mean"]-
                                         archive[d][ex.ARM]["anchor_softmax_kl_mean"])>1e-10 for d,v in score.items()):
            raise ValueError("The same-pack baseline did not exactly reproduce frozen results")
        out=REPORT/f"{panel}_per_position.csv"
        ex.SOURCE.DEPTH.prior.csv_save(out,current+full)
        result[panel]={"same_pack":score,"gates":gates,"raw_sha256":sha256(out)}
        print("Same-checkpoint output shape diagnostic",panel,{d:{
            tag:v["anchor_softmax_kl_mean"] for tag,v in x.items()} for d,x in score.items()},flush=True)
    save(REPORT/"summary.json",{"retained_up_arithmetic_by_layer":check,"results":result,
                                 "unchanged_frozen_original_gate":True,"normal_path_reproduced_all_logits_statistics":True})


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    with (REPORT/"lock").open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
