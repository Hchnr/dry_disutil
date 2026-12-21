"""Audit native timing and the frozen rank-only counterfactual for Qwen late FFN."""

import argparse
import csv
import os
from itertools import permutations
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, measure, parity, row_storage, wall_token_trace
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from eval_qwen15b_retied_tail_followup import REPORT as PREVIOUS_RUNTIME, baseline_inputs
from report_query_frontier import relative, save as csv_save
from score_qwen15b_late_ffn_exchange import ARM, CONTROL, REPORT as STUDY, TEACHER
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task
from drydistill.qwen_vocab_subspace import SubspaceInput, SubspaceOutput

REPORT = STUDY / "native_and_ablation"
ROLES = (TEACHER, CONTROL, ARM)
ORDERS = tuple(permutations(ROLES))
METRICS = ("ttft_ms", "decode_ms_per_token", "wall_ms", "ttft_cuda_ms", "cuda_ms")


def freeze(args):
    original=read(STUDY/"plan.json")
    receipt=read(STUDY/"construction.json")
    formal=STUDY/"general_quality/quality_gate_decisions.json"
    quality=read(formal)
    if quality[ARM]["qualification"]!="pass":
        raise ValueError("The unchanged new model has not passed the original utility protocol")
    timing=read(PREVIOUS_RUNTIME/"protocol.json")
    if GENERATED != timing["steps_including_first"]:
        raise ValueError("The archived 32-step native generation protocol changed")
    confirm=STUDY/"confirmation"
    sources=[Path(__file__),STUDY/"plan.json",STUDY/"construction.json",formal,
             STUDY/"general_quality/protocol.json",confirm/"per_document.csv",confirm/"decisions.json",
             PREVIOUS_RUNTIME/"protocol.json",Path("scripts/bench_qwen15b_compiled_subspace.py"),
             Path("scripts/eval_qwen15b_retied_tail_followup.py"),Path("src/drydistill/qwen_vocab_subspace.py"),
             Path("src/drydistill/eval_score.py")]
    pinned={**{key:timing["checkpoints"][key] for key in (TEACHER,CONTROL)},
            ARM:{"path":str(Path(original["work"])/ARM),"parameters":receipt["parameters"],
                 "sha256":receipt["files"][ARM]}}
    ff_delta=original["train_recipe"]["restored_ffn_parameters"]
    return {"device":args.device,"cases":timing["runtime_cases"],"checkpoints":pinned,"orders":[list(x) for x in ORDERS],
            "bootstrap":timing["bootstrap"],"workspace":timing["workspace"],"steps":GENERATED,
            "old_hard_C4":original["old_hard_C4"],"cached_hard_C4":str(confirm/"per_document.csv"),
            "rank_only_expected_parameters":receipt["parameters"]-ff_delta,
            "references":{str(path):sha256(path) for path in sources},
            "runtime":"Identical real EN64/RU320 contexts, native SDPA BF16 on original model path, two warmups and six "
                "balanced paired rounds. Each arm's free greedy token trajectory replays identically in measured path.",
            "ablation":"After timings, on the same loaded retied body replace only the live shared input/head basis "
                "and coefficients with exact bytes from the final rank432, keep native original mapping and all body "
                "and exact rows. Use the 128 already-scored hard C4 documents. No deployable checkpoint or selection."}


def load(args,p,role):
    info=p["checkpoints"][role]
    path=Path(info["path"])
    check_files(path,info["sha256"])
    obj=load_checkpoint(path,args.device) if role==TEACHER else model_for(SimpleNamespace(work=path.parent,device=args.device),role)
    if obj.dtype!=torch.bfloat16 or obj.config.vocab_size!=151936 or sum(x.numel() for x in obj.parameters())!=info["parameters"]:
        raise ValueError("The original native checkpoint parameters, BF16 precision, or logical vocabulary differ")
    return obj


@torch.inference_mode()
def runtime(args,p,models):
    device=torch.device(args.device)
    report={"protocol_sha256":sha256(args.report/"protocol.json"),"device":gpu_snapshot(device),
            "storage":{role:dict(zip(("weights_bytes","including_buffers_bytes"),row_storage(model),strict=True))
                       for role,model in models.items()},"cases":[]}
    for case in p["cases"]:
        prefix=torch.tensor(case["ids"][:case["context"]],device=device)[None]
        forced=torch.tensor(case["ids"][case["context"]:],device=device).reshape(-1,1,1)
        traces={role:wall_token_trace(net,prefix,None) for role,net in models.items()}
        if any(item[0].shape!=(32,1,1,151936) or item[0].dtype!=torch.bfloat16 for item in traces.values()):
            raise ValueError("Each step must keep the full logical BF16 logits")
        final=models[ARM]
        exact={"free":parity(traces[ARM],wall_token_trace(final,prefix,None)),
               "forced":parity(wall_token_trace(final,prefix,forced),wall_token_trace(final,prefix,forced))}
        if any(d["bitwise_positions"]!=GENERATED or not d["same_ids"] or d["same_final_cache_layers"]!=d["total_cache_layers"]
               for d in exact.values()):
            raise ValueError("The final model is not deterministic for matched native decoding")
        ids={role:t[1].flatten().tolist() for role,t in traces.items()}
        sequences={role:t[1][:-1].reshape(-1,1,1).contiguous() for role,t in traces.items()}
        del traces
        measured=[]
        for i,order in enumerate((ORDERS[0],ORDERS[-1],*ORDERS)):
            row={"order":list(order)}
            for role in order:
                row[role]=measure(models[role],prefix,sequences[role],None,device)
                if row[role]["ids"]!=ids[role]:
                    raise ValueError("Native timing path deviated from free greedy")
            if i>=2:
                measured.append(row)
        medians={role:{m:median(row[role][m] for row in measured) for m in METRICS} for role in ROLES}
        contrasts={}
        for role in (TEACHER,CONTROL):
            contrasts[role]={}
            for m in METRICS:
                diffs=[100*(v[ARM][m]/v[role][m]-1) for v in measured]
                contrasts[role][m]={"change":median(diffs),"ci95":interval(diffs,p["bootstrap"])}
        report["cases"].append({"lang":case["lang"],"context":case["context"],"id":case["source_id"],
                                "medians":medians,"contrast":contrasts,"parity":exact,"samples":measured,
                                "device_after":gpu_snapshot(device)})
        save(args.report/"runtime_result.json",report)
        print("Late FFN native timing",case["lang"],case["context"],contrasts,flush=True)


@torch.inference_mode()
def ablate(args,p,retied,final):
    old=retied.get_input_embeddings()
    new=final.get_input_embeddings()
    if (not old.logical_rows.equal(new.logical_rows) or not old.weight.view(torch.int16).equal(new.weight.view(torch.int16))
            or not old.basis[-432:].view(torch.int16).equal(new.basis.view(torch.int16))
            or not old.coefficients[:,-432:].contiguous().view(torch.int16).equal(new.coefficients.view(torch.int16))
            or any(block.mlp.down_proj.in_features!=8896 for block in retied.model.layers)):
        raise ValueError("Invalid unchanged-FFN rank counterfactual")
    weight,basis,coeff,ids=old.weight,new.basis,new.coefficients,old.logical_rows
    retied.set_input_embeddings(SubspaceInput(weight,basis,coeff,ids))
    retied.set_output_embeddings(SubspaceOutput(weight,basis,coeff,ids))
    count=sum(q.numel() for q in retied.parameters())
    if count!=p["rank_only_expected_parameters"]:
        raise ValueError("Rank-only transient parameter count changed")
    participants = {k:[] for k in (ARM,CONTROL,TEACHER)}
    with Path(p["cached_hard_C4"]).open() as file:
        for row in csv.DictReader(file):
            if row["cohort"]!="known_hard_c4":
                continue
            for role in participants:
                field="candidate_nll" if role==ARM else f"{role}_nll"
                participants[role].append({"id":row["id"],"tokens":int(row["tokens"]),"nll":float(row[field])})
    packed=list(batches(list(baseline_inputs(p)),SETTINGS["tokens_per_batch"]))
    temporary="rank432_only"
    participants[temporary]=score_task(retied,packed,SETTINGS["logits_chunk"],True)
    checks=[]
    for label,a,b in (("rank_exchange_alone",temporary,CONTROL),("recover_ffn_at_rank432",ARM,temporary),
                      ("combined_parameter_exchange",ARM,CONTROL),("rank_only_vs_teacher",temporary,TEACHER)):
        check_rows(participants[a],participants[b])
        ppl,d,lo,hi=relative(participants[a],participants[b])
        checks.append({"contrast":label,"candidate":a,"reference":b,"documents":len(participants[a]),"ppl":ppl,
                       "relative_percent":d,"lower":lo,"upper":hi})
    csv_save(args.report/"rank_only_summary.csv",checks)
    csv_save(args.report/"rank_only_per_document.csv",[
        {"id":row["id"],"tokens":row["tokens"],**{f"{role}_nll":v[i]["nll"] for role,v in participants.items()}}
        for i,row in enumerate(participants[temporary])])
    save(args.report/"rank_only_receipt.json",{"temporary_parameters":count,"checkpoint_written":False,
        "rank_only_summary_sha256":sha256(args.report/"rank_only_summary.csv"),
        "protocol_sha256":sha256(args.report/"protocol.json")})
    print("Late FFN rank-only isolation",checks,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--report",type=Path,default=REPORT)
    parser.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    args=parser.parse_args()
    args.report.mkdir(exist_ok=True)
    plan=freeze(args)
    lock=args.report/"protocol.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("The separate native and ablation scope has changed")
    if not lock.exists():
        save(lock,plan)
    if args.action=="run":
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=plan["workspace"]:
            raise ValueError("Set original BF16 timing workspace")
        torch.cuda.set_device(args.device)
        torch.use_deterministic_algorithms(True)
        models={role:load(args,plan,role) for role in ROLES}
        runtime(args,plan,models)
        ablate(args,plan,models[CONTROL],models[ARM])
