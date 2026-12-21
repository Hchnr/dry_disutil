"""Verify the fixed retied model on the previously difficult C4 and native runtime."""

import argparse
import csv
import gzip
import json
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
from report_query_frontier import relative, save as csv_save
from score_qwen15b_asymmetric_vocabulary import ARM as BASE, REPORT as BASE_REPORT, physical
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_rank512_target_pca import TEACHER, WINDOW
from score_qwen15b_retied_output_tail import ARM, REPORT as RETIED
from score_qwen15b_vocab_subspace import model_for, read, token_hash
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = RETIED / "followup"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_retied_output_followup")
ROLES = (TEACHER, BASE, ARM)
ORDERS = tuple(permutations(ROLES))
METRICS = ("ttft_ms", "decode_ms_per_token", "wall_ms", "ttft_cuda_ms", "decode_cuda_ms_per_token", "cuda_ms")


def freeze(args):
    parent = read(RETIED / "plan.json")
    original = read(BASE_REPORT / "plan.json")
    selected = read(RETIED / "construction.json")
    previous = read(BASE_REPORT / "construction.json")
    old_hard = BASE_REPORT / "fresh_and_languages"
    native = BASE_REPORT / "native_runtime/protocol.json"
    prior_native = read(native)
    assert GENERATED == prior_native["greedy_steps"] == 32
    assert selected["plan_sha256"] == sha256(RETIED / "plan.json")
    assert previous["plan_sha256"] == sha256(BASE_REPORT / "plan.json")
    refs = [Path(__file__), RETIED / "plan.json", RETIED / "construction.json", RETIED / "fresh_and_languages/decisions.json",
            BASE_REPORT / "plan.json", BASE_REPORT / "construction.json", old_hard / "per_document.csv",
            old_hard / "decisions.json", old_hard / "summary.csv", native,
            Path("src/drydistill/eval_score.py"), Path("src/drydistill/qwen_vocab_subspace.py"),
            Path("src/drydistill/qwen_vocab_asymmetric.py"), Path("scripts/report_query_frontier.py"),
            Path("scripts/bench_qwen15b_compiled_subspace.py"), Path("scripts/score_qwen15b_asymmetric_vocabulary.py")]
    return {"device": args.device, "reference_sha256": {str(f): sha256(f) for f in refs},
            "checkpoints": {TEACHER: prior_native["checkpoints"][TEACHER],
                BASE: {"path": str(Path(original["work"])/BASE), "parameters": previous["parameters"], "sha256": previous["files"][BASE]},
                ARM: {"path": str(Path(parent["work"])/ARM), "parameters": selected["parameters"], "sha256": selected["files"][ARM]}},
            "old_hard_C4": original["fresh_c4"], "old_hard_rules": {"teacher_upper_pct": 2, "paired_base_upper_lt": 0,
                "cached_teacher_and_asymmetric_scores": str(old_hard / "per_document.csv"),
                "scope": "Previously scored cohort, supplementary harder-distribution check; no change to registered fresh gate."},
            "runtime_cases": prior_native["cases"], "steps_including_first": GENERATED, "workspace": prior_native["workspace"],
            "timing": "Native SDPA BF16, same arm's free greedy continuation replay checked by all 32 IDs; "
                "two warmups then every permutation of three arms, buffering the 31 subsequent outputs.",
            "orders": [list(order) for order in ORDERS], "bootstrap": prior_native["bootstrap"]}


def load_model(args, plan, role):
    info = plan["checkpoints"][role]
    path = Path(info["path"])
    check_files(path, info["sha256"])
    if role == TEACHER:
        net = load_checkpoint(path, args.device)
    elif role == BASE:
        net = physical(SimpleNamespace(device=args.device,work=path.parent),BASE)
    else:
        net = model_for(SimpleNamespace(device=args.device,work=path.parent),ARM)
    count = sum(v.numel() for v in net.parameters())
    if net.dtype != torch.bfloat16 or count != info["parameters"] or net.config.vocab_size != 151936:
        raise ValueError("The native checkpoint is not the pinned physical BF16 entity")
    return net


def baseline_inputs(plan):
    frozen = plan["old_hard_C4"]
    path = Path(frozen["path"])
    if sha256(path) != frozen["sha256"]:
        raise ValueError("The old frozen harder C4 shard changed")
    index = {int(row["id"].rsplit("-",1)[1]):row for row in frozen["records"]}
    tokenizer = Tokenizer.from_file(str(Path(plan["checkpoints"][ARM]["path"])/"tokenizer.json"))
    with gzip.open(path,"rt",encoding="utf-8") as file:
        for line,row in enumerate(file):
            target=index.get(line)
            if target is None:
                continue
            text=json.loads(row)["text"]
            ids=tokenizer.encode(text,add_special_tokens=False).ids[:WINDOW]
            if token_hash(ids)!=target["token_sha256"]:
                raise ValueError(f"Changed old C4 token sequence {target['id']}")
            yield from wiki_windows(target["id"],ids,WINDOW)


@torch.inference_mode()
def old_hard(args, plan, model):
    old = []
    with Path(plan["old_hard_rules"]["cached_teacher_and_asymmetric_scores"]).open() as file:
        for row in csv.DictReader(file):
            if row["cohort"] == "fresh_c4":
                old.append(row)
    observed = score_task(model, list(batches(list(baseline_inputs(plan)), SETTINGS["tokens_per_batch"])),
                          SETTINGS["logits_chunk"], True)
    prior = {role:[{"id":r["id"],"tokens":int(r["tokens"]),
                   "nll":float(r["teacher_nll" if role==TEACHER else "candidate_nll"])} for r in old]
             for role in (TEACHER,BASE)}
    rows=[]
    for role,ref in prior.items():
        check_rows(observed,ref)
        ppl,delta,lo,hi=relative(observed,ref)
        rows.append({"candidate":ARM,"reference":role,"documents":len(ref),"ppl":ppl,
                     "relative_percent":delta,"lower":lo,"upper":hi})
    ppl,delta,lo,hi=relative(prior[BASE],prior[TEACHER])
    rows.append({"candidate":BASE,"reference":TEACHER,"documents":len(old),"ppl":ppl,
                 "relative_percent":delta,"lower":lo,"upper":hi})
    csv_save(args.report/"old_hard_c4_summary.csv",rows)
    raw=[{"id":o["id"],"tokens":o["tokens"],"retied_nll":o["nll"],
          **{f"{r}_nll":b[i]["nll"] for r,b in prior.items()}} for i,o in enumerate(observed)]
    csv_save(args.report/"old_hard_c4_per_document.csv",raw)
    decisions={"supplementary_teacher_upper_le_2":rows[0]["upper"]<=2,
                "supplementary_paired_base_upper_lt_0":rows[1]["upper"]<0,
                "strict_new_gate_changed":False,"summary_sha256":sha256(args.report/"old_hard_c4_summary.csv")}
    save(args.report/"old_hard_c4_decisions.json",decisions)
    print("Retied known harder C4",rows,decisions,flush=True)


@torch.inference_mode()
def runtime(args, plan, retied):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != plan["workspace"]:
        raise ValueError("Wrong deterministic benchmark environment")
    device=torch.device(args.device)
    torch.use_deterministic_algorithms(True)
    models={role:(retied if role==ARM else load_model(args,plan,role)) for role in ROLES}
    record={"protocol_sha256":sha256(args.report/"protocol.json"),"gpu":gpu_snapshot(device),
            "storage":{role:dict(zip(("weight_bytes","including_buffers_bytes"),row_storage(model),strict=True))
                       for role,model in models.items()},"cases":[]}
    for case in plan["runtime_cases"]:
        prefix=torch.tensor(case["ids"][:case["context"]],device=device)[None]
        forced=torch.tensor(case["ids"][case["context"]:],device=device).reshape(-1,1,1)
        traces={role:wall_token_trace(model,prefix,None) for role,model in models.items()}
        if any(t[0].shape!=(32,1,1,151936) or t[0].dtype!=torch.bfloat16 for t in traces.values()):
            raise ValueError("Every model must emit complete BF16 vocabulary logits")
        proof={"free":parity(traces[ARM],wall_token_trace(retied,prefix,None)),
               "forced":parity(wall_token_trace(retied,prefix,forced),wall_token_trace(retied,prefix,forced))}
        if any(r["bitwise_positions"]!=32 or not r["same_ids"] or r["same_final_cache_layers"]!=r["total_cache_layers"]
               for r in proof.values()):
            raise ValueError("Retied native fixed/free replay changed")
        greedy={r:t[1].flatten().tolist() for r,t in traces.items()}
        inputs={r:t[1][:-1].reshape(-1,1,1).contiguous() for r,t in traces.items()}
        del traces
        repetitions=[]
        for i,order in enumerate((ORDERS[0],ORDERS[-1],*ORDERS)):
            row={"order":list(order)}
            for role in order:
                row[role]=measure(models[role],prefix,inputs[role],None,device)
                if row[role]["ids"]!=greedy[role]:
                    raise ValueError("Timed trajectory is not the matched native free path")
            if i>=2:
                repetitions.append(row)
        contrast={}
        for role in (TEACHER,BASE):
            contrast[role]={}
            for metric in METRICS:
                changes=[100*(r[ARM][metric]/r[role][metric]-1) for r in repetitions]
                contrast[role][metric]={"change":median(changes),"ci95":interval(changes,plan["bootstrap"])}
        medians={role:{m:median(r[role][m] for r in repetitions) for m in METRICS} for role in ROLES}
        record["cases"].append({"lang":case["lang"],"context":case["context"],"source_id":case["source_id"],
                                "determinism":proof,"retied_vs":contrast,"medians":medians,"samples":repetitions,
                                "gpu_after":gpu_snapshot(device)})
        save(args.report/"runtime_result.json",record)
        print("Retied native latency",case["lang"],case["context"],contrast,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--report",type=Path,default=REPORT)
    parser.add_argument("--work",type=Path,default=WORK)
    parser.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    args=parser.parse_args()
    args.report.mkdir(exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    p=freeze(args)
    lock=args.report/"protocol.json"
    if lock.exists() and read(lock)!=p:
        raise ValueError("Changed the known harder C4 or matched native runtime protocol")
    if not lock.exists():
        save(lock,p)
    if args.action=="run":
        torch.cuda.set_device(args.device)
        model=load_model(args,p,ARM)
        if not (args.report/"old_hard_c4_decisions.json").exists():
            old_hard(args,p,model)
        runtime(args,p,model)
