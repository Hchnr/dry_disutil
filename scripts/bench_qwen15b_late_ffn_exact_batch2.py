"""Verify and time the fixed final Qwen exact-vocabulary path at true batch two."""

import argparse
import os
import time
from itertools import permutations
from pathlib import Path
from statistics import median

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, REPORT as ARCHIVED, freeze as original_requests, parity, row_storage
from bench_qwen15b_late_ffn_exact_vocab import REPORT as PREVIOUS
from bench_qwen15b_vocab_runtime import interval
from eval_qwen15b_late_ffn_followup import STUDY, load
from score_qwen15b_late_ffn_exchange import ARM, TEACHER
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_batch2_runtime import BatchTwoSubspaceInput, BatchTwoSubspaceOutput
from drydistill.qwen_vocab_subspace_runtime import without_eos

REPORT = STUDY / "exact_vocabulary_batch2"
ROLES = ("teacher", "student_native", "student_eager_batch2")
ORDERS = tuple(permutations(ROLES))
METRICS = ("ttft_ms", "wall_ms", "decode_ms_per_step", "ttft_cuda_ms", "cuda_ms", "request_peak_extra_bytes")


def freeze(args):
    p = read(PREVIOUS / "protocol.json")
    proof = read(PREVIOUS / "result.json")
    if proof["protocol_sha256"] != sha256(PREVIOUS / "protocol.json") or not all(
            x["qualified"] for x in proof["cases"]):
        raise ValueError("The registered prior B1 request/weight evidence is required")
    old,sequences=original_requests(args)
    if old != read(ARCHIVED / "protocol.json") or GENERATED != 32:
        raise ValueError("The existing same real EN/RU request words changed")
    refs = [Path(__file__), PREVIOUS/"protocol.json",PREVIOUS/"result.json",ARCHIVED/"protocol.json",
            STUDY/"construction.json",STUDY/"general_quality/quality_gate_decisions.json",
            Path("scripts/bench_qwen15b_compiled_subspace.py"),Path("scripts/eval_qwen15b_late_ffn_followup.py"),
            Path("src/drydistill/qwen_vocab_batch2_runtime.py"),Path("src/drydistill/qwen_vocab_subspace.py")]
    examples=[{"context":size,"languages":["en","ru"],
               "documents":[old["cases"][k]["id"] for k in ("en","ru")],
               "request_ids":[sequences[k][:size+GENERATED-1] for k in ("en","ru")]}
              for size in (64,320)]
    return {"device":args.device,"cases":examples,"batch":2,"steps":GENERATED,
            "checkpoints":p["checkpoints"],"eight_encodable_low_rank_probe_ids":p["compressed_id_probes"],
            "roles":list(ROLES),"orders":[list(x) for x in ORDERS],"warmups":2,
            "reference_sha256":{str(x):sha256(x) for x in refs},
            "workspace":p["workspace"],"bootstrap":p["bootstrap"],
            "masks":"All prefix tokens valid. Check default native causal attention and explicit all-ones validity mask "
                    "for both fixed and free decode; timing uses the original native no-padding/default-mask route.",
            "scope":"True batch-two distinct simultaneous texts at common lengths, unchanged BF16 SDPA and dynamic cache. "
                    "Keep native GEMM shapes, compare full vocabulary logits and occupied KV bytes, no capture.",
            "timing":"Six complete balanced triplets per context after two warmups. Use each model's own native B2 "
                    "greedy token trajectory; time first two IDs delivered together then the remaining 31x2 IDs."}


def trace(model,prefix,forced=None,mask=False,steps=GENERATED):
    cache=None
    logits,ids=[],[]
    for i in range(steps):
        token=prefix if not i else ids[-1] if forced is None else forced[i-1]
        kwargs={"attention_mask":prefix.new_ones((2,prefix.shape[1]+i))} if mask else {}
        out=model(input_ids=token,past_key_values=cache,use_cache=True,logits_to_keep=1,**kwargs)
        cache=out.past_key_values
        if (out.logits.shape!=(2,1,151936) or out.logits.dtype!=torch.bfloat16
                or cache.get_seq_length()!=prefix.shape[1]+i):
            raise ValueError("The real B2 step did not expose both full BF16 vocabularies and all native cache positions")
        logits.append(out.logits)
        ids.append(without_eos(out.logits,model.config.eos_token_id))
    if any(layer.keys.shape[0]!=2 or layer.values.shape[0]!=2
           or layer.keys.shape[-2]!=prefix.shape[1]+steps-1 or layer.values.shape[-2]!=prefix.shape[1]+steps-1
           for layer in cache.layers):
        raise ValueError("Expected all unpadded valid tokens in both rows of every KV layer")
    return torch.stack(logits),torch.stack(ids),cache


def measure(model,prefix,forced,device):
    start,first_event,end=(torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    memory=torch.cuda.memory_allocated(device)
    wall=time.perf_counter()
    start.record()
    cache=None
    values=[]
    for i in range(GENERATED):
        tokens=prefix if not i else forced[i-1]
        out=model(input_ids=tokens,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=out.past_key_values
        pred=without_eos(out.logits,model.config.eos_token_id)
        if not i:
            first_event.record()
            first=pred.flatten().tolist()
            delivered=time.perf_counter()
        else:
            values.append(pred)
    rem=torch.stack(values)
    end.record()
    output=first+rem.flatten().tolist()
    done=time.perf_counter()
    return {"ttft_ms":1000*(delivered-wall),"wall_ms":1000*(done-wall),
            "decode_ms_per_step":1000*(done-delivered)/len(forced),
            "ttft_cuda_ms":start.elapsed_time(first_event),"cuda_ms":start.elapsed_time(end),
            "request_peak_extra_bytes":torch.cuda.max_memory_allocated(device)-memory,"ids":output}


def all_exact(data,steps):
    return all(value["bitwise_positions"]==steps and value["positions"]==steps and value["same_ids"]
               and value["same_final_cache_layers"]==value["total_cache_layers"]==28 for value in data)


@torch.inference_mode()
def run(args,p):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=p["workspace"]:
        raise ValueError("Use the original deterministic workspace")
    torch.use_deterministic_algorithms(True)
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    teacher,student=load(args,p,TEACHER),load(args,p,ARM)
    old_input,old_head=student.get_input_embeddings(),student.lm_head
    new_input,new_head=BatchTwoSubspaceInput(old_input),BatchTwoSubspaceOutput(old_head)

    def choose(arm):
        if arm=="teacher":
            return teacher
        student.set_input_embeddings(new_input if arm==ROLES[-1] else old_input)
        student.set_output_embeddings(new_head if arm==ROLES[-1] else old_head)
        return student

    record={"protocol_sha256":sha256(args.report/"protocol.json"),"device_before":gpu_snapshot(device),
            "storage":{label:dict(zip(("weights_bytes","with_buffers_bytes"),row_storage(model),strict=True))
                       for label,model in (("teacher",teacher),("student",student))},
            "cases":[]}
    if row_storage(choose(ROLES[-1]))!=row_storage(choose("student_native")):
        raise ValueError("The opt-in batch-two route must add no permanent device storage")
    # Isolate all row-count branches on a real, paired native prefix.
    raw=p["cases"][0]
    probe_prefix=torch.tensor([x[:raw["context"]] for x in raw["request_ids"]],device=device)
    dense=[int(i) for i in probe_prefix.flatten()[old_input.logical_rows[probe_prefix.flatten()]<old_input.weight.size(0)][:2].tolist()]
    low=p["eight_encodable_low_rank_probe_ids"][:2]
    combinations={"exact_exact":dense,"exact_low":[dense[0],low[1]],"low_exact":[low[0],dense[1]],"low_low":low}
    probes={}
    for name,ids in combinations.items():
        x=torch.tensor(ids,device=device).reshape(2,1)
        same=old_input(x).view(torch.int16).equal(new_input(x).view(torch.int16))
        pair=x[None]
        proof=parity(trace(choose("student_native"),probe_prefix,pair,steps=2),
                     trace(choose(ROLES[-1]),probe_prefix,pair,steps=2))
        if not same or not all_exact([proof],2):
            raise ValueError(f"No exactness in a real per-batch row-count branch: {name}")
        probes[name]={"ids":ids,"input_embeddings_bitwise":same,"full_step_and_cache":proof}
    record["input_row_count_probes"]=probes
    for case in p["cases"]:
        size=case["context"]
        prefix=torch.tensor([x[:size] for x in case["request_ids"]],device=device)
        forced=torch.tensor([x[size:] for x in case["request_ids"]],device=device).T.contiguous().unsqueeze(-1)
        proof={}
        for mask in (False,True):
            for kind,suffix in (("fixed",forced),("free",None)):
                old=trace(choose("student_native"),prefix,suffix,mask)
                new=trace(choose(ROLES[-1]),prefix,suffix,mask)
                proof[f"{'explicit' if mask else 'native'}_{kind}"]=parity(old,new)
                if not mask and kind=="free":
                    ids={"student":old[1].flatten().tolist()}
                    greedy={"student":old[1][:-1].contiguous()}
                del old,new
        if not all_exact(proof.values(),GENERATED):
            raise ValueError("At least one frozen B2 mask and continuation lost full logits, greedy or occupied KV equality")
        ref=trace(teacher,prefix)
        ids.update(teacher=ref[1].flatten().tolist())
        greedy.update(teacher=ref[1][:-1].contiguous())
        del ref
        summary={"context":size,"proof":proof,"positions_count_including_two_rows":256,"device_before":gpu_snapshot(device),
                 "original_approx_hits_in_request":[sum(old_input.logical_rows[i].item()>=old_input.weight.size(0)
                                                      for i in row) for row in case["request_ids"]]}
        record["cases"].append(summary)
        save(args.report/"result.json",record)
        print("B2 paired real-context parity",size,"256 BF16 vocabulary vectors, four final caches",flush=True)
        rows=[]
        for i,order in enumerate((ORDERS[0],ORDERS[-1],*ORDERS)):
            pair={"order":list(order)}
            for role in order:
                src="teacher" if role=="teacher" else "student"
                pair[role]=measure(choose(role),prefix,greedy[src],device)
                if pair[role]["ids"]!=ids[src]:
                    raise ValueError("B2 timing path deviated from the native B2 greedy reference")
            if i>=2:
                rows.append(pair)
        medians={role:{m:median(row[role][m] for row in rows)for m in METRICS}for role in ROLES}
        pairs={}
        for a,b in ((ROLES[-1],ROLES[1]),(ROLES[-1],ROLES[0]),(ROLES[1],ROLES[0])):
            pairs[f"{a}_vs_{b}"]={}
            for m in METRICS:
                changes=[100*(row[a][m]/row[b][m]-1)for row in rows]
                pairs[f"{a}_vs_{b}"][m]={"point":median(changes),"ci95":interval(changes,p["bootstrap"])}
        summary.update({"paired_rounds":rows,"medians":medians,"contrasts":pairs,"device_after":gpu_snapshot(device)})
        save(args.report/"result.json",record)
        print("B2 native exact paired timing",size,{p:q["wall_ms"]for p,q in pairs.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    parser.add_argument("--report",type=Path,default=REPORT)
    args=parser.parse_args()
    args.report.mkdir(exist_ok=True)
    p=freeze(args)
    lock=args.report/"protocol.json"
    if lock.exists() and read(lock)!=p:
        raise ValueError("The frozen B2 contract, same tokens, or artifact provenance changed")
    if not lock.exists():
        save(lock,p)
    if args.action=="run":
        if (args.report/"result.json").exists():
            raise FileExistsError("Keep the original matched B2 result")
        run(args,p)
