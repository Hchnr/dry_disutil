"""Measure true greedy B2×320 generation of the qualified physical 3.109334% student."""

import argparse
import fcntl
from itertools import permutations
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from drydistill.qwen_input_complement import BatchedInputComplement, load_qwen_input_complement
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from scripts import release_qwen15b_3109334_input_complement as release
from scripts.bench_olmo_bpe_native import gpu_snapshot
from scripts.bench_qwen15b_vocab_runtime import interval
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

ROOT=release.REPORT/"balanced_b2_greedy"
LOCK=ROOT/"protocol.json"
ROLES=("teacher_a","teacher_b","native","fast")
METRICS=("ttft_ms","wall_ms","decode_ms_per_step","ttft_cuda_ms","cuda_ms")
SEED=20261219


def freeze(device):
    proof=release.read(release.REPORT/"exactness.json")
    baseline=release.read(release.REPORT/"protocol.json")
    asset=release.read(release.REPORT/"release_receipt.json")
    verify(release.REPORT/"protocol.json",proof["protocol_sha256"])
    if not proof["strict_native_passed"] or any(not c["modes"]["free"]["optional"]["fixed_b2_input"]["passed"]
                                               for c in proof["requests"].values()):
        raise ValueError("Timing requires the already verified exact release and fixed B2 route")
    order=[x for x in permutations(ROLES)if sum(ROLES.index(a)>ROLES.index(b)for i,a in enumerate(x)for b in x[i+1:])%2==0]
    random.Random(SEED).shuffle(order)
    for role in ROLES:
        if any(sum(x[j]==role for x in order)!=3 for j in range(4)):
            raise ValueError("Three aligned replications per role and ordinal were not preserved")
        for peer in ROLES:
            if role!=peer and sum(sum(a==role and b==peer for a,b in zip(x,x[1:]))for x in order)!=3:
                raise ValueError("The balanced order must cover directional adjacency equally")
    refs=(Path(__file__),release.REPORT/"protocol.json",release.REPORT/"exactness.json",release.REPORT/"release_receipt.json",
          release.LEGACY/"protocol.json",Path(release.__file__),Path("src/drydistill/qwen_input_complement.py"),
          Path("src/drydistill/qwen_parent_residual_kernel.py"),Path("src/drydistill/qwen_parent_prefill_input.py"))
    p={"source_sha256":{str(x):sha(x)for x in refs},"teacher":release.read(release.LEGACY/"protocol.json")["teacher"],
       "release":asset,"device":str(device),"balanced_orders":[list(x)for x in order],"warmup_rounds":2,
       "bootstrap":{"replicates":10000,"seed":SEED},"cases":baseline["requests"],"steps":32,
       "scope":"Both native B2×320 prefixes use true autoregressive argmax over the full vocabulary, with no replay "
               "or masked EOS. Check in an untimed pass that each batch row actually reaches 32 without EOS. The original "
               "mixed-prefix natural sequence is not forced to contain an approximate suffix. Time a Python cached one-token "
               "loop including the whole live request. The fast arm includes hinted prefill, fixed B2 embedding and its "
               "original logically exact fused output. The complete teacher A/A shares one physical model.",
       "timing":"Start wall and CUDA after device sync, include prefill and wait for first actual tokens on host, "
                "finish after the final actual 31 autoregressively selected IDs are copied to host. Other steps are "
                "fed back on device with original DynamicCache, no CUDA graph or fake timing replays. Compile/specialize "
                "in deterministic preruns and two full warmup rotations before making any timed record.",
       "gate":"Paired 95% bootstrap median CI lower>=-5% and upper<=+5% for same-teacher A/A, and fast vs per-round "
              "teacher A/B midpoint upper<=+5%, separately for wall first-token and full request. Both real requests "
              "must qualify; if A/A fails retain raw timing and abstain on that end point."}
    ROOT.mkdir(parents=True,exist_ok=True)
    release.seal(LOCK,p)
    print("3.109 real greedy timing protocol",sha(LOCK),flush=True)
    return p


def choose_input(model,ids,src,case,logical):
    if src is None:
        return model(input_ids=ids,use_cache=True,logits_to_keep=1)
    embedded=src.prefill(ids,case["ids"],logical)
    return model(inputs_embeds=embedded,use_cache=True,logits_to_keep=1)


def greedy(net,ids,src,case,logical,device):
    start,first_event,last=[torch.cuda.Event(enable_timing=True)for _ in range(3)]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    memory=torch.cuda.memory_allocated(device)
    before=perf_counter()
    start.record()
    state=choose_input(net,ids,src,case,logical)
    cache=state.past_key_values
    next_token=state.logits[:,0].argmax(-1,keepdim=True)
    first_event.record()
    first=next_token.flatten().tolist()
    first_ready=perf_counter()
    suffix=[]
    for _ in range(31):
        state=net(input_ids=next_token,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=state.past_key_values
        next_token=state.logits[:,0].argmax(-1,keepdim=True)
        suffix.append(next_token)
    generated=torch.stack(suffix)
    last.record()
    ticks=first+generated.flatten().tolist()
    done=perf_counter()
    return {"ttft_ms":(first_ready-before)*1000,"wall_ms":(done-before)*1000,
            "decode_ms_per_step":(done-first_ready)*1000/31,"ttft_cuda_ms":start.elapsed_time(first_event),
            "cuda_ms":start.elapsed_time(last),"request_peak_extra_bytes":torch.cuda.max_memory_allocated(device)-memory,
            "actual_generated_ids":ticks,"eos_encountered":net.config.eos_token_id in ticks}


def comparison(rows,bootstrap):
    report={}
    for k in METRICS:
        raw=[r["roles"]for r in rows]
        vals={"teacher_aa":[100*(v["teacher_a"][k]/v["teacher_b"][k]-1)for v in raw],
              "fast_vs_full_teacher":[100*(v["fast"][k]/((v["teacher_a"][k]+v["teacher_b"][k])/2)-1)for v in raw],
              "native_vs_full_teacher":[100*(v["native"][k]/((v["teacher_a"][k]+v["teacher_b"][k])/2)-1)for v in raw],
              "fast_vs_same_weights_native":[100*(v["fast"][k]/v["native"][k]-1)for v in raw]}
        c={name:{"paired_median_percent":median(v),"ci95_percent":interval(v,bootstrap)}for name,v in vals.items()}
        aa=c["teacher_aa"]["ci95_percent"]
        c["teacher_aa_stable"]=aa[0]>=-5 and aa[1]<=5
        c["passes_full_teacher_latency_gate"]=c["teacher_aa_stable"]and c["fast_vs_full_teacher"]["ci95_percent"][1]<=5
        c["median_each_role_ms"]={r:median([x[r][k]for x in raw])for r in ROLES}
        report[k]=c
    return report


@torch.inference_mode()
def run(index):
    device=torch.device(f"cuda:{index}")
    p=freeze(device)
    for path,d in p["source_sha256"].items():
        verify(Path(path),d)
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        release.setup(device)
        t=Path(p["teacher"]["path"])
        for name,h in p["teacher"]["sha256"].items():
            verify(t/name,h)
        teacher=load_checkpoint(t,device)
        student=load_qwen_input_complement(Path(p["release"]["release_checkpoint"]),str(device))
        if (sum(q.numel()for q in teacher.parameters())!=p["teacher"]["parameters"]
                or sum(q.numel()for q in student.parameters())!=p["release"]["parameters"]):
            raise ValueError("Physical timing arms do not correspond to frozen teachers and release")
        src,head=student.get_input_embeddings(),student.get_output_embeddings()
        fast_input=BatchedInputComplement(src).eval()
        fast_head=FusedParentResidualOutput(head,True).eval()
        logical=src.logical_rows.cpu().tolist()
        result=[]
        for case in p["cases"]:
            ids,_=release.arrays(case,device)
            def once(role):
                if role.startswith("teacher"):
                    return greedy(teacher,ids,None,case,logical,device)
                f=role=="fast"
                student.set_input_embeddings(fast_input if f else src)
                student.set_output_embeddings(fast_head if f else head)
                return greedy(student,ids,src if f else None,case,logical,device)
            prelim={r:once(r)for r in ROLES}
            if any(q["eos_encountered"]for q in prelim.values()):
                raise ValueError(f"An ordinary greedy arm terminated before benchmarking {case['name']}; cannot claim matched 32-step latency")
            if prelim["teacher_a"]["actual_generated_ids"]!=prelim["teacher_b"]["actual_generated_ids"]or (
                    prelim["native"]["actual_generated_ids"]!=prelim["fast"]["actual_generated_ids"]):
                raise ValueError("Native/free greedy semantic or A/A ground truth mismatch before timing")
            teacher_ids=prelim["teacher_a"]["actual_generated_ids"]
            student_ids=prelim["native"]["actual_generated_ids"]
            judged=release.read(release.REPORT/"exactness.json")["requests"][case["name"]]["modes"]["free"]["native_package_vs_qualified"]["release_preds"]
            if student_ids!=[q for step in zip(*judged,strict=True)for q in step]:
                raise ValueError("True live greedy student differs from prior exact native verification")
            for order in (p["balanced_orders"][0],p["balanced_orders"][-1]):
                for role in order:
                    once(role)
            before=gpu_snapshot(device)
            rows=[]
            for order in p["balanced_orders"]:
                arms={role:once(role)for role in order}
                if any(x["eos_encountered"] or x["actual_generated_ids"]!=(teacher_ids if role.startswith("teacher")else student_ids)
                       for role,x in arms.items()):
                    raise ValueError("Timed operation deviated from the verified native generated IDs")
                rows.append({"order":order,"roles":arms})
                write_json(ROOT/"progress.json",{"case":case["name"],"rounds_completed":len(rows)})
            metrics=comparison(rows,p["bootstrap"])
            result.append({"case":case["name"],"paired_rounds":len(rows),"metrics":metrics,"rows":rows,
                "gpu_before":before,"gpu_after":gpu_snapshot(device),
                "teacher_ids":teacher_ids,"actual_student_ids":student_ids,
                "actual_student_approx_decode_inputs":[sum(v>=len(src.weight)for v in
                    [logical[i]for i in student_ids[lane:-2:2]])for lane in (0,1)]})
            write_json(ROOT/"timing.json",{"protocol_sha256":sha(LOCK),"completed":result,
                       "overall_pass":len(result)==2 and all(q["metrics"][k]["passes_full_teacher_latency_gate"]
                                                             for q in result for k in ("ttft_ms","wall_ms"))})
            print(case["name"],{k:metrics[k]for k in ("ttft_ms","wall_ms")},flush=True)
        print("3.109 ordinary greedy runtime complete",sha(ROOT/"timing.json"),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--gpu",type=int,default=5)
    opt=a.parse_args()
    run(opt.gpu)
