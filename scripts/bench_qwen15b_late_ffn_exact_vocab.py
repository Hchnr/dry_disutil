"""Check exact eager vocabulary and matched teacher/student last-head graph replay."""

import argparse
import os
import time
from pathlib import Path
from statistics import median

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, measure, parity, row_storage, wall_token_trace
from bench_qwen15b_vocab_runtime import interval
from eval_qwen15b_late_ffn_followup import REPORT as PREVIOUS, STUDY, load
from score_qwen15b_late_ffn_exchange import ARM, TEACHER
from score_qwen15b_vocab_subspace import read
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_subspace_runtime import CapturedLastOnlyOutput, LastOnlySubspaceOutput, SingleTokenSubspaceInput

REPORT = STUDY / "exact_vocabulary_runtime"
ROLES = ("teacher_native", "teacher_head_graph", "student_native", "student_eager", "student_head_graph")
PAIRS = (("student_eager", "student_native"), ("student_eager", "teacher_native"),
         ("student_head_graph", "student_eager"), ("student_head_graph", "teacher_head_graph"),
         ("teacher_head_graph", "teacher_native"), ("student_head_graph", "teacher_native"))
METRICS = ("ttft_ms", "wall_ms", "decode_ms_per_token", "ttft_cuda_ms", "cuda_ms",
           "request_peak_extra_bytes")


def orders():
    return [direction[i:]+direction[:i] for direction in (ROLES, ROLES[::-1]) for i in range(len(ROLES))]


def freeze(args):
    old = read(PREVIOUS / "protocol.json")
    if old["steps"] != GENERATED or GENERATED != 32:
        raise ValueError("Expected exact archived real requests")
    model = Path(old["checkpoints"][ARM]["path"])
    metadata = read(model / "mapping.json")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    rows = metadata["tail_to_prototype"]
    boundary = metadata["physical_size"]
    ids = []
    targets = [i for i, row in enumerate(rows) if row >= boundary]
    for part in range(8):
        first = len(targets)*part//8
        last = len(targets)*(part+1)//8
        for i in targets[first:last]:
            if tok.encode(tok.decode([i],skip_special_tokens=False),add_special_tokens=False).ids == [i]:
                ids.append(i)
                break
    if len(ids)!=8:
        raise ValueError("Eight real encodable low-rank ID probes are required")
    source = [Path(__file__), PREVIOUS / "protocol.json", PREVIOUS / "runtime_result.json",
              STUDY / "construction.json", STUDY / "general_quality/quality_gate_decisions.json",
              Path("scripts/eval_qwen15b_late_ffn_followup.py"),
              Path("scripts/bench_qwen15b_compiled_subspace.py"),
              Path("src/drydistill/qwen_vocab_subspace_runtime.py"),
              Path("src/drydistill/qwen_vocab_subspace.py")]
    return {"device":args.device, "cases":old["cases"], "checkpoints":{
                role:old["checkpoints"][role] for role in (TEACHER,ARM)}, "compressed_id_probes":ids,
            "sources_sha256":{str(path):sha256(path) for path in source}, "bootstrap":old["bootstrap"],
            "warmups":2, "timed_orders":[list(x) for x in orders()], "workspace":old["workspace"],
            "pairs":[list(pair) for pair in PAIRS], "latency_upper_margin_percent":5,
            "precision":"Native BF16 SDPA, same real input and original dynamic cache, full BF16 vocabulary logits "
                "for forced and free native vs eager and graph; same IDs and bytewise final K/V all layers.",
            "method":"Teacher native/eager dense and teacher last-head graph compared to student native, exact single-ID "
                "input with eager merge, and exactly same single-ID input plus captured last head. Teacher and student "
                "head graph use the same existing class, same output cloning, same timing, no body/attention capture.",
            "microbench":"Same actual prompt last hidden for each respective model. Six 16-call blocks, rotating "
                "whole-head routes & normal/low-rank single ID raw/eager lookup. CUDA event elapsed and host wall."}


def qualified(rows):
    return all(row["positions"]==GENERATED and row["bitwise_positions"]==GENERATED and row["same_ids"]
               and row["same_final_cache_layers"]==row["total_cache_layers"]==28 for row in rows)


def microbench(heads, original_input, fast_input, hidden, exact_id, approx_id, device):
    jobs = {name:lambda head=head,h=hidden[name.split("_")[0]]:head(h) for name,head in heads.items()}
    for name,module in (("plain",original_input),("eager",fast_input)):
        for key, token in (("exact_row",exact_id),("approximate_row",approx_id)):
            jobs[f"input_{name}_{key}"]=lambda module=module,token=token:module(token)
    keys=list(jobs)
    for job in jobs.values():
        job()
    result=[]
    for i in range(6):
        rotated=keys[i:]+keys[:i]
        if i%2:
            rotated=rotated[::-1]
        one={}
        for key in rotated:
            torch.cuda.synchronize(device)
            start,finish=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            t=time.perf_counter()
            start.record()
            for _ in range(16):
                jobs[key]()
            finish.record()
            finish.synchronize()
            one[key]={"cuda_us":start.elapsed_time(finish)*1000/16,"wall_us":(time.perf_counter()-t)*1e6/16}
        result.append(one)
    return {"six_blocks":result,"median":{k:{m:median(row[k][m] for row in result) for m in ("cuda_us","wall_us")}
                                            for k in keys}}


@torch.inference_mode()
def run(args,plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != plan["workspace"]:
        raise ValueError("Do not change the fixed deterministic cuBLAS workspace")
    torch.use_deterministic_algorithms(True)
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    teacher,student=load(args,plan,TEACHER),load(args,plan,ARM)
    old_input,old_head=student.get_input_embeddings(),student.lm_head
    teacher_head=teacher.lm_head
    exact_input=SingleTokenSubspaceInput(old_input)
    eager_head=LastOnlySubspaceOutput(old_head)
    capture={}
    for label, head in (("teacher",teacher_head),("student",eager_head)):
        torch.cuda.synchronize(device)
        alloc,reserved=torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device)
        start=time.perf_counter()
        graph=CapturedLastOnlyOutput(head)
        torch.cuda.synchronize(device)
        capture[label]={"allocated_extra_bytes":torch.cuda.memory_allocated(device)-alloc,
                        "reserved_extra_bytes":torch.cuda.memory_reserved(device)-reserved,
                        "capture_wall_ms":1000*(time.perf_counter()-start)}
        if label=="teacher":
            teacher_graph=graph
        else:
            student_graph=graph
    heads=dict(zip(ROLES,(teacher_head,teacher_graph,old_head,eager_head,student_graph),strict=True))

    def choose(role):
        if role.startswith("teacher"):
            teacher.set_output_embeddings(heads[role])
            return teacher
        student.set_input_embeddings(old_input if role=="student_native" else exact_input)
        student.set_output_embeddings(heads[role])
        return student

    for ids in torch.tensor(plan["compressed_id_probes"],device=device).reshape(-1,1,1):
        if not old_input(ids).view(torch.int16).equal(exact_input(ids).view(torch.int16)):
            raise ValueError("Exact-input wrapper changed a real low-rank encoded ID")
    record={"protocol_sha256":sha256(args.report/"protocol.json"),"device_before":gpu_snapshot(device),
            "capture_overhead":capture,"cases":[],"eight_encoded_approximate_inputs_bitwise":True,
            "storage":{label:dict(zip(("weight_bytes","including_buffers_bytes"),row_storage(model),strict=True))
                       for label,model in (("teacher",teacher),("student",student))}}
    base_storage=row_storage(student)
    if row_storage(choose("student_eager"))!=base_storage or row_storage(choose("student_head_graph"))!=base_storage:
        raise ValueError("Eager or graph wrappers unexpectedly changed parameter storage")
    for case in plan["cases"]:
        prefix=torch.tensor(case["ids"][:case["context"]],device=device)[None]
        archived=torch.tensor(case["ids"][case["context"]:],device=device).reshape(-1,1,1)
        students={policy:wall_token_trace(choose("student_native"),prefix,forced) for policy,forced in (("forced",archived),("free",None))}
        teachers={policy:wall_token_trace(choose("teacher_native"),prefix,forced) for policy,forced in (("forced",archived),("free",None))}
        proof={}
        for role,ref in (("teacher_head_graph",teachers),("student_eager",students),("student_head_graph",students)):
            net=choose(role)
            proof[role]={key:parity(ref[key],wall_token_trace(net,prefix,forced))
                         for key,forced in (("forced",archived),("free",None))}
        codes={"teacher":teachers["free"][1].flatten().tolist(),"student":students["free"][1].flatten().tolist()}
        greedy={label:ref["free"][1][:-1].reshape(-1,1,1).contiguous()
                for label,ref in (("teacher",teachers),("student",students))}
        del students,teachers
        checked=qualified(v for outcome in proof.values() for v in outcome.values())
        result={"lang":case["lang"],"context":case["context"],"source_id":case["id"] if "id" in case else case["source_id"],
                "parity":proof,"qualified":checked}
        record["cases"].append(result)
        save(args.report/"result.json",record)
        if not checked:
            raise ValueError("A reused exact path changed full BF16 logits, generation ID or cache")
        print("Exact vocabulary parity",case["lang"],case["context"],"192 full-logit positions, 6x28 cache layers",flush=True)
        timings=[]
        for i,order in enumerate((plan["timed_orders"][0],plan["timed_orders"][-1],*plan["timed_orders"])):
            rows={"order":list(order)}
            for role in order:
                kind=role.split("_")[0]
                rows[role]=measure(choose(role),prefix,greedy[kind],None,device)
                if rows[role]["ids"]!=codes[kind]:
                    raise ValueError("Measured path must use the exact original arm's free greedy IDs")
            if i>=plan["warmups"]:
                timings.append(rows)
        medians={r:{m:median(v[r][m] for v in timings) for m in METRICS}for r in ROLES}
        pairs={}
        for a,b in PAIRS:
            pairs[f"{a}_vs_{b}"]={}
            for m in METRICS:
                delta=[100*(r[a][m]/r[b][m]-1) for r in timings]
                pairs[f"{a}_vs_{b}"][m]={"point":median(delta),"ci95":interval(delta,plan["bootstrap"])}
        hidden={role.split("_")[0]:choose(role).model(input_ids=prefix,use_cache=False).last_hidden_state[:,-1:].contiguous()
                for role in ("teacher_native","student_native")}
        dense_prefix=prefix.flatten()[old_input.logical_rows[prefix.flatten()] < old_input.weight.size(0)]
        if not dense_prefix.numel():
            raise ValueError("Expected one actual exact word row in each registered prefix")
        id_exact=dense_prefix[:1].reshape(1,1)
        id_approx=torch.tensor([[plan["compressed_id_probes"][0]]],device=device)
        profile=microbench(heads,old_input,exact_input,hidden,id_exact,id_approx,device)
        result.update({"paired_rounds":timings,"median":medians,"contrasts":pairs,"head_and_embed_microbench":profile,
                       "device_after":gpu_snapshot(device)})
        save(args.report/"result.json",record)
        print("Exact vocabulary timing",case["lang"],case["context"],
              {k:{m:v[m] for m in ("ttft_ms","wall_ms")} for k,v in pairs.items()},flush=True)
    record["within_plus5_request_percent"]={
        f"{a}_vs_{b}":all(r["contrasts"][f"{a}_vs_{b}"]["wall_ms"]["ci95"][1]<=plan["latency_upper_margin_percent"]
                          for r in record["cases"])
        for a,b in (("student_eager","teacher_native"),("student_head_graph","teacher_head_graph"))}
    save(args.report/"result.json",record)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    parser.add_argument("--report",type=Path,default=REPORT)
    args=parser.parse_args()
    args.report.mkdir(exist_ok=True)
    p=freeze(args)
    path=args.report/"protocol.json"
    if path.exists() and read(path)!=p:
        raise ValueError("Changed exact path protocol")
    if not path.exists():
        save(path,p)
    if args.action=="run":
        if (args.report/"result.json").exists():
            raise FileExistsError("Locked timing evidence already exists")
        run(args,p)
