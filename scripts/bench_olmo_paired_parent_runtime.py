"""Benchmark the unchanged rank-384 two-parent OLMo checkpoint on real tail requests."""

import argparse
import gc
from contextlib import nullcontext
from hashlib import sha256 as digest
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import bench_olmo_parent_sparse_prefill as common
from bench_olmo_vocab_tail_embedded_prefill import cache_sha, parity_trace, timing, trace
from bench_olmo_vocab_tail_fused_decode import touch_graph
from bench_qwen15b_compiled_subspace import row_storage
from compression_nll import load_checkpoint
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode
from drydistill.olmo3_fused_dynamic_rollout import CapturedOlmo3FusedDynamicDecode
from drydistill.olmo_paired_parent_runtime import FixedPairedParentInput, PairedParentSparsePrefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from drydistill.qwen_vocab_subspace_runtime import without_eos
from eval_olmo_vocab_tail_sides import read, seal, verify

ROOT = Path("reports/query_compact/olmo3_vocab_paired_parent")
REPORT = ROOT / "exact_runtime"
LOCK, OUT = REPORT / "protocol.json", REPORT / "result.json"
NAMESPACE = "drydistill/olmo3-rank384-two-parent-runtime-v1/"
ARMS = common.ARMS
STEPS = 32


def freeze():
    utility = ROOT / "original_utility/protocol.json"
    passed = ROOT / "original_utility/quality_gate_decisions.json"
    construction = ROOT / "construction.json"
    manifest = ROOT / "plan.json"
    role = "paired_parent_rank384"
    settings, qualified, receipt, plan = (read(p) for p in (utility,passed,construction,manifest))
    verify(manifest,receipt["plan_sha256"])
    if qualified[role]["qualification"]!="pass" or receipt["nonzero_second_gains"]!=21248 or plan["rank"]!=384:
        raise ValueError("Expected exactly the original-utility qualified rank-384 paired vocabulary")
    for k,h in receipt["sha256"].items():
        if settings["frozen_files"][role][k]["sha256"]!=h:
            raise ValueError("Original utility used another checkpoint")
    models = {}
    for name,key,params in (("teacher","teacher",7298011136),("student",role,6849500672)):
        models[name]={"path":settings["model_paths"][key],"params":params,
                      "sha256":{p:x["sha256"] for p,x in settings["frozen_files"][key].items()}}
    tok=Tokenizer.from_file(str(Path(models["student"]["path"])/"tokenizer.json"))
    tails=set(plan["selected_ids"])
    old=read(common.LOCK)
    seen={tuple(x["ids"][:128]) for c in old["cases"].values() for x in (c["sample"],c["seed"])}
    cases={}
    for domain,n,rows in (("c4",128,plan["c4"]["records"]),("pg19",384,read_jsonl(common.PG))):
        samples=[]
        for row in sorted(rows,key=lambda x:digest(f"{NAMESPACE}{domain}/{x['id']}".encode()).digest()):
            ids=row.get("ids") or tok.encode(row["text"],add_special_tokens=False).ids
            if len(ids)<2*n or tuple(ids[:128]) in seen or not any(i in tails for i in ids[:n]):
                continue
            sample={"id":row["id"],"ids":ids[:2*n],
                    "tail_counts":{str(k):sum(t in tails for t in ids[:k]) for k in (n,2*n)}}
            sample["tail_suffix_positions"]=[i for i in range(n,n+STEPS-1) if ids[i] in tails]
            if not sample["tail_suffix_positions"]:
                continue
            samples.append(sample)
            seen.add(tuple(ids[:128]))
            if len(samples)==2:
                break
        if len(samples)!=2:
            raise ValueError(f"Need authentic independent B2 prompts and tail continuations for {domain}")
        cases[domain]={"length":n,"micro_lengths":[n,2*n],"sample":samples[0],"seed":samples[1]}
    source = [Path(__file__),Path(common.__file__),common.LOCK,common.PG,utility,passed,manifest,construction,
              *[Path("src/drydistill")/p for p in ("olmo_paired_parent_runtime.py","olmo_vocab_paired_parent.py",
                "olmo_parent_sparse_prefill.py","olmo3_fused_dynamic_rollout.py","olmo3_embedded_prefill_graph.py")]]
    REPORT.mkdir(parents=True,exist_ok=True)
    return seal(LOCK, {
        **models,"cases":cases,"source_sha256":{str(p):sha256(p) for p in source},"bootstrap":old["bootstrap"],
        "steps":STEPS,"orders":[list(o) for o in common.ORDERS],
        "precision":"Native BF16 versus same-rank exact two-parent at true tail IDs. Keep the BF16 GEMM and the "
                    "two FP32 multiply/add steps uncontracted. Verify native dense/paired full logits, IDs, "
                    "and all prefix and effective final K/V. B2 runs are eager and both lengths unpadded.",
        "timing":"Both vocab B1/B2 microbench paths take the same available CPU data or same resident GPU IDs, "
                 "respectively. Full B1 measures teacher in complete matched graph and native/sparse two-parent "
                 "lookups in identical per-weight body and decode graphs. First ID sync, then bulk return.",
    })


def step_micro(original,wrapped,teacher,case,device,plan):
    # True tail rows from the frozen measured and second document suffixes.
    domain = case["length"]
    exact_ids, tail_ids = [],[]
    for row in (case["sample"],case["seed"]):
        tail_ids.append(row["ids"][row["tail_suffix_positions"][0]])
        exact_ids.append(next(i for i in row["ids"][domain:domain+STEPS-1]
                              if original.tail.logical_rows[i].item() < original.weight.size(0)))
    probes = {
        "b1_exact": (exact_ids[0],), "b1_tail": (tail_ids[0],),
        "b2_exact_exact":tuple(exact_ids),"b2_exact_tail":(exact_ids[0],tail_ids[1]),
        "b2_tail_exact":(tail_ids[0],exact_ids[1]),"b2_tail_tail":tuple(tail_ids),
    }
    evidence={}
    for name, ids in probes.items():
        x=torch.tensor(ids,device=device).reshape(-1,1)
        fn={"teacher":lambda:teacher(x),"parent_native":lambda:original(x),"parent_sparse":lambda:wrapped(x)}
        y,z=fn["parent_native"](),fn["parent_sparse"]()
        item={"ids":ids,"exact":common.equal(y,z),"max_abs":float((y.float()-z.float()).abs().max())}
        if item["exact"]:
            rounds=[]
            for order in common.ORDERS:
                row={}
                for role in order:
                    torch.cuda.synchronize(device)
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start=perf_counter()
                    a.record()
                    for _ in range(16):
                        fn[role]()
                    b.record()
                    b.synchronize()
                    row[role]={"wall_us":(perf_counter()-start)*1e6/16,"cuda_us":a.elapsed_time(b)*1000/16}
                rounds.append(row)
            item.update(rounds=rounds,**common.summarize(rounds,("wall_us","cuda_us"),plan["bootstrap"]))
        evidence[name]=item
    return evidence


def native_trace(model,prefix,suffix,sparse=None,mask=False):
    logits,ids=[],[]
    cache=None
    for step in range(STEPS):
        i = prefix if step==0 else ids[-1] if suffix is None else suffix[step-1]
        extra={"attention_mask":prefix.new_ones((prefix.shape[0],prefix.shape[-1]+step))} if mask else {}
        if step==0 and sparse is not None:
            extra["inputs_embeds"]=sparse()
        else:
            extra["input_ids"]=i
        out=model(**extra,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=out.past_key_values
        logits.append(out.logits)
        ids.append(without_eos(out.logits,model.config.eos_token_id))
        if step==0:
            begin=cache_sha(cache)
    return {"logits":torch.stack(logits).cpu(),"ids":torch.stack(ids).cpu(),
            "prefix_cache":begin,"prefix_length":prefix.shape[-1],
            "final_cache":cache_sha(cache),"final_length":cache.get_seq_length()}


def dual(model,original,wrapped,case,device):
    n=case["length"]
    prefix=common.input_ids((case["sample"],case["seed"]),n)
    gpu=common.upload(prefix,device)
    suffix=torch.tensor([r["ids"][n:n+STEPS-1] for r in (case["sample"],case["seed"])],
                        device=device).T.contiguous().unsqueeze(-1)
    sparse=PairedParentSparsePrefill(original,prefix.shape)
    checked={}
    for mask in (False,True):
        for label,replay in (("forced",suffix),("free",None)):
            model.set_input_embeddings(original)
            baseline=native_trace(model,gpu,replay,mask=mask)
            model.set_input_embeddings(wrapped)
            output=native_trace(model,gpu,replay,lambda:sparse(prefix),mask)
            checked[f"{'explicit' if mask else 'default'}_{label}"]=parity_trace(baseline,output)
    return checked


def matched(model,teacher,original,wrapped,case,device,plan):
    n=case["length"]
    prefix=common.input_ids((case["sample"],),n)
    seed=common.input_ids((case["seed"],),n)
    pg,sg=(common.upload(x,device) for x in (prefix,seed))
    suffix=torch.tensor(case["sample"]["ids"][n:n+STEPS-1],device=device).reshape(-1,1,1)
    sparse=PairedParentSparsePrefill(original,prefix.shape)
    short=common.CompactOlmo3ShortRankPairs(model)
    compact=common.CompactProjectionRuntime(model)
    model.set_input_embeddings(wrapped)
    td,tc=touch_graph(CapturedOlmo3DynamicDecode,teacher,sg,len(suffix))
    sd,sc=touch_graph(CapturedOlmo3FusedDynamicDecode,model,sg,len(suffix),short)
    gt,pc=common.time_of(teacher,nullcontext,sg)
    gs,sp=common.time_of(model,compact.active,sg)

    def graph_sparse(tokens):
        gs.hidden.copy_(sparse(tokens))
        gs.graph.replay()
        return gs.output

    fm={"teacher":lambda tokens:gt(common.upload(tokens,device)),
        "parent_native":lambda tokens:gs(common.upload(tokens,device)),"parent_sparse":graph_sparse}
    proof={}
    for name,cpu,gpu,force in (("forced",prefix,pg,suffix),("foreign_forced",seed,sg,suffix),
                               ("free_reentered",prefix,pg,None)):
        model.set_input_embeddings(original)
        reference=native_trace(model,gpu,force)
        model.set_input_embeddings(wrapped)
        baseline=trace(model,fm["parent_native"],sd,cpu,force)
        candidate=trace(model,fm["parent_sparse"],sd,cpu,force)
        proof[name]={"teacher":parity_trace(native_trace(teacher,gpu,force),trace(teacher,fm["teacher"],td,cpu,force)),
                     "parent_graph":parity_trace(reference,baseline),
                     "parent_sparse_graph":parity_trace(reference,candidate)}
    row={"proof":proof,"capture":{"teacher_decode":tc,"student_decode":sc,"teacher_prefill_ms":pc,
                                 "student_prefill_ms":sp},
         "qualified":all(p["exact"] for conditions in proof.values() for p in conditions.values())}
    if row["qualified"]:
        rounds=[]
        for i,order in enumerate((common.ORDERS[-1],common.ORDERS[-2],*common.ORDERS)):
            sample={"order":list(order)}
            for r in order:
                sample[r]=timing(teacher if r=="teacher" else model,fm[r],td if r=="teacher" else sd,prefix,suffix)
            if sample["parent_native"]["ids"]!=sample["parent_sparse"]["ids"]:
                raise ValueError("Matched complete runtime changed delivered IDs")
            if i>=2:
                rounds.append(sample)
        row["rounds"]=rounds
        row["timing"]=common.summarize(rounds,common.METRICS,plan["bootstrap"])
    return row


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    p=freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    for name in ("teacher","student"):
        for file,h in p[name]["sha256"].items():
            verify(Path(p[name]["path"])/file,h)
    if torch.cuda.mem_get_info(device)[0] < 34*2**30:
        raise RuntimeError("Need 34 GiB for matched teacher/student and graph pools")
    model=load_paired_parent_vocab(Path(p["student"]["path"]),device)
    teacher=load_checkpoint(Path(p["teacher"]["path"]),device)
    original=model.get_input_embeddings()
    wrapped=FixedPairedParentInput(original)
    for m,label in ((model,"student"),(teacher,"teacher")):
        if m.dtype!=torch.bfloat16 or sum(x.numel() for x in m.parameters())!=p[label]["params"]:
            raise ValueError("Unexpected original physical entity")
    result={"protocol_sha256":sha256(LOCK),"gpu_start":common.gpu_snapshot(device),
            "bytes":{"teacher":row_storage(teacher),"student":row_storage(model)},"cases":{}}
    print("verified both BF16 checkpoints", flush=True)
    with olmo_layer_rope(model),olmo_layer_rope(teacher):
        for name,case in p["cases"].items():
            print("start",name,flush=True)
            item={"n":case["length"],"gpu_before":common.gpu_snapshot(device)}
            result["cases"][name]=item
            with patch.object(common,"ParentSparsePrefill",PairedParentSparsePrefill):
                item["prefill"]=common.microbench(teacher.get_input_embeddings(),original,case,device,p)
            item["step"]=step_micro(original,wrapped,teacher.get_input_embeddings(),case,device,p)
            save(OUT,result)
            checks=[q["exact"] for key in ("prefill","step") for q in item[key].values()]
            print(name,"local bitwise",checks,flush=True)
            if all(checks):
                item["b2"]=dual(model,original,wrapped,case,device)
                save(OUT,result)
                print(name,"B2 complete BF16",[(k,x["exact_positions"],x["exact"]) for k,x in item["b2"].items()],flush=True)
                item["b1"]=matched(model,teacher,original,wrapped,case,device,p)
                save(OUT,result)
                print(name,"B1 complete BF16",item["b1"]["qualified"],item["b1"].get("timing",{}).get("median"),flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    result["gpu_final"]=common.gpu_snapshot(device)
    save(OUT,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:2")
    args=parser.parse_args()
    if args.action=="freeze":
        freeze()
    else:
        run(torch.device(args.device))
