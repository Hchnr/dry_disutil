"""Transfer unchanged Qwen exact B1/B2 vocabulary routes to the rank-128 repair."""

import argparse
import csv
import json
import unicodedata
from hashlib import sha256 as digest
from itertools import permutations
from pathlib import Path
from statistics import median

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, measure as measure1, parity, row_storage, wall_token_trace
from bench_qwen15b_late_ffn_exact_batch2 import measure as measure2, trace as trace2
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_batch2_runtime import BatchTwoSubspaceInput, BatchTwoSubspaceOutput
from drydistill.qwen_vocab_subspace import restore_subspace_vocabulary
from drydistill.qwen_vocab_subspace_runtime import (
    CapturedLastOnlyOutput, LastOnlySubspaceOutput, SingleTokenSubspaceInput, without_eos,
)
from scripts.ifeval_run import verify

ROOT = Path("reports/query_compact/qwen15b_rank128_script_repair")
PREVIOUS = ROOT.with_name("qwen15b_late_ffn_exchange") / "exact_vocabulary_batch2"
UTILITY = ROOT / "original_utility_supplement"
ARM = "rank128_lexical_exact_repair"
ANCHOR = "rank432_late_ffn_restored"
REPAIR = Path("/tmp/dry_disutil_20261218/qwen15b_rank128_script_repair") / ARM
REPORT = ROOT / "exact_native_runtime"
LOCK, OUT = REPORT / "protocol.json", REPORT / "result.json"
ROLES = ("teacher","anchor","repair")
ORDERS=tuple(permutations(ROLES))
NAMESPACE="drydistill/qwen-rank128-repair-native-probe-v1/"


def read(path):
    return json.loads(Path(path).read_text())


def script(text):
    letters=[unicodedata.name(c,"") for c in text if c.isalpha()]
    return {label for label,prefixes in {
        "arabic":("ARABIC",),"cyrillic":("CYRILLIC",),
        "cjk":("CJK","HIRAGANA","KATAKANA","HANGUL"),
    }.items() if any(any(n.startswith(p) for p in prefixes) for n in letters)}


def choose_probes(mapping, protected):
    tok=Tokenizer.from_file(str(REPAIR/"tokenizer.json"))
    bound=mapping["physical_size"]
    rows=mapping["tail_to_prototype"]
    encoded_size=tok.get_vocab_size(with_added_tokens=True)
    low=[i for i,p in enumerate(rows) if p>=bound and i<encoded_size]
    order=sorted(low,key=lambda i:digest(f"{NAMESPACE}{i}".encode()).digest())
    chosen={}
    for token in order:
        text=tok.decode([token],skip_special_tokens=False)
        labels=script(text)-chosen.keys()
        if not labels or "\ufffd" in text or tok.encode(text,add_special_tokens=False).ids!=[token]:
            continue
        for label in labels:
            chosen[label]={"id":token,"text":text,"physical":rows[token],"rank_row":rows[token]-bound}
        if len(chosen)==3:
            break
    if len(chosen)!=3:
        raise ValueError("Expected genuinely encodable remaining low-rank Arabic, Cyrillic and CJK probes")
    exact={}
    for row in protected:
        token=int(row["representative_logical_id"])
        label=row["group"]
        text=tok.decode([token],skip_special_tokens=False)
        if label in ("ar","ru") and label not in exact and tok.encode(text,add_special_tokens=False).ids==[token]:
            exact[label]={"id":token,"text":text,"physical":rows[token]}
    if len(exact)!=2 or any(p["physical"]>=bound for p in exact.values()):
        raise ValueError("Expected genuinely encodable repaired exact Arabic/Cyrillic rows")
    return {"low_rank":chosen,"restored_exact":exact}


def freeze():
    old=read(PREVIOUS/"protocol.json")
    evidence=read(PREVIOUS/"result.json")
    base=read(ROOT/"construction.json")
    quality=read(UTILITY/"general_quality/quality_gate_decisions.json")
    strict=read(ROOT/"confirmation/decisions.json")
    if (evidence["protocol_sha256"]!=sha256(PREVIOUS/"protocol.json") or len(evidence["cases"])!=2
            or quality[ARM]["qualification"]!="pass" or strict["formal_original_open"]
            or base["parameters"]!=1497373952 or old["steps"]!=GENERATED):
        raise ValueError("Expected prior exact B2, qualified original utility and separate strict failure")
    path=ROOT/"protected_rows.csv"
    if sha256(path)!=base["protected_rows_sha256"]:
        raise ValueError("Frozen 400 exact rows changed")
    with path.open() as f:
        rows=list(csv.DictReader(f))
    mapping=read(REPAIR/"mapping.json")
    if base["rank"]!=128 or base["restored_exact_rows"]!=400 or len(rows)!=400 or mapping["subspace_rank"]!=128:
        raise ValueError("Unexpected physical repair shape")
    ids=[int(row["representative_logical_id"]) for row in rows]
    physical=[mapping["tail_to_prototype"][i] for i in ids]
    maximum=mapping["physical_size"]
    if len(set(physical))!=400 or set(physical)!=set(range(maximum-400,maximum)):
        raise ValueError("Expected exactly the 400 appended exact physical rows")
    files=[Path(__file__),PREVIOUS/"protocol.json",PREVIOUS/"result.json",ROOT/"construction.json",
           UTILITY/"general_quality/quality_gate_decisions.json",ROOT/"confirmation/decisions.json",path,
           Path("src/drydistill/qwen_vocab_subspace_runtime.py"),Path("src/drydistill/qwen_vocab_batch2_runtime.py"),
           Path("src/drydistill/qwen_vocab_subspace.py"),Path("scripts/bench_qwen15b_late_ffn_exact_batch2.py"),
           Path("scripts/bench_qwen15b_compiled_subspace.py")]
    contract={
        "sources_sha256":{str(p):sha256(p) for p in files},"cases":old["cases"],
        "models":{"teacher":old["checkpoints"]["teacher"],"anchor":old["checkpoints"][ANCHOR],
                  "repair":{"path":str(REPAIR),"parameters":base["parameters"],"sha256":base["files"][ARM]}},
        "bootstrap":old["bootstrap"],"orders":[list(o) for o in ORDERS],"warmup":2,
        "restored_logical_ids":ids,"restored_teacher_prototype_ids":[int(row["old_prototype_id"]) for row in rows],
        "probes":choose_probes(mapping,rows),
        "quality_scope":"Passed separate original 60-document WikiText-2 and 14,256-item general utility. "
                        "Failed earlier strict cross-language/C4 qualification; runtime parity cannot change it.",
        "b1":"Take English row at 64 and Russian row at 320 from established genuine request pairs. "
             "Apply identical CapturedLastOnlyOutput to teacher/anchor/repair; compact arms additionally use existing "
             "single-token lookup and exact output merge. If a head capture breaks parity, fall back all arms "
             "to eager exact vocabulary only after that eager route separately passes.",
        "b2":"True simultaneous paired English/Russian requests from pinned prior 64/320. Use native BF16 SDPA "
             "and DynamicCache. Both compressed arms reuse unchanged B2 exact lookup and merge. Verify full "
             "logits/IDs/all occupied KV, forced/free, default and explicit all-one masks.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        if contract!=read(LOCK):
            raise ValueError("Changed registered deployment contract")
    else:
        save(LOCK,contract)
    return contract


def qualified(p,steps):
    return (p["positions"]==p["bitwise_positions"]==steps and p["same_ids"]
            and p["same_final_cache_layers"]==p["total_cache_layers"]==28)


def direct_two(model,prefix,token):
    # Preserve the original native first-token and next token fields for B1 probe.
    a=model(input_ids=prefix,logits_to_keep=1,use_cache=True)
    b=model(input_ids=token,logits_to_keep=1,use_cache=True,past_key_values=a.past_key_values)
    logits=torch.stack((a.logits,b.logits))
    ids=torch.stack(tuple(without_eos(x,model.config.eos_token_id) for x in logits))
    return logits,ids,b.past_key_values


def steady_stats(rows,metrics,boot):
    return {
        "median":{r:{k:median(x[r][k] for x in rows) for k in metrics} for r in ROLES},
        "contrasts":{f"{a}_vs_{b}":{k:relative(rows,a,b,k,boot) for k in metrics}
                     for a,b in (("anchor","teacher"),("repair","teacher"),("repair","anchor"))},
    }


def relative(rows,a,b,k,boot):
    d=[100*(x[a][k]/x[b][k]-1) for x in rows]
    return {"point":median(d),"ci95":interval(d,boot)}


def speed(choose,prefix,greedy,ids,measure,metrics,boot):
    records=[]
    for i,order in enumerate((ORDERS[0],ORDERS[-1],*ORDERS)):
        row={"order":list(order)}
        for r in order:
            row[r]=measure(choose(r),prefix,greedy[r])
            if row[r]["ids"]!=ids[r]:
                raise ValueError("Matched runtime changed original greedy predictions in timing")
        if i>=2:
            records.append(row)
    return {"rounds":records,**steady_stats(records,metrics,boot)}


def install(model,inp,head):
    model.set_input_embeddings(inp)
    model.set_output_embeddings(head)
    return model


def b1_case(models,plain,eager,heads,case,device,boot):
    n=case["context"]
    i=0 if n==64 else 1
    seq=case["request_ids"][i]
    prefix=torch.tensor(seq[:n],device=device)[None]
    suffix=torch.tensor(seq[n:],device=device).reshape(-1,1,1)
    proofs,free_ids,forced_ids={}, {},{}
    fast={r:(eager[r][0],heads[r]) for r in ROLES}
    for r in ROLES:
        m=models[r]
        p={}
        for key,inputs in (("forced",suffix),("free",None)):
            native=wall_token_trace(install(m,*plain[r]),prefix,inputs)
            if key=="free":
                free_ids[r]=native[1].flatten().tolist()
                forced_ids[r]=native[1][:-1].contiguous()
            for name,modules in (("eager",eager[r]),("head_graph",fast[r])):
                p[f"{name}_{key}"]=parity(native,wall_token_trace(install(m,*modules),prefix,inputs))
        proofs[r]=p
    row={"batch":1,"context":n,"documents":[case["documents"][i]],"proof":proofs}
    graph_ok=all(qualified(x,GENERATED) for p in proofs.values() for k,x in p.items() if k.startswith("head_graph"))
    eager_ok=all(qualified(x,GENERATED) for p in proofs.values() for k,x in p.items() if k.startswith("eager"))
    chosen=fast if graph_ok else eager
    row.update(qualified=graph_ok or eager_ok,mode="matched_head_graph" if graph_ok else "matched_eager")
    if row["qualified"]:
        route=lambda r:install(models[r],*chosen[r])
        fields=("ttft_ms","decode_ms_per_token","wall_ms","ttft_cuda_ms","cuda_ms")
        row["timing"]=speed(route,prefix,forced_ids,free_ids,lambda m,p,t:measure1(m,p,t,None,device),fields,boot)
    return row


def b2_case(models,plain,fast,case,device,boot):
    n=case["context"]
    prefix=torch.tensor([row[:n] for row in case["request_ids"]],device=device)
    forced=torch.tensor([row[n:] for row in case["request_ids"]],device=device).T.contiguous().unsqueeze(-1)
    proofs,free_ids,forced_ids={}, {},{}
    for r in ROLES:
        model=models[r]
        p={}
        # The dense arm uses the same original SDPA path; check explicit versus default as a native control.
        if r=="teacher":
            native=trace2(model,prefix)
            free_ids[r]=native[1].flatten().tolist()
            forced_ids[r]=native[1][:-1].contiguous()
            p["native_repeat"]=parity(native,trace2(model,prefix))
        else:
            for mask in (False,True):
                for policy,suffix in (("forced",forced),("free",None)):
                    native=trace2(install(model,*plain[r]),prefix,suffix,mask)
                    if not mask and policy=="free":
                        free_ids[r]=native[1].flatten().tolist()
                        forced_ids[r]=native[1][:-1].contiguous()
                    choice=trace2(install(model,*fast[r]),prefix,suffix,mask)
                    p[f"{'explicit' if mask else 'native'}_{policy}"]=parity(native,choice)
        proofs[r]=p
    row={"batch":2,"context":n,"documents":case["documents"],"proof":proofs,
         "qualified":all(qualified(q,GENERATED) for d in proofs.values() for q in d.values())}
    if row["qualified"]:
        route=lambda r:install(models[r],*fast[r])
        fields=("ttft_ms","decode_ms_per_step","wall_ms","ttft_cuda_ms","cuda_ms")
        row["timing"]=speed(route,prefix,forced_ids,free_ids,lambda m,p,t:measure2(m,p,t,device),fields,boot)
    return row


def physical_audit(models,plan):
    t=models["teacher"].get_input_embeddings().weight
    s=models["repair"].get_input_embeddings()
    h=models["repair"].lm_head
    anchor=models["anchor"].get_input_embeddings()
    ids=s.logical_rows.new_tensor(plan["restored_logical_ids"])
    # Teacher stores logical rows; old_prototype_id is from its deduplicated table.
    true=(s.weight[s.logical_rows[ids]].view(torch.int16)==t[ids].view(torch.int16)).all(1)
    if (s.weight is not h.weight or s.basis is not h.basis or s.coefficients is not h.coefficients
            or true.sum().item()!=400 or s.basis.shape[0]!=128 or s.coefficients.shape[0]!=25170
            or anchor.basis.shape[0]!=432):
        raise ValueError("Wrong repaired exact BF16 rows, tied residuals or anchor layout")
    return {"repair_exact_rows_bitwise_to_teacher":int(true.sum()),"repair_rank":s.basis.shape[0],
            "repair_remaining_low_rows":s.coefficients.shape[0],"anchor_rank":anchor.basis.shape[0],
            "logical_vocab":s.logical_rows.numel(),"repair_exact_prototypes":s.weight.shape[0]}


def token_probes(model,plain,eager,batch2,plan,device):
    r=plan["probes"]
    short=plan["cases"][0]
    prefix=torch.tensor([s[:short["context"]] for s in short["request_ids"]],device=device)
    records={"b1":{},"b2":{}}
    module=plain[0]
    cases={k:v["id"] for group in r.values() for k,v in group.items()}
    for lang,id_ in cases.items():
        token=torch.tensor([[id_]],device=device)
        e=module(token).view(torch.int16).equal(eager[0](token).view(torch.int16))
        p=parity(direct_two(install(model,*plain),prefix[:1],token),
                 direct_two(install(model,*eager),prefix[:1],token))
        records["b1"][lang]={"id":id_,"exact_input":e,"proof":p}
    for name,keys in {"exact_exact":("ar","ru"),"exact_low":("ar","cyrillic"),
                      "low_exact":("arabic","ru"),"low_low":("cjk","cyrillic")}.items():
        values=[cases[k] for k in keys]
        token=torch.tensor(values,device=device).view(2,1)
        e=module(token).view(torch.int16).equal(batch2[0](token).view(torch.int16))
        p=parity(trace2(install(model,*plain),prefix,token[None],steps=2),
                 trace2(install(model,*batch2),prefix,token[None],steps=2))
        records["b2"][name]={"ids":values,"exact_input":e,"proof":p}
    records["qualified"]=all(x["exact_input"] and qualified(x["proof"],2)
                             for q in ("b1","b2") for x in records[q].values())
    return records


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan=freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    models={}
    for role in ROLES:
        m=plan["models"][role]
        path=Path(m["path"])
        for name,value in m["sha256"].items():
            verify(path/name,value)
        obj=load_checkpoint(path,device)
        if role!="teacher":
            obj=restore_subspace_vocabulary(obj,path)
        if obj.dtype!=torch.bfloat16 or obj.config.vocab_size!=151936 or sum(p.numel() for p in obj.parameters())!=m["parameters"]:
            raise ValueError("Unexpected native BF16 vocabulary model")
        models[role]=obj
    evidence={"protocol_sha256":sha256(LOCK),"device_before":gpu_snapshot(device),
              "physical":physical_audit(models,plan),"cases":[],
              "storage_bytes":{r:row_storage(m) for r,m in models.items()}}
    plain={r:(m.get_input_embeddings(),m.lm_head) for r,m in models.items()}
    eager={r:plain[r] if r=="teacher" else
           (SingleTokenSubspaceInput(plain[r][0]),LastOnlySubspaceOutput(plain[r][1])) for r in ROLES}
    batch2={r:plain[r] if r=="teacher" else
            (BatchTwoSubspaceInput(plain[r][0]),BatchTwoSubspaceOutput(plain[r][1])) for r in ROLES}
    heads={r:CapturedLastOnlyOutput(x[1]) for r,x in eager.items()}
    evidence["probe_tokens"]=token_probes(models["repair"],plain["repair"],eager["repair"],batch2["repair"],plan,device)
    save(OUT,evidence)
    print("weights and probes",evidence["physical"],evidence["probe_tokens"]["qualified"],flush=True)
    if not evidence["probe_tokens"]["qualified"]:
        return
    for case in plan["cases"]:
        for batch in (2,1):
            row=(b2_case(models,plain,batch2,case,device,plan["bootstrap"]) if batch==2 else
                 b1_case(models,plain,eager,heads,case,device,plan["bootstrap"]))
            evidence["cases"].append(row)
            save(OUT,evidence)
            print("case",batch,case["context"],row["qualified"],row.get("mode","native_b2"),
                  {r:v["wall_ms"] for r,v in row.get("timing",{}).get("median",{}).items()},flush=True)
    evidence["device_after"]=gpu_snapshot(device)
    save(OUT,evidence)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:2")
    args=parser.parse_args()
    if args.action=="freeze":
        freeze()
    else:
        run(torch.device(args.device))
