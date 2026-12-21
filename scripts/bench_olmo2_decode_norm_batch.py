"""Audit true B2 compact restore and normalization in whole-model CUDA Graphs."""

import argparse
import gc
import os
from contextlib import ExitStack, nullcontext
from hashlib import sha256 as hash_bytes
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from flash_attn import flash_attn_with_kvcache
from tokenizers import Tokenizer

from bench_olmo2_decode_fusion import bitwise
from bench_olmo2_whole_graph import CONTEXT, STEPS, WORKSPACE, checkpoint, freeze as old_freeze
from bench_olmo_bpe_native import gpu_snapshot
from confirm_olmo2_decode_norm import OLD_PLANS, fingerprint, old_ids
from olmo2_physical_qk_alignment import CONTROL, read, seal

from drydistill.compact_decode_norm_batch import CompactDecodeNormBatch
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_decode import Decoder, rotary_tables

ROOT = Path("reports/query_compact/olmo2_decode_norm_b2")
LOCK = ROOT/"protocol.json"
OUT = ROOT/"result.json"
INDEPENDENT = Path("reports/query_compact/olmo2_decode_norm_independent/result.json")
INDEPENDENT_SHA256 = "744e7d04f806e061779a27582d19b58ccda815d3c9a32e9cade5c38f1e106d7a"
SOURCE_PLANS = (*OLD_PLANS,INDEPENDENT.with_name("protocol.json"))
BATCH, ROUNDS, WARMUPS, NEAR_LIMIT = 2, 12, 2, 5.0
MODES = ("joint_reductions","separate_reductions")
ORIGINS = {
    "c4":(Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"),768),
    "pg19":(Path("data/pg19_long/wiki_pg19_validation.jsonl"),1536),
}
NAMESPACE = "drydistill/olmo2-decode-norm-b2/v1/"


def freeze():
    source, old_inputs = old_freeze()
    if sha256(INDEPENDENT) != INDEPENDENT_SHA256 or not read(INDEPENDENT)["precision_gate"]:
        raise ValueError("The preceding exact B1 reference changed")
    ids = set().union(*(set(old_ids(read(path))) for path in SOURCE_PLANS))
    tokenizer = Tokenizer.from_file(str(CONTROL/"tokenizer.json"))
    used_prefixes = {fingerprint(p[:256]) for p,_ in old_inputs.values()}
    inputs, rows = {}, {}
    for cohort,(path,length) in ORIGINS.items():
        docs = list(read_jsonl(path))
        for row in docs:
            if row["id"] in ids:
                used_prefixes.add(fingerprint(tokenizer.encode(row["text"],add_special_tokens=False).ids[:256]))
        ranked = sorted(docs,key=lambda x:hash_bytes(f"{NAMESPACE}{cohort}/{x['id']}".encode()).digest())
        docs_meta, prefix, suffix = [], [], []
        for row in ranked:
            if row["id"] in ids:
                continue
            tokens = tokenizer.encode(row["text"],add_special_tokens=False).ids
            head = fingerprint(tokens[:256])
            if len(tokens)<length+STEPS or length+STEPS>CONTEXT or head in used_prefixes:
                continue
            used_prefixes.add(head)
            prefix.append(tokens[:length])
            suffix.append(tokens[length:length+STEPS])
            docs_meta.append({"id":row["id"],"actual_tokens":len(tokens),"first_256_sha256":head,
                              "prefix_sha256":fingerprint(prefix[-1]),"forced_suffix_sha256":fingerprint(suffix[-1])})
            if len(prefix)==BATCH:
                break
        if len(prefix)!=BATCH:
            raise ValueError(f"Too few previously unused long B2 documents for {cohort}")
        rows[cohort] = {"corpus":str(path),"corpus_sha256":sha256(path),"prefix_tokens":length,"rows":docs_meta}
        inputs[cohort] = prefix,suffix
    specs = (Path(__file__),Path("src/drydistill/compact_decode_norm_batch.py"),
             Path("src/drydistill/compact_decode_norm.py"),Path("src/drydistill/compact_decode_fusion.py"),
             Path("src/drydistill/olmo_decode.py"),Path("scripts/bench_olmo2_whole_graph.py"))
    plan = seal(LOCK, {
        "b1_precision_source_result_sha256":INDEPENDENT_SHA256,
        "source_files":{str(p):sha256(p) for p in specs},"checkpoint_receipts":source["checkpoint_receipts"],
        "previous_input_sources":{str(p):sha256(p) for p in SOURCE_PLANS},"excluded_ids":sorted(ids),
        "new_cases":rows,"batch":BATCH,"decode":STEPS,"capacity":CONTEXT,"rounds":ROUNDS,"warmups":WARMUPS,
        "exactness":"Compare both candidates to the same native compact B2 whole graph. Require bitwise equality of "
                    "64 initial Q/K+RMS tensors containing both actual rows, all 65 full-vocabulary vectors in both rows, "
                    "and both 64-ID independent greedy trajectories, in each cohort.",
        "selection":"Prefer one native mean and rsqrt over both sides and both rows. Benchmark it against the precision-passing "
                    "B2 separate native reductions and the full teacher. If the one-reduction candidate fails, only the exact "
                    "separate-reduction fused candidate is eligible, with the native compact B2 graph as comparison.",
        "targets":"12 rotated rounds each. Same physical rows, model parameters, cache and teacher whole graph. "
                  "Report 95% paired interval upper endpoint of request wall time against +5% in both cohorts.",
        "near_teacher_upper_percent":NEAR_LIMIT,
        "timed_workload":"Each graph processes two truly different document rows, with independent slots and fixed natural suffixes.",
    })
    return plan,source,inputs


class B2Graph(Decoder):
    """Use the original forward math with a two-row fixed-address cache."""

    @torch.inference_mode()
    def __init__(self, model):
        config = model.config
        rotary = model.model.rotary_emb
        self.model,self.device = model,model.device
        self.batch,self.context,self.layer_rope = BATCH,CONTEXT,False
        if (config.model_type!="olmo2" or config._attn_implementation!="sdpa" or rotary.rope_type!="default"
            or float(rotary.attention_scaling)!=1.0 or config.attention_bias or CONTEXT>=config.max_position_embeddings
            or model.training or model.dtype!=torch.bfloat16 or self.device.type!="cuda"):
            raise ValueError("Expected the frozen BF16, full native RoPE model")
        self.attend = flash_attn_with_kvcache
        dim = config.hidden_size//config.num_attention_heads
        self.cache = [torch.empty((2,BATCH,CONTEXT,config.num_key_value_heads,dim),dtype=model.dtype,device=self.device)
                      for _ in model.model.layers]
        self.token = torch.zeros((BATCH,1),device=self.device,dtype=torch.long)
        self.slots = torch.arange(BATCH,device=self.device,dtype=torch.int32)
        self.position = torch.zeros_like(self.slots)
        pos = torch.arange(CONTEXT,device=self.device)[None,:]
        self.rope,self.local_rope = rotary_tables(model,model.model.embed_tokens(self.token[:1]),pos,False)
        stream = torch.cuda.Stream(device=self.device)
        caller = torch.cuda.current_stream(self.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
        caller.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.logits = self.forward(self.token,self.slots,self.position)
            self.output = self.logits.argmax(-1)

    def replay(self, token, pos):
        self.token.copy_(token)
        self.position.copy_(pos)
        self.graph.replay()


def first_inputs(model, decoder, prefix, tok, pos, restore):
    states = {}

    def bind(layer):
        def observe(_module,args):
            states[layer] = args[0].detach().clone()
        return observe

    with restore():
        decoder.prefill(prefix,range(BATCH))
    with ExitStack() as stack:
        for i,layer in enumerate(model.model.layers):
            stack.callback(layer.self_attn.q_proj.register_forward_pre_hook(bind(i)).remove)
        decoder.forward(tok,decoder.slots,pos)
    if len(states) != len(model.model.layers) or any(v.shape[:2]!=(BATCH,1) for v in states.values()):
        raise ValueError("Did not exercise all actual two-row compact projection inputs")
    return states


def probe(runtime, states):
    exact = {}
    for i,pair in enumerate(runtime.pairs):
        hidden = states[i]
        ref, actual = pair.direct(hidden),pair.normalized(hidden)
        exact[str(i+1)] = [bitwise(a,b) for a,b in zip(ref,actual,strict=True)]
    return exact


def forced(decoder,restore,prefix,tokens,positions):
    with restore():
        logits = [decoder.prefill(prefix,range(BATCH)).clone()]
    for token,pos in zip(tokens,positions,strict=True):
        decoder.replay(token,pos)
        logits.append(decoder.logits.clone())
    return torch.stack(logits)


def greedy(decoder,restore,prefix,positions):
    with restore():
        ids = [decoder.prefill(prefix,range(BATCH)).argmax(-1)]
    for pos in positions[:-1]:
        decoder.replay(ids[-1][:,None],pos)
        ids.append(decoder.output.clone())
    return torch.stack(ids).T.tolist()


def measure(decoder,restore,prefix,tokens,positions):
    torch.cuda.synchronize(decoder.device)
    start,mid,end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    wall = perf_counter()
    start.record()
    with restore():
        decoder.prefill(prefix,range(BATCH))
    mid.record()
    for token,pos in zip(tokens,positions,strict=True):
        decoder.replay(token,pos)
    end.record()
    end.synchronize()
    elapsed = (perf_counter()-wall)*1000
    return {"prefill_cuda_ms":start.elapsed_time(mid),"decode_cuda_ms_per_step":mid.elapsed_time(end)/STEPS,
            "request_cuda_ms":start.elapsed_time(end),"request_wall_ms":elapsed,
            "aggregate_output_tokens_per_second":STEPS*BATCH*1000/elapsed}


def compare(rows,baseline):
    rng = np.random.default_rng(20261219)
    ids = rng.integers(len(rows),size=(10000,len(rows)))
    result = {}
    for metric in rows[0]["candidate"]:
        values = {r: np.asarray([row[r][metric] for row in rows]) for r in ("teacher",baseline,"candidate")}
        md = {r: float(np.median(x)) for r,x in values.items()}
        effects = {}
        for ref in ("teacher",baseline):
            draw = 100*(np.median(values["candidate"][ids],axis=1)/np.median(values[ref][ids],axis=1)-1)
            effects[ref] = {"change_percent":100*(md["candidate"]/md[ref]-1),
                            "paired_95_percent":np.quantile(draw,(.025,.975)).tolist()}
        result[metric] = {"medians":md,"candidate_vs":effects}
    return result


def logit_hash(t):
    return hash_bytes(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def run(device):
    fixed,source,cases = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    student = checkpoint("physical",device,source)
    native = B2Graph(student)
    scope = CompactPrefillRows(student).active
    output = {"protocol_sha256":sha256(LOCK),"student_parameters":sum(x.numel() for x in student.parameters()),
              "gpu_initial":gpu_snapshot(device),"modes":{}}
    prepared = {}
    for name,(prefix,suffix) in cases.items():
        tok = torch.tensor(suffix,device=device).T.contiguous().unsqueeze(-1)
        positions = torch.arange(len(prefix[0]),len(prefix[0])+STEPS,device=device,dtype=torch.int32)[:,None]
        positions = positions.expand(STEPS,BATCH).contiguous()
        hidden = first_inputs(student,native,prefix,tok[0],positions[0],scope)
        baseline = forced(native,scope,prefix,tok,positions)
        free_ids = greedy(native,scope,prefix,positions)
        prepared[name] = prefix,tok,positions,hidden,baseline,free_ids
    accepted = {}
    for mode in MODES:
        runtime = CompactDecodeNormBatch(student,joint_reductions=mode=="joint_reductions")
        report = {"cases":{},"extra_runtime_table_bytes":runtime.resident_extra_bytes}
        output["modes"][mode] = report
        passed = True
        for name,(_,_,_,hidden,_,_) in prepared.items():
            check = probe(runtime,hidden)
            success = all(v for pair in check.values() for v in pair)
            passed &= success
            report["cases"][name] = {"layer_normalized_bitwise":check}
            print("B2 normalized probes",mode,name,sum(v for pair in check.values() for v in pair),flush=True)
        if not passed:
            report["stopped_at"] = "layer_probe"
            save(OUT,output)
            continue
        with runtime.active():
            decoder = B2Graph(student)
        for name,(prefix,tok,pos,_,baseline,free_ids) in prepared.items():
            new = forced(decoder,scope,prefix,tok,pos)
            new_free_ids = greedy(decoder,scope,prefix,pos)
            bits = [[bitwise(a,b) for a,b in zip(x,y,strict=True)] for x,y in zip(baseline,new,strict=True)]
            good = all(v for pair in bits for v in pair) and free_ids==new_free_ids
            passed &= good
            report["cases"][name].update(
                exact=good,logits_bitwise_per_position_and_row=bits,baseline_hash=logit_hash(baseline),
                candidate_hash=logit_hash(new),max_absolute_difference=float((baseline.float()-new.float()).abs().max()),
                baseline_free_ids=free_ids,candidate_free_ids=new_free_ids,
            )
            print("B2 whole-step exactness",mode,name,good,sum(v for pair in bits for v in pair),flush=True)
        save(OUT,output)
        if passed:
            accepted[mode] = runtime,decoder
        else:
            report["stopped_at"] = "whole_graph"
            del runtime,decoder
            gc.collect()
            torch.cuda.empty_cache()
    picked = next((m for m in MODES if m in accepted),None)
    output["selected"] = picked
    if picked is None:
        output["gpu_final"] = gpu_snapshot(device)
        save(OUT,output)
        return
    if picked=="joint_reductions" and "separate_reductions" in accepted:
        comparator = "separate_reductions"
        reference = accepted[comparator][1]
    else:
        comparator,reference = "native_compact_b2",native
    output["comparison_arm"] = comparator
    if reference is not native:
        del native
        gc.collect()
        torch.cuda.empty_cache()
    dense = checkpoint("teacher",device,source)
    teacher = B2Graph(dense)
    roles = ("teacher",comparator,"candidate")
    arms = dict(zip(roles,((teacher,nullcontext),(reference,scope),(accepted[picked][1],scope)),strict=True))
    output["timing"] = {}
    for name,(prefix,tok,pos,*_) in prepared.items():
        result = {"gpu_start":gpu_snapshot(device)}
        records = []
        for i in range(-WARMUPS,ROUNDS):
            offset = i%len(roles)
            order = roles[offset:]+roles[:offset]
            row = {r:measure(*arms[r],prefix,tok,pos) for r in order}
            if i>=0:
                records.append(row)
        result.update(rounds=records,paired=compare(records,comparator),gpu_end=gpu_snapshot(device))
        output["timing"][name] = result
        print("B2 timings",name,result["paired"],flush=True)
        save(OUT,output)
    output["teacher_request_upper_le_5_both"] = all(
        data["paired"]["request_wall_ms"]["candidate_vs"]["teacher"]["paired_95_percent"][1] <= NEAR_LIMIT
        for data in output["timing"].values()
    )
    output["gpu_final"] = gpu_snapshot(device)
    save(OUT,output)
    print("completed B2",sha256(OUT),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--device",default="cuda:4")
    options = cli.parse_args()
    torch.set_num_threads(4)
    if options.action=="freeze":
        p,_,_ = freeze()
        print(sha256(LOCK),p["new_cases"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG")==WORKSPACE:
        run(torch.device(options.device))
    else:
        raise ValueError("Use the original CUDA workspace configuration")
