"""Test exact paired energy and row restoration on frozen OLMo 3 B1 requests."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_qk_transfer import (LOCK as BASE_LOCK, RESULT as BASE_RESULT,
                                               METRICS, relative)
from bench_olmo_vocab_tail_sides import qualify
from bench_qwen15b_compiled_subspace import measure, parity, row_storage, wall_token_trace
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import read, seal, verify

from drydistill.compact_olmo3_prefill_pair_restore import CompactOlmo3PrefillPairRestore
from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import SingleTokenSubspaceInput, without_eos

ROOT = BASE_LOCK.parent.with_name("olmo3_vocab_tail_pair_prefill")
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
BASE_LOCK_SHA = "125a68a652167247a847cc94fc2b66f977fa6c5778e0241365565bc93e43333b"
BASE_RESULT_SHA = "53a1e4f0df5aa98038a4e059223782b47b8ee5682629e4bd1dfcdfe144f2098b"
ROLES = ("teacher", "base", "paired")
ROTATIONS = tuple(permutations(ROLES))
REQUEST_ORDERS = ROTATIONS * 2
FIRST_ORDERS = ROTATIONS * 4
PROFILE_ORDERS = ROTATIONS


def freeze():
    verify(BASE_LOCK, BASE_LOCK_SHA)
    verify(BASE_RESULT, BASE_RESULT_SHA)
    parent, evidence = read(BASE_LOCK), read(BASE_RESULT)
    if evidence["protocol_sha256"] != BASE_LOCK_SHA or not all(x["qualified"] for x in evidence["cases"]):
        raise ValueError("Expected exact original vocabulary and compact Q/K runtime")
    sources = [Path(__file__), BASE_LOCK, BASE_RESULT,
               Path("scripts/bench_olmo_vocab_tail_qk_transfer.py"),
               Path("scripts/bench_qwen15b_compiled_subspace.py"),
               Path("src/drydistill/compact_projection_runtime.py"),
               Path("src/drydistill/compact_projection_prefill.py"),
               Path("src/drydistill/compact_olmo3_prefill_pair_restore.py")]
    ROOT.mkdir(parents=True, exist_ok=True)
    return seal(LOCK,{
        "source_sha256": {str(p): sha256(p) for p in sources},
        **{key: parent[key] for key in ("teacher","student","cases","batch","steps_including_first","bootstrap")},
        "request_orders": [list(order) for order in REQUEST_ORDERS],
        "first_orders": [list(order) for order in FIRST_ORDERS],
        "profile_orders": [list(order) for order in PROFILE_ORDERS],
        "candidate": "Original BF16 Q/K linear, separate original FP32 low-rank sums and diagonal products; "
                     "fuse only exact IEEE sqrt, BF16 RTNE and both inverse restorations. Native Q/K RMSNorm, "
                     "SDPA, DynamicCache, vocabulary lookup and the same single-step graphs for both students.",
        "precision": "Check every whole-sequence normalized Q/K tensor, all forced and free outputs and valid "
                     "KV, and reference IDs against the previously audited path. No timings from failed cases.",
        "profiles": "A separate equally marked eager first-token run measures GPU event spans. Per-layer scopes "
                    "are inclusive and can contain dispatch delays or other process scheduling. Real end-to-end "
                    "requests and first-token timings use no layer markers.",
    })


def bitwise(a, b):
    return a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape and         torch.equal(a.view(torch.int16), b.view(torch.int16))


@contextmanager
def stacked_decode(runtime, paired):
    with runtime.decoder.active(), paired.active():
        yield


def normalized_qk(model, scope, prefix):
    values = {}

    def capture(key):
        def store(_module, _args, output):
            values[key] = output.clone()
        return store

    with ExitStack() as stack:
        stack.enter_context(scope())
        for i, layer in enumerate(model.model.layers):
            for label, norm in (("q",layer.self_attn.q_norm),("k",layer.self_attn.k_norm)):
                key = f"{i + 1}/{label}"
                stack.callback(norm.register_forward_hook(capture(key)).remove)
        result = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
    return values, result.logits


def first_token(model, prefix):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize(model.device)
    begin = perf_counter()
    start.record()
    result = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
    token = without_eos(result.logits, model.config.eos_token_id)
    end.record()
    first = token.item()
    return {"ttft_ms": (perf_counter()-begin)*1000,"ttft_cuda_ms":start.elapsed_time(end),"first_id":first}


def stage_prefill(model, scope, prefix):
    events = {}

    def attach(stack, name, module, *, post=False):
        event = torch.cuda.Event(enable_timing=True)
        events[name] = event

        def hook(*unused):
            event.record()

        register = module.register_forward_hook if post else module.register_forward_pre_hook
        stack.callback(register(hook).remove)

    with ExitStack() as stack:
        stack.enter_context(scope())
        attach(stack, "embed_start", model.get_input_embeddings())
        attach(stack, "embed_end", model.get_input_embeddings(), post=True)
        for i, layer in enumerate(model.model.layers):
            for name, module in (("q",layer.self_attn.q_proj),("v",layer.self_attn.v_proj),("ffn",layer.mlp)):
                attach(stack,(i,name),module)
        attach(stack,"final_norm",model.model.norm)
        answer = first_token(model, prefix)

    def duration(a,b):
        return events[a].elapsed_time(events[b])

    phases = {
        "embedding": duration("embed_start","embed_end"),
        "after_embedding_before_q": duration("embed_end",(0,"q")),
        "qk": sum(duration((i,"q"),(i,"v")) for i in range(32)),
        "attention_other": sum(duration((i,"v"),(i,"ffn")) for i in range(32)),
        "ffn": sum(duration((i,"ffn"),(i+1,"q") if i < 31 else "final_norm") for i in range(32)),
    }
    answer.update(phases)
    return answer


def statistics(rows, fields, conf):
    return {
        "median": {role:{metric:median(row[role][metric] for row in rows) for metric in fields} for role in ROLES},
        "contrasts": {f"{b}_vs_{a}": {metric:relative(rows,b,a,metric,conf) for metric in fields}
                      for b,a in (("base","teacher"),("paired","teacher"),("paired","base"))},
    }


def take_rows(models, scopes, prefix, suffix, orders):
    rows = []
    for order in orders:
        row = {"order":list(order)}
        for role in order:
            m = models[role]
            with scopes[role]():
                row[role] = (first_token(m,prefix) if suffix is None else measure(m,prefix,suffix,None,m.device))
        field = "first_id" if suffix is None else "ids"
        if row["base"][field] != row["paired"][field]:
            raise ValueError("Output delivery differs during timing")
        rows.append(row)
    return rows


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan = freeze()
    source = read(BASE_RESULT)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    record = {"protocol_sha256":sha256(LOCK),"gpu_start":gpu_snapshot(device),"cases":[]}
    for role in ("student","teacher"):
        for name, digest in plan[role]["sha256"].items():
            verify(Path(plan[role]["path"])/name,digest)
    if torch.cuda.mem_get_info(device)[0] < 30 * 2**30:
        raise RuntimeError("Need 30 GiB free for two resident BF16 checkpoints and native caches")
    student = load_vocab_tail(Path(plan["student"]["path"]),device)
    student.set_input_embeddings(SingleTokenSubspaceInput(student.get_input_embeddings()))
    base = CompactProjectionRuntime(student)
    with base.decoder.active():
        paired = CompactOlmo3PrefillPairRestore(student)
    paired_scope = lambda: stacked_decode(base,paired)
    print("verified student",len(paired.pairs),"prefill pairs,",len(base.decoder.replays),"shared decode graphs",flush=True)
    teacher = load_checkpoint(Path(plan["teacher"]["path"]),device)
    models = {"teacher":teacher,"base":student,"paired":student}
    scopes = {"teacher":nullcontext,"base":base.active,"paired":paired_scope}
    for label, model in (("teacher",teacher),("student",student)):
        if model.dtype != torch.bfloat16 or sum(v.numel() for v in model.parameters()) != plan[label]["params"]:
            raise ValueError("Unexpected physical weights or dtype")
    record["storage_bytes"] = {"teacher":row_storage(teacher),"student":row_storage(student)}
    with ExitStack() as stack:
        for model in (teacher,student):
            stack.enter_context(olmo_layer_rope(model))
        for case, old in zip(plan["cases"],source["cases"],strict=True):
            size = case["context"]
            prefix = torch.tensor(case["ids"][:size],device=device)[None]
            suffix = torch.tensor(case["ids"][size:],device=device).reshape(-1,1,1)
            if len(suffix) != plan["steps_including_first"] - 1:
                raise ValueError("Wrong frozen suffix length")
            row = {"id":case["id"],"context":size,"gpu_before":gpu_snapshot(device),"parity":{}}
            record["cases"].append(row)
            original, logits = normalized_qk(student,base.active,prefix)
            restored, other_logits = normalized_qk(student,paired_scope,prefix)
            row["normalized_qk_exact"] = {key:bitwise(a,restored[key]) for key,a in original.items()}
            row["first_logits_exact"] = bitwise(logits,other_logits)
            del original,restored,logits,other_logits
            for policy, forced in (("forced",suffix),("free",None)):
                with base.active():
                    reference = wall_token_trace(student,prefix,forced)
                with paired_scope():
                    candidate = wall_token_trace(student,prefix,forced)
                proof = parity(reference,candidate)
                proof["reference_ids_match_archive"] = (case["id"] == old["id"]
                    and proof["native_ids"] == old["parity"][policy]["optimized_ids"])
                row["parity"][policy] = proof
                del reference,candidate
            row["qualified"] = (len(row["normalized_qk_exact"]) == 64 and row["first_logits_exact"]
                and all(row["normalized_qk_exact"].values())
                and all(qualify(x) and x["reference_ids_match_archive"] for x in row["parity"].values()))
            save(OUT,record)
            print("gate",case["id"],sum(row["normalized_qk_exact"].values()),row["qualified"],flush=True)
            if not row["qualified"]:
                continue
            take_rows(models,scopes,prefix,None,ROTATIONS[:2])
            row["first_rows"] = take_rows(models,scopes,prefix,None,FIRST_ORDERS)
            row["first"] = statistics(row["first_rows"],("ttft_ms","ttft_cuda_ms"),plan["bootstrap"])
            print("first",case["id"],row["first"]["contrasts"]["paired_vs_base"],flush=True)
            row["profile_rows"] = [{role:stage_prefill(models[role],scopes[role],prefix) for role in order}
                                   for order in PROFILE_ORDERS]
            fields = ("embedding","after_embedding_before_q","qk","attention_other","ffn","ttft_cuda_ms")
            row["profile"] = statistics(row["profile_rows"],fields,plan["bootstrap"])
            save(OUT,record)
            take_rows(models,scopes,prefix,suffix,ROTATIONS[-2:])
            row["request_rows"] = take_rows(models,scopes,prefix,suffix,REQUEST_ORDERS)
            row["request"] = statistics(row["request_rows"],METRICS,plan["bootstrap"])
            row["gpu_after"] = gpu_snapshot(device)
            save(OUT,record)
            print("request",case["id"],row["request"]["contrasts"]["paired_vs_base"]["wall_ms"],flush=True)
    record["gpu_final"] = gpu_snapshot(device)
    save(OUT,record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--device",default="cuda:2")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(torch.device(args.device))
