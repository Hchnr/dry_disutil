"""Evaluate actual single-row inference and a live 2-to-1 cache continuation."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import audit_olmo32b_spectral_decode as audit
import bench_olmo32b_rank1515_pg19_split_graph as pg
from olmo32b_single_split_decoder import ActiveBatch
from tokenizers import Tokenizer
import torch


CONTEXT = 3584
DOCUMENT = "pg19-test-10762"
SHORT_BUDGET = 8
MIXED = pg.REPORT / pg.ROLE / "pg19_b2_split_decoder" / "protocol.json"


def prefix_record(book_path):
    raw = book_path.read_bytes()
    raw_hash = pg.sha(raw)
    prior = [json.loads(path.read_text())["wiki_pg19_test"] for path in pg.MANIFESTS]
    if any(src["books"][DOCUMENT]["sha256"] != raw_hash for src in prior):
        raise ValueError("The official raw PG-19 book differs from both pinned manifests")
    text = raw.decode("utf-8-sig")
    occupied = sorted((src["books"][DOCUMENT]["character_offset"],
                       src["books"][DOCUMENT]["character_offset"]+src["character_budget"]) for src in prior)
    tokenizer = Tokenizer.from_file(str(pg.CHECKPOINT/"tokenizer.json"))
    left = 8192
    for a,b in (*occupied, (len(text),len(text))):
        if left < a:
            begin = text.find("\n",left,a)+1
            if begin:
                sample = tokenizer.encode(text[begin:min(a,begin+42000)],add_special_tokens=False)
                if len(sample.ids) >= CONTEXT:
                    ids = sample.ids[:CONTEXT]
                    end = begin+sample.offsets[CONTEXT-1][1]
                    if any(max(begin,x)<min(end,y) for x,y in occupied):
                        raise ValueError("The new B1 contents intersect an old scoring excerpt")
                    return {"document":DOCUMENT,"begin":begin,"end_exclusive":end,"prior_intervals":occupied,
                            "source":prior[0]["books"][DOCUMENT]["source"],"raw_sha256":raw_hash,
                            "span_sha256":pg.sha(text[begin:end].encode()),"ids":ids,
                            "ids_sha256":pg.sha(json.dumps(ids,separators=(",",":")).encode())}
        left = max(left,b)
    raise ValueError("No new native-length PG-19 B1 span")


def freeze(folder, book, devices):
    old = json.loads(MIXED.read_text())
    mixed = old["requests"]
    if (old["rank"] != 1515 or old["student_parameters"] != 30_809_070_848 or
            old["delivered_steps"] != audit.resident.STEPS or len(mixed) != 2 or
            any(r["document"] == DOCUMENT for r in mixed)):
        raise ValueError("Use the previously accepted rank-1515 physical configuration and distinct B2 evidence")
    single = prefix_record(book)
    original_runtime = audit.resident.REPORT/"protocol.json"
    if any(DOCUMENT in case["documents"] for case in json.loads(original_runtime.read_text())["requests"]):
        raise ValueError("The B1 book has already supplied a timed runtime request")
    code = (Path(__file__),Path(__file__).with_name("olmo32b_single_split_decoder.py"),MIXED,original_runtime)
    plan = {**old,"requests":[single],"context":CONTEXT,"devices":list(map(str,devices)),
            "primary":"B1 intertoken median and complete real request",
            "mixed":{"source":str(MIXED),"documents":[r["document"] for r in mixed],"ids":[r["ids"] for r in mixed],
                     "shared_decode_deliveries":SHORT_BUDGET,"retained_lane":0,"total_first_lane":audit.resident.STEPS,
                     "scope":"Bytewise continuation on physical B2 and B1 calls, with a native dynamic-cache row selection."},
            "source_sha256":{**old["source_sha256"],**{str(p):audit.experiment.shared.sha256(p) for p in code}}}
    lock = folder/"protocol.json"
    if lock.exists():
        raise ValueError("Use a fresh independent report directory")
    audit.dump(lock,plan)
    return plan


def cache_boundary(cache):
    # DynamicCache replaces the references on batch selection instead of
    # modifying these graphs' previous key and value tensors in place.
    return tuple((layer.keys,layer.values) for layer in cache.layers)


def same_boundary(left,right):
    count = 0
    for pair_a,pair_b in zip(left,right,strict=True):
        for a,b in zip(pair_a,pair_b,strict=True):
            if not a.contiguous().view(torch.uint8).equal(b.contiguous().view(torch.uint8)):
                raise ValueError("At least one pre-selection KV coordinate differs")
            count += a.numel()
    return count


def mixed_request(model, prefix, runtime, use_split):
    original = runtime.counts
    cache = None
    tokens = prefix
    saved, delivered = [], []
    with runtime.active(2,use_split=use_split):
        for _ in range(SHORT_BUDGET):
            step = model(input_ids=tokens,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache = step.past_key_values
            tokens = step.logits[:,-1].argmax(-1,keepdim=True)
            saved.append(step.logits.clone())
            delivered.append(tokens.flatten().tolist())
    old = cache_boundary(cache)
    cache.batch_select_indices(torch.tensor([0],dtype=torch.long))
    tokens = tokens[:1]
    with runtime.active(1,use_split=use_split):
        for _ in range(SHORT_BUDGET,audit.resident.STEPS):
            step = model(input_ids=tokens,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache = step.past_key_values
            tokens = step.logits[:,-1].argmax(-1,keepdim=True)
            saved.append(step.logits.clone())
            delivered.append(tokens.flatten().tolist())
    if cache.get_seq_length() != prefix.shape[1]+audit.resident.STEPS-1 or len(cache.layers) != 64:
        raise ValueError("Native KV continuation did not reach the expected context")
    calls = tuple(x-y for x,y in zip(runtime.counts,original,strict=True))
    large_steps = (SHORT_BUDGET-1)*64
    single_steps = (audit.resident.STEPS-SHORT_BUDGET)*64
    required = ((64,0,0,single_steps,single_steps,large_steps,large_steps) if use_split
                else (64,single_steps,large_steps,0,0,0,0))
    if calls != required:
        raise ValueError(f"Incorrect mixed active-row dispatch {calls}, expected {required}")
    if len(delivered) != audit.resident.STEPS or any(len(row) != (2 if i<SHORT_BUDGET else 1)
                                                    for i,row in enumerate(delivered)):
        raise ValueError("Incorrect physical row count at real host delivery")
    return ({"delivered":delivered,"calls":calls},(saved,cache)),old


@torch.inference_mode()
def run(folder, book, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(folder,book,devices)
    start = perf_counter()
    student = pg.anchors.load(pg.CHECKPOINT,devices)
    print("Accepted rank 1515 student resident",flush=True)
    with patch.object(audit.resident,"SPLIT",(32,)):
        teacher = audit.resident.allocate(pg.SOURCE,devices)
    models = {"student":student,"teacher":teacher}
    receipt = audit.spectral.previous.control.physical_receipt(models,devices)
    receipt["strict_load_seconds"] = perf_counter()-start
    audit.dump(folder/"residency.json",receipt)
    print("Both models resident",flush=True)
    prefix = torch.tensor([plan["requests"][0]["ids"]],device=devices[0])
    mixed = torch.tensor(plan["mixed"]["ids"],device=devices[0])
    with audit.experiment.shared.olmo_layer_rope(student), audit.experiment.shared.olmo_layer_rope(teacher):
        start = perf_counter()
        before = {str(d):torch.cuda.memory_allocated(d) for d in devices}
        runtime = ActiveBatch(student)
        audit.resident.synchronize(devices)
        audit.dump(folder/"setup.json",{"seconds":perf_counter()-start,"resident_delta_bytes":{
            str(d):torch.cuda.memory_allocated(d)-before[str(d)] for d in devices},
            "actual_buffers":{"b1":[list(t.shape) for t in runtime.split[1].blocks[0].before.inputs],
                              "b2":[list(t.shape) for t in runtime.split[2].blocks[0].before.inputs]}})

        def request(role, exact=False):
            current = models[role.split("_",1)[0]]
            old = runtime.counts
            with runtime.active(1,use_split=role=="student_split") if current is student else nullcontext():
                result = audit.resident.stream(current,prefix,devices,audit=exact)
            count = tuple(a-b for a,b in zip(runtime.counts,old,strict=True))
            expected = ((64,0,0,1472,1472,0,0) if role=="student_split" else
                        (64,1472,0,0,0,0,0) if current is student else (0,0,0,0,0,0,0))
            result[0]["calls"] = count
            if count != expected:
                audit.dump(folder/"coverage_failure.json",{"role":role,"coverage":count,"expected":expected})
                raise ValueError("A B1 request was not executed entirely with its actual active batch")
            return result

        native = audit.resident.stream(student,prefix,devices,audit=True)
        ref = request("student_a",exact=True)
        proof = {"student_a_vs_native":audit.resident.check_exact(native,ref)}
        expected = {"student":ref[0]["delivered"]}
        del native
        for arm in ("student_b","student_split"):
            alt = request(arm,exact=True)
            try:
                proof[arm] = audit.resident.check_exact(ref,alt)
            except ValueError as error:
                first = next((i for i,(u,v) in enumerate(zip(ref[1][0],alt[1][0],strict=True))
                              if not u.view(torch.uint8).equal(v.view(torch.uint8))),None)
                audit.dump(folder/"parity_failure.json",{"role":arm,"error":str(error),"first_logits_step":first})
                raise
            del alt
        del ref
        one,two = (request(name,exact=True) for name in ("teacher_a","teacher_b"))
        proof["teacher_b"] = audit.resident.check_exact(one,two)
        expected["teacher"] = one[0]["delivered"]
        del one,two
        audit.dump(folder/"parity.json",proof)
        print("Single-row complete logits/KV/IDs and teacher A/A passed",flush=True)
        baseline, original_boundary = mixed_request(student,mixed,runtime,False)
        candidate, new_boundary = mixed_request(student,mixed,runtime,True)
        audited = audit.resident.check_exact(baseline,candidate)
        audited["pre_selection_b2_kv_elements"] = same_boundary(original_boundary,new_boundary)
        audit.dump(folder/"mixed_parity.json",audited)
        del baseline,candidate,original_boundary,new_boundary
        print("Physical B2-to-B1 continuation passed",flush=True)
        rounds = []
        for order in pg.ORDERS:
            result = {}
            for arm in order:
                result[arm],_ = request(arm)
                if result[arm]["delivered"] != expected[arm.split("_",1)[0]]:
                    raise ValueError("A timed B1 request changed its actual output")
            rounds.append({"order":order,"arms":result})
            audit.dump(folder/"rounds.json",rounds)
            print(len(rounds),{a:round(row["request_ms"],1) for a,row in result.items()},flush=True)
        audit.dump(folder/"result.json",pg.summary(rounds,plan))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--book",type=Path,required=True)
    args = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for gpu in (5,6):
            lease = locks.enter_context((audit.experiment.base.ROOT.parent/f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.output,args.book,[torch.device("cuda:5"),torch.device("cuda:6")])
