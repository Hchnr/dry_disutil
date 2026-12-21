"""Freeze and compare exact buffered B2 execution for OLMo 3 FFN128 and dense."""

import argparse
import gc
import os
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from bench_olmo2_decode_fusion import bitwise
from bench_olmo_bpe_native import gpu_snapshot
from tokenizers import Tokenizer

from drydistill.compact_olmo3_b2 import CompactOlmo3B2Pairs, Olmo3B2Decoder
from drydistill.eval_data import read_jsonl
from drydistill.olmo3_b2_buffered import BufferedB2Decode, FixedFlashB2Prefill
from scripts import bench_fused_qk_ffn_compact_norm as loader
from scripts import bench_fused_qk_ffn_native as base
from scripts import bench_fused_qk_ffn_short_rank as stats
from scripts import confirm_fused_qk_ffn_prefill_rms as b1
from scripts import confirm_fused_qk_ffn_short_rank as older
from scripts import confirm_olmo3_ffn128_b2 as b2
from scripts.confirm_olmo2_decode_norm import fingerprint, old_ids
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = b2.ROOT.parent / "math_delta_path_ffn128_b2_buffered"
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
PRIOR_SHA = "fdfdd6bef78a1b74cf7352d452a64c956aa92c6aca4772619231063f88291bdf"
NAMESPACE = "drydistill/olmo3-ffn128-buffered-b2-v1/"
LENGTHS = {"c4":704,"pg19":1024}
CONTEXT, STEPS = 1088, 64
ROLES = ("dense_host", "dense_buffered", "ffn128_host", "ffn128_buffered")
ROTATIONS = [ROLES[i:] + ROLES[:i] for i in range(len(ROLES))]
ORDERS = [order for r in ROTATIONS for order in (r, r[::-1])] * 2


def freeze():
    prior, _ = b2.freeze()
    verify(b2.OUT, PRIOR_SHA)
    tested = read_json(b2.OUT)
    if tested["protocol_sha256"] != sha(b2.LOCK) or tested["selected_mode"] != b2.MODES[0]:
        raise ValueError("Expected the original B2 exact short-rank runtime")
    archived = [read_json(path) for path in (older.LOCK, b1.LOCK, b2.LOCK)]
    used = set().union(*(set(old_ids(value)) for value in archived))
    heads = set(archived[0]["excluded_first_256_sha256"]) | set(archived[1]["excluded_first_256_sha256"])
    heads.update(x["first_256_sha256"] for x in archived[1]["independent_cases"].values())
    heads.update(r["first_256_sha256"] for v in prior["cases"].values() for r in v["rows"])
    token_files = {r:base.PATHS[r]/"tokenizer.json" for r in ("dense","ffn128")}
    tok = {r:Tokenizer.from_file(str(p)) for r,p in token_files.items()}
    cases, work = {}, {}
    for name, length in LENGTHS.items():
        corpus = base.CORPUS[name][0]
        n = length + STEPS
        if n > CONTEXT:
            raise ValueError("Input exceeds the original Flash bound")
        ordered = sorted(read_jsonl(corpus), key=lambda r:sha256((NAMESPACE+name+"/"+r["id"]).encode()).digest())
        prompts, tails, records = [], [], []
        for row in ordered:
            if row["id"] in used:
                continue
            ids = tok["ffn128"].encode(row["text"],add_special_tokens=False).ids
            head = fingerprint(ids[:256])
            if len(ids)<n or head in heads:
                continue
            if tok["dense"].encode(row["text"],add_special_tokens=False).ids[:n] != ids[:n]:
                raise ValueError("Dense and FFN128 tokenizers differ")
            prompts.append(ids[:length])
            tails.append(ids[length:n])
            records.append({"id":row["id"], "first_256_sha256":head, "prefix_sha256":fingerprint(prompts[-1]),
                            "suffix_sha256":fingerprint(tails[-1])})
            used.add(row["id"])
            heads.add(head)
            if len(prompts) == 2:
                break
        if len(prompts) != 2:
            raise ValueError("Need two independently untimed documents in each cohort")
        cases[name] = {"corpus":str(corpus),"sha256":sha(corpus),"rows":records,"tokens_per_row":length}
        work[name] = prompts,tails
    sources = [Path(__file__),Path("src/drydistill/olmo3_b2_buffered.py"), b2.LOCK,b2.OUT,
               Path("src/drydistill/compact_olmo3_b2.py"),*token_files.values()]
    lock = base.seal(LOCK,{
        "source_sha256":{str(p):sha(p) for p in sources}, "checkpoints":prior["checkpoints"], "cases":cases,
        "namespace":NAMESPACE,"batch":2,"context_cache":CONTEXT,"decode_steps":STEPS,
        "arms":list(ROLES),"orders":[list(o) for o in ORDERS],
        "policy":"Apply the same fixed prefill capture and device-buffered tail to both models. The initial "
                 "ID is returned to the host at the first-token boundary; all 64 tail IDs are returned once. "
                 "Use original in-place Flash KV and original whole-layer step graph for all four arms.",
        "precision":"The student original and optimized B2 paths must agree at both widths. For each weight "
                    "checkpoint require identical populated KV bytes immediately after prefill, all prefill and "
                    "64 forced BF16 logit vectors in both rows, and true free greedy IDs on the device-fed graph. "
                    "If either fixed prefill graph fails for a batch, both arms use their eager prefill with device "
                    "buffering. No policy choice uses speed.",
        "timing":"Fixed 16 same-device paired rounds on predetermined two-row natural forced trajectories, "
                 "with one warm round per batch. All sequential arms overwrite the same fixed KV storage. "
                 "Capture each length separately. Retain capture/setup memory, steady peak, wall and CUDA "
                 "time, first response through host ID, and throughput of the 128 delivered tail IDs.",
        "primary":"Buffered FFN128 vs identically buffered dense whole-request wall median, paired 95% "
                  "interval <= +5% upper bound in both batches.",
    })
    return lock, work


def prefill(decoder, scope, fixed, prefixes):
    if fixed is not None:
        return fixed(torch.tensor(prefixes, dtype=torch.long))
    with scope():
        logits = decoder.prefill(prefixes, range(2))
    return logits, logits.argmax(-1)


def cache_sha(decoder, length):
    digest = sha256()
    for layer in decoder.cache:
        tensor = layer[:, :, :length].contiguous().view(torch.int16).cpu()
        digest.update(memoryview(tensor.numpy()))
    return digest.hexdigest()


def suffix_tensor(suffixes):
    return torch.tensor(suffixes, dtype=torch.long).T.contiguous().unsqueeze(-1)


def buffered_readout(decoder, scope, fixed, buffer, prefixes, suffixes):
    first_logits, first_ids = prefill(decoder, scope, fixed, prefixes)
    first_logits = first_logits.clone()
    buffer.load_forced(suffix_tensor(suffixes))
    _, trail = buffer.run(first_ids, forced=True, collect_logits=True)
    logits = torch.stack([first_logits, *trail]).cpu()
    _, first_ids = prefill(decoder, scope, fixed, prefixes)
    remaining, _ = buffer.run(first_ids, forced=False, steps=STEPS - 1)
    free = torch.cat([first_ids[None, :], remaining]).T.tolist()
    return logits, free


def audit(decoder, scope, fixed, buffer, prefixes, suffixes, reference):
    length = len(prefixes[0])
    eager, _ = prefill(decoder, scope, None, prefixes)
    eager = eager.clone()
    eager_kv = cache_sha(decoder, length)
    new, _ = prefill(decoder, scope, fixed, prefixes)
    new_kv = cache_sha(decoder, length)
    prefill_equal = bitwise(eager, new)
    outcome = buffered_readout(decoder, scope, fixed, buffer, prefixes, suffixes)
    evidence = b2.compare(reference, outcome)
    return {"prefill_logits_exact":prefill_equal, "eager_kv_sha256":eager_kv, "buffered_kv_sha256":new_kv,
            "end_to_end":evidence, "gate":prefill_equal and eager_kv == new_kv and evidence["exact"]}


def measure_buffered(decoder, scope, fixed, buffer, prefixes, suffixes):
    device = decoder.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start_allocated = torch.cuda.memory_allocated(device)
    a, c, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    started = perf_counter()
    a.record()
    _, first_ids = prefill(decoder, scope, fixed, prefixes)
    c.record()
    first_ids.tolist()
    first_done = perf_counter()
    buffer.load_forced(suffix_tensor(suffixes))
    ids, _ = buffer.run(first_ids, forced=True)
    end.record()
    ids.tolist()
    finished = perf_counter()
    elapsed = (finished - started) * 1000
    return {"first_token_ms":(first_done - started)*1000, "first_token_cuda_ms":a.elapsed_time(c),
            "decode_wall_ms_per_step":(finished-first_done)*1000/STEPS,
            "decode_cuda_ms_per_step":c.elapsed_time(end)/STEPS, "request_ms":elapsed,
            "request_cuda_ms":a.elapsed_time(end), "batch_output_per_second":128000/elapsed,
            "peak_allocated_gib":torch.cuda.max_memory_allocated(device)/2**30,
            "incremental_peak_gib":(torch.cuda.max_memory_allocated(device)-start_allocated)/2**30,
            "start_allocated_gib":start_allocated/2**30}


def measure_host(decoder, scope, prefixes, suffixes):
    torch.cuda.synchronize(decoder.device)
    start = torch.cuda.memory_allocated(decoder.device)/2**30
    result = b2.measure(decoder, scope, prefixes, suffixes)
    result["start_allocated_gib"] = start
    result["incremental_peak_gib"] = result["peak_allocated_gib"]-start
    return result


def capture_pair(decoders, scopes, length, device):
    before = (torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device))
    start = perf_counter()
    pair = {role: FixedFlashB2Prefill(decoder, length, scopes[role]) for role, decoder in decoders.items()}
    torch.cuda.synchronize(device)
    after = (torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device))
    report = {"capture_ms":(perf_counter()-start)*1000,
              "new_allocated_gib":(after[0]-before[0])/2**30, "new_reserved_gib":(after[1]-before[1])/2**30}
    return pair, report


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    lock, cases = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 30*1024**3:
        raise RuntimeError("Need 30 GiB of free memory for the shared two-model runtime")
    output = {"protocol_sha256":sha(LOCK),"gpu_start":gpu_snapshot(device),
              "student_reference":{},"cases":{}}

    student_model = loader.verified_model(lock,"ffn128",device)
    compact = CompactOlmo3B2Pairs(student_model)
    student = Olmo3B2Decoder(student_model,CONTEXT,runtime=compact)
    native_student = Olmo3B2Decoder(student_model,CONTEXT,shared_cache=student.cache)
    ffn_reference = {}
    for name,(prompts,tails) in cases.items():
        raw = b2.readout(native_student,nullcontext,prompts,tails)
        ffn_reference[name] = b2.readout(student,compact.active,prompts,tails)
        parity = b2.compare(raw,ffn_reference[name])
        output["student_reference"][name] = parity
        print("native B2 parity",name,parity["exact_vectors"],parity["same_free_id_count"],parity["exact"],flush=True)
        write_json(OUT,output)
    del native_student, raw
    if not all(case["exact"] for case in output["student_reference"].values()):
        output.update(precision_gate=False,stopped_at="native_student",gpu_final=gpu_snapshot(device))
        write_json(OUT,output)
        return

    gc.collect()
    torch.cuda.empty_cache()
    dense_model = loader.verified_model(lock,"dense",device)
    dense = Olmo3B2Decoder(dense_model,CONTEXT,shared_cache=student.cache)
    decoders = {"dense":dense,"ffn128":student}
    scopes = {"dense":nullcontext,"ffn128":compact.active}
    output["shared_kv_bytes"] = sum(t.numel()*t.element_size() for t in student.cache)
    for name, (prefixes, suffixes) in cases.items():
        length = len(prefixes[0])
        saved = {"ffn128":ffn_reference[name],"dense":b2.readout(dense,nullcontext,prefixes,suffixes)}
        buffers = {r:BufferedB2Decode(d,length,STEPS) for r,d in decoders.items()}
        case = {"orders":[],"raw_rounds":[]}
        output["cases"][name] = case
        graphs = {}
        try:
            graphs, case["setup"] = capture_pair(decoders,scopes,length,device)
            evidence = {r:audit(decoders[r], scopes[r], graphs[r], buffers[r], prefixes, suffixes, saved[r])
                        for r in decoders}
            case["fixed_prefill_gate"] = evidence
        except RuntimeError as exc:
            case["fixed_prefill_error"] = str(exc)
        if graphs and "fixed_prefill_gate" in case and all(x["gate"] for x in case["fixed_prefill_gate"].values()):
            case["mode"] = "fixed_prefill_and_buffered"
        else:
            graphs = {}
            gc.collect()
            torch.cuda.empty_cache()
            case["mode"] = "eager_prefill_and_buffered"
            case["eager_prefill_gate"] = {
                r:audit(decoders[r], scopes[r], None, buffers[r], prefixes, suffixes, saved[r]) for r in decoders
            }
            if not all(x["gate"] for x in case["eager_prefill_gate"].values()):
                output.update(precision_gate=False,stopped_at="buffered_precision",gpu_final=gpu_snapshot(device))
                write_json(OUT,output)
                return
        case["gpu_before_timing"] = gpu_snapshot(device)
        print("policy exact",name,case["mode"],flush=True)
        write_json(OUT,output)
        for i,order in enumerate((ROLES[::-1],*ORDERS)):
            row = {}
            for arm in order:
                role = "ffn128" if arm.startswith("ffn128") else "dense"
                if arm.endswith("_host"):
                    values = measure_host(decoders[role],scopes[role],prefixes,suffixes)
                else:
                    values = measure_buffered(decoders[role],scopes[role],graphs.get(role),buffers[role],prefixes,suffixes)
                row[arm] = values
            if i:
                case["orders"].append(list(order))
                case["raw_rounds"].append(row)
                print("buffered pair",name,i,{r:round(v["request_ms"],2) for r,v in row.items()},flush=True)
                write_json(OUT,output)
        fields = (*stats.TIMING_FIELDS,"batch_output_per_second")
        case["timing"] = stats.estimate(case["raw_rounds"],fields,ROLES)
        case["dense_policy_contrast"] = stats.estimate(case["raw_rounds"],fields,("dense_host","dense_buffered"))
        memory_fields = ("peak_allocated_gib", "incremental_peak_gib", "start_allocated_gib")
        case["memory_median_gib"] = {
            k: {r: median(trial[r][k] for trial in case["raw_rounds"]) for r in ROLES}
            for k in memory_fields
        }
        upper = case["timing"]["request_ms"]["paired_vs"]["dense_buffered"]["paired_95_percent"][1]
        case["near_dense"] = upper<=5
        case["gpu_after_timing"] = gpu_snapshot(device)
        write_json(OUT,output)
        del graphs,buffers,saved
        gc.collect()
        torch.cuda.empty_cache()
    output["near_dense_both"] = all(case["near_dense"] for case in output["cases"].values())
    output["precision_gate"] = True
    output["gpu_final"] = gpu_snapshot(device)
    write_json(OUT,output)
    print("complete",sha(OUT),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:3")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        plan,_ = freeze()
        print(sha(LOCK),plan["cases"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic CUDA workspace")
