"""Confirm exact whole-graph compact normalization on two unused real prefixes."""

import argparse
import os
from contextlib import nullcontext
from hashlib import sha256 as hash_bytes
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_olmo2_decode_fusion import bitwise, forced, free, layer_input
from bench_olmo2_decode_norm import ROLES, compare, normalized_probe
from bench_olmo2_whole_graph import (
    CONTEXT,
    STEPS,
    WORKSPACE,
    Olmo2Decoder,
    PLAN as WHOLE_PROTOCOL,
    checkpoint,
    freeze as parent_freeze,
    measure,
)
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_physical_qk_alignment import CONTROL, read, seal

from drydistill.compact_decode_fusion import CompactDecodePairs
from drydistill.compact_decode_norm import CompactDecodeNormPairs
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save

ROOT = Path("reports/query_compact/olmo2_decode_norm_independent")
LOCK = ROOT / "protocol.json"
OUT = ROOT / "result.json"
PRIOR = Path("reports/query_compact/olmo2_decode_norm/result.json")
PRIOR_SHA256 = "b6a5e8754305f879fe9ab346d9c439f04052ca2ad7b45fa2ccc8b46c37422d00"
REPORTS = Path("reports/query_compact")
ORIGINS = {
    "c4": (Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"), 512),
    "pg19": (Path("data/pg19_long/wiki_pg19_validation.jsonl"), 1792),
}
OLD_PLANS = (
    REPORTS / "olmo2_qk_pair_graph/plan.json",
    REPORTS / "olmo2_qk_pair_graph/teacher_plan.json",
    REPORTS / "olmo2_prefill_restore/plan.json",
    REPORTS / "olmo2_prefill_restore/alignment_plan.json",
    REPORTS / "olmo2_aligned_prefill/plan.json",
    REPORTS / "olmo2_physical_qk_alignment/timing_protocol.json",
)
ROUNDS, WARMUPS, NEAR_LIMIT = 12, 2, 5.0
NAMESPACE = "drydistill/olmo2-decode-norm-independent/v1/"


def old_ids(payload):
    if isinstance(payload, str) and payload.startswith(("pg19-", "c4-")):
        yield payload
    elif isinstance(payload, dict):
        for value in payload.values():
            yield from old_ids(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from old_ids(value)


def fingerprint(ids):
    # Comma-separated token IDs give a deterministic independent manifest.
    return hash_bytes(",".join(map(str, ids)).encode()).hexdigest()


def freeze():
    parent, old_inputs = parent_freeze()
    if sha256(PRIOR) != PRIOR_SHA256:
        raise ValueError("The validated source comparison changed")
    previous = read(PRIOR)
    if previous["selected"] != "native_reductions" or "gpu_end" not in previous:
        raise ValueError("Only the original validated exact reduction runtime is eligible")
    ids = set().union(*(set(old_ids(read(path))) for path in OLD_PLANS))
    tok = Tokenizer.from_file(str(CONTROL/"tokenizer.json"))
    used_heads = {fingerprint(prefix[:256]) for prefix,_ in old_inputs.values()}
    inputs, records = {}, {}
    for key,(path,length) in ORIGINS.items():
        rows = list(read_jsonl(path))
        for row in rows:
            if row["id"] in ids:
                used_heads.add(fingerprint(tok.encode(row["text"],add_special_tokens=False).ids[:256]))
        sorted_rows = sorted(rows,key=lambda r: hash_bytes((NAMESPACE+key+"/"+r["id"]).encode()).digest())
        for row in sorted_rows:
            if row["id"] in ids:
                continue
            tokens = tok.encode(row["text"],add_special_tokens=False).ids
            end = length + STEPS
            if len(tokens) < end or end > CONTEXT or fingerprint(tokens[:256]) in used_heads:
                continue
            prefix, suffix = tokens[:length], tokens[length:end]
            inputs[key] = (prefix,suffix)
            records[key] = {
                "id": row["id"],"corpus":str(path),"corpus_sha256":sha256(path),
                "prompt_tokens":length,"actual_document_tokens":len(tokens),"prefix_sha256":fingerprint(prefix),
                "forced_suffix_sha256":fingerprint(suffix),"prefix_first_256_sha256":fingerprint(prefix[:256]),
            }
            used_heads.add(fingerprint(prefix[:256]))
            break
        else:
            raise ValueError(f"Insufficient unseen long real documents in {key}")
    files = (Path(__file__), Path("src/drydistill/compact_decode_norm.py"),
             Path("src/drydistill/compact_decode_fusion.py"),Path("scripts/bench_olmo2_decode_norm.py"),
             Path("scripts/bench_olmo2_decode_fusion.py"),Path("scripts/bench_olmo2_whole_graph.py"))
    plan = seal(LOCK, {
        "source_result_sha256":PRIOR_SHA256,"whole_graph_source_sha256":sha256(WHOLE_PROTOCOL),
        "sources":{str(p):sha256(p) for p in files},
        "excluded_runtime_plans":{str(p):sha256(p) for p in OLD_PLANS},
        "excluded_old_document_ids":sorted(ids),"normalized_kernel":previous["selected"],"models":parent["checkpoint_receipts"],
        "new_inputs":records,"batch":1,"decode_tokens":STEPS,"context_capacity":CONTEXT,
        "rounds":ROUNDS,"warmup_rounds":WARMUPS,
        "precision_gate":"Both prefixes: every first-real-increment Q/K normalized tensor, all 65 forced full-vocabulary vectors, "
                         "and 64 free IDs must be bitwise or exactly equal to the unchanged previous-restore graph.",
        "latency_design":"Three whole-model graphs, one for each of teacher, previous compact restoration, and the same student with the validated "
                         "exact normalization path. Rotate the first arm by round on the same GPU, no online alignment or tuning.",
        "reporting":"Report exact paired 95% intervals and the full-request upper endpoints vs teacher. "
                    "Use +5% full-request upper endpoint as a stated interpretation threshold; report also whether the interval vs the previous student remains below zero.",
        "near_teacher_upper_percent":NEAR_LIMIT,
        "namespace":NAMESPACE,
    })
    return parent, plan, inputs


def byte_sha(tensor):
    return hash_bytes(tensor.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    parent, plan, given = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    student = checkpoint("physical",device,parent)
    current = CompactDecodePairs(student)
    with current.active():
        old = Olmo2Decoder(student)
    norm = CompactDecodeNormPairs(student,one_kernel=False)
    with norm.active():
        candidate = Olmo2Decoder(student)
    scope = CompactPrefillRows(student).active
    output = {"protocol_sha256":sha256(LOCK),"checkpoint":plan["models"]["physical"],"gpu_initial":gpu_snapshot(device),
              "cases":{},"new_runtime_bytes":norm.resident_extra_bytes}
    prepared = {}
    for name,(prefix,suffix) in given.items():
        tok = torch.tensor(suffix,device=device).view(STEPS,1,1)
        pos = torch.arange(len(prefix),len(prefix)+STEPS,device=device,dtype=torch.int32).view(STEPS,1)
        states = layer_input(student,old,prefix,tok[0],pos[0],scope)
        probes = normalized_probe(norm,states)
        old_logits = forced(old,prefix,tok,pos,scope)
        new_logits = forced(candidate,prefix,tok,pos,scope)
        exact = [bitwise(a,b) for a,b in zip(old_logits,new_logits,strict=True)]
        all_probe = all(x["bitwise"] for layer in probes.values() for x in layer)
        ids_old = free(old,prefix,pos,scope)
        ids_new = free(candidate,prefix,pos,scope)
        output["cases"][name] = {
            "probe":probes,"probe_bitwise":all_probe,"per_step_full_vocab_bitwise":exact,
            "reference_logits_sha256":byte_sha(old_logits),"new_logits_sha256":byte_sha(new_logits),
            "max_abs_logit_delta":float((old_logits.float()-new_logits.float()).abs().max()),
            "reference_free_ids":ids_old,"new_free_ids":ids_new,
            "precision_gate": all_probe and all(exact) and ids_old == ids_new,
        }
        prepared[name] = prefix,tok,pos
        save(OUT,output)
        print("independent precision",name,all_probe,sum(exact),ids_old==ids_new,flush=True)
    output["precision_gate"] = all(c["precision_gate"] for c in output["cases"].values())
    if not output["precision_gate"]:
        output["gpu_final"] = gpu_snapshot(device)
        save(OUT,output)
        print("Stopped before performance because the locked bitwise gate failed",flush=True)
        return
    teacher = checkpoint("teacher",device,parent)
    teacher_dec = Olmo2Decoder(teacher)
    arms = dict(zip(ROLES,((teacher_dec,nullcontext),(old,scope),(candidate,scope)),strict=True))
    output["parameters"] = {"teacher":sum(p.numel() for p in teacher.parameters()),
                            "both_student_arms":sum(p.numel() for p in student.parameters())}
    for name, (prefix,tok,pos) in prepared.items():
        result = output["cases"][name]
        result["gpu_case_start"] = gpu_snapshot(device)
        records = []
        for rep in range(-WARMUPS,ROUNDS):
            offset = rep % len(ROLES)
            order = ROLES[offset:] + ROLES[:offset]
            metrics = {r:measure(*arms[r],prefix,tok,pos) for r in order}
            if rep >= 0:
                records.append(metrics)
        paired = compare(records)
        result.update(rounds=records,paired=paired,gpu_case_end=gpu_snapshot(device))
        print(name,paired,flush=True)
        save(OUT,output)
    results = [case["paired"]["request_wall_ms"]["fused_vs"] for case in output["cases"].values()]
    output["all_request_upper_within_5_percent_of_teacher"] = all(v["teacher"]["paired_95_percent"][1] <= NEAR_LIMIT for v in results)
    output["all_request_upper_below_previous_restore"] = all(v["previous_restore"]["paired_95_percent"][1] < 0 for v in results)
    output["gpu_final"] = gpu_snapshot(device)
    save(OUT,output)
    print("complete",sha256(OUT),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--device",default="cuda:4")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.action == "freeze":
        _, plan, _ = freeze()
        print(sha256(LOCK),plan["new_inputs"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == WORKSPACE:
        run(torch.device(args.device))
    else:
        raise ValueError("Use the original deterministic cuBLAS workspace")
