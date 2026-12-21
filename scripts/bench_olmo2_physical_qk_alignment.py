"""Measure physical Q/K widths on the same real native prefill inputs."""
import argparse
import gc
import json
from contextlib import ExitStack
from hashlib import sha256 as hash_bytes
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_physical_qk_alignment import CONTROL, PLAN, REPORT, SOURCE, TARGET, read, seal, verify
from olmo2_plane_validation import load_checkpoint
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save

FREEZE = REPORT / "timing_protocol.json"
RESULT = REPORT / "timing.json"
LAYERS = (0, 15, 31)
ROUNDS = 7
INNER_CALLS = 3
LENGTH = {"c4": 1024, "pg19": 2048}
CORPUS = {"c4": Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"),
          "pg19": Path("data/pg19_long/wiki_pg19_validation.jsonl")}
NAMESPACE = "drydistill/olmo2-physical-qk-aligned-prefix/v1/"
ARMS = ("teacher", "control", "physical")
PATHS = (SOURCE, CONTROL, TARGET)


def freeze():
    frozen = read(PLAN)
    tok = Tokenizer.from_file(str(CONTROL / "tokenizer.json"))
    documentation = {}
    ids = {}
    for name, path in CORPUS.items():
        items = sorted(read_jsonl(path), key=lambda row:
                       hash_bytes(f"{NAMESPACE}{name}/{row['id']}".encode()).digest())
        for row in items:
            seq = tok.encode(row["text"], add_special_tokens=False).ids
            if len(seq) >= LENGTH[name]:
                seq = seq[:LENGTH[name]]
                ids[name] = seq
                documentation[name] = {"id": row["id"], "length": LENGTH[name], "corpus_sha256": sha256(path),
                                       "prompt_sha256": hash_bytes(json.dumps(seq).encode()).hexdigest()}
                break
        else:
            raise ValueError(f"No genuine long prefix for {name}")
    return seal(FREEZE, {
        "timing_script_sha256": sha256(__file__), "plan_sha256": sha256(PLAN),
        "runtime_source_sha256": sha256("src/drydistill/query_compact.py"),
        "checkpoint_receipts": {a: sha256(p/("source.json" if a == "teacher" else "mapping.json"))
                                for a,p in zip(ARMS,PATHS,strict=True)},
        "normalization_denominator_excluded_from_isolated_gemm": True, "physical_multiple": frozen["physical_gemm_row_multiple"],
        "fixed_real_prefixes": documentation, "layers_one_based": [l+1 for l in LAYERS],
        "runs": {"rounds": ROUNDS, "warmups": 2, "inner_gemm_repeats": INNER_CALLS},
        "order": "Rotate all three native arms on the same device in each round.",
        "runtime": "Native compact students and full teacher use BF16 and original SDPA, batch 1. "
                   "If less than 47 GiB free, keep weights on host and exclude transfers before and after each measured call.",
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }), ids


def measure(op, repeat, device):
    torch.cuda.synchronize(device)
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    started = perf_counter()
    a.record()
    for _ in range(repeat):
        op()
    b.record()
    b.synchronize()
    return {"cuda_ms": a.elapsed_time(b)/repeat, "wall_ms": (perf_counter()-started)*1000/repeat}


def paired(rows):
    rng = np.random.default_rng(20261219)
    chosen = rng.integers(len(rows), size=(10_000, len(rows)))
    out = {}
    for metric in ("cuda_ms", "wall_ms"):
        values = {arm: np.array([row[arm][metric] for row in rows]) for arm in ARMS}
        center = {arm: float(np.median(v)) for arm,v in values.items()}
        b = values["physical"]
        comparisons = {}
        for arm in ("teacher", "control"):
            a = values[arm]
            vals = 100*(np.median(b[chosen],axis=1)/np.median(a[chosen],axis=1)-1)
            comparisons[arm] = {"change_percent": 100*(center["physical"]/center[arm]-1),
                                "paired_95_percent": np.quantile(vals,(.025,.975)).tolist()}
        out[metric] = {"milliseconds": center, "physical_vs": comparisons}
    return out


def simultaneous(operations, device, repeat=1, scope=None):
    rows = []
    for i in range(-2, ROUNDS):
        first = i % len(ARMS)
        ordered = ARMS[first:] + ARMS[:first]
        step = {}
        for arm in ordered:
            if scope is None:
                step[arm] = measure(operations[arm], repeat, device)
            else:
                with scope(arm):
                    step[arm] = measure(operations[arm], repeat, device)
        if i >= 0:
            rows.append(step)
    return {"rounds": rows, "paired": paired(rows)}


@torch.inference_mode()
def run(device):
    from contextlib import contextmanager

    fixed, data = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    for arm, path in zip(ARMS,PATHS,strict=True):
        original = path / ("source.json" if arm == "teacher" else "mapping.json")
        verify(original, fixed["checkpoint_receipts"][arm])
        manifest = read(original)
        if arm == "teacher":
            for entry in manifest["entries"]:
                if entry["path"].endswith(".safetensors"):
                    verify(path/entry["path"],entry["lfs"]["oid"])
        else:
            verify(path/"model.safetensors", manifest["model_sha256"])
    free, _ = torch.cuda.mem_get_info(device)
    resident = free >= 47*1024**3
    models = {arm:load_checkpoint(path,device if resident else "cpu") for arm,path in zip(ARMS,PATHS,strict=True)}
    result = {"timing_protocol_sha256": sha256(FREEZE), "gpu_start": gpu_snapshot(device), "benchmarks": {}}
    counts = {r: sum(p.numel() for p in m.parameters()) for r,m in models.items()}
    if counts != {"teacher": read(PLAN)["original_parameters"], **{r:read(p/"mapping.json")["parameters"]
                  for r,p in zip(ARMS[1:],PATHS[1:],strict=True)}}:
        raise ValueError("Unexpected native model shapes")
    result["physical_parameter_counts"] = counts
    result["all_resident_on_device"] = resident

    @contextmanager
    def scope(role):
        model = models[role]
        if not resident:
            model.to(device)
        try:
            yield
        finally:
            if not resident:
                model.to("cpu")
                torch.cuda.empty_cache()

    for name, seq in data.items():
        inp = torch.tensor([seq], device=device)

        def prefill(model):
            return model(inp, use_cache=True, logits_to_keep=1).logits

        states = {}

        def attach(i):
            def store(_m,args):
                states[i] = args[0].detach().contiguous()
            return store

        old = models["control"]
        with scope("control"), ExitStack() as stack:
            for i in LAYERS:
                handle = old.model.layers[i].self_attn.q_proj.register_forward_pre_hook(attach(i))
                stack.callback(handle.remove)
            before = prefill(old).float()
        with scope("physical"):
            after = prefill(models["physical"]).float()
        with scope("teacher"):
            teacher = prefill(models["teacher"]).float()
        norm = float((after-before).norm()/before.norm().clamp_min(1e-20))
        out = {"prefix_token_sha256": fixed["fixed_real_prefixes"][name]["prompt_sha256"],
               "physical_vs_control_logits_relative_l2": norm,
               "next_token_ids": dict(zip(ARMS,[int(x.argmax()) for x in (teacher,before,after)],strict=True)),
               "isolated_qk_gemm": {}}
        for i in LAYERS:
            projection = {}
            for role, model in models.items():
                weights = [getattr(model.model.layers[i].self_attn,k).weight for k in ("q_proj","k_proj")]
                if role != "teacher":
                    weights = [w[:-1] for w in weights]
                projection[role] = [w.to(device) for w in weights]
            def gemm(weights):
                return [F.linear(states[i],w) for w in weights]
            operations = {role: (lambda w=value: gemm(w)) for role,value in projection.items()}
            out["isolated_qk_gemm"][str(i+1)] = simultaneous(operations,device,INNER_CALLS) | {
                "gemm_rows": {r:[len(w) for w in v] for r,v in projection.items()}}
        del states
        gc.collect()
        torch.cuda.empty_cache()
        operations = {r:(lambda model=m: prefill(model)) for r,m in models.items()}
        out["whole_prefill"] = simultaneous(operations,device,scope=scope)
        result["benchmarks"][name] = out
        save(RESULT,result)
        print(name, "whole",out["whole_prefill"]["paired"],
              "isolated", {i:q["paired"]["cuda_ms"] for i,q in out["isolated_qk_gemm"].items()}, flush=True)
    result["gpu_end"] = gpu_snapshot(device)
    save(RESULT,result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("freeze", "run"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.step == "freeze":
        freeze()
        print(sha256(FREEZE))
    else:
        import os
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise ValueError("Use the common frozen CUDA workspace for both models")
        run(torch.device(args.device))
