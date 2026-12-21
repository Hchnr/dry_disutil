"""Compare the relocated compact Math3.1 model with its dense parent on one H100."""

import argparse
import fcntl
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import olmo31_math_forward_exact_qk as build
from scripts.bench_olmo_bpe_native import gpu_snapshot
from scripts.ifeval_run import sha, verify, write_json


REPORT = build.REPORT
LOCK, OUT = (REPORT / f"deployment_{s}.json" for s in ("protocol", "timing"))
PROSE = Path("data/pg19_long/wiki_pg19_validation.jsonl")
ROLES = ("dense", "compact")
LENGTHS = {"short": 117, "medium": 421}
NEW, ROUNDS, SEED = 16, 8, 2937101


def freeze():
    original = build.freeze()
    portable = build.READ(REPORT / "portable_checkpoint.json")
    if not build.READ(REPORT / "public_quality.json")["qualified_public"]:
        raise ValueError("The compact checkpoint must have passed public quality")
    root = Path(portable["path"])
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    excluded = {r["id"] for group in ("guide", "fit", "check") for r in original[group]}
    documents = sorted(read_jsonl(PROSE), key=lambda row: hashlib.sha256(
        ("olmo31-portable-new-prose/" + row["id"]).encode()).digest())
    requests = {}
    for row in documents:
        if row["id"] in excluded or len(row["text"]) < 43000:
            continue
        label = next(key for key in LENGTHS if key not in requests)
        offset = 29201 if label == "short" else 34711
        ids = tokenizer.encode(row["text"][offset:offset + 8192], add_special_tokens=False).ids[:LENGTHS[label]]
        if len(ids) != LENGTHS[label]:
            continue
        requests[label] = {"id": row["id"], "character_offset": offset, "input_ids": ids,
                           "input_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
        if len(requests) == len(LENGTHS):
            break
    if requests.keys() != LENGTHS.keys():
        raise ValueError("Both unused PG19 prose windows are needed")
    pins = (Path(__file__), build.LOCK, PROSE, REPORT / "portable_checkpoint.json", REPORT / "public_quality.json",
            Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_fixed_shape_decode.py"),
            Path("src/drydistill/width_search.py"), Path("src/drydistill/query_compact.py"))
    protocol = {"sources": {str(f): sha(f) for f in pins}, "requests": requests,
                "roles": {"dense": {"root": original["source"]["path"], "shards": original["source"]["shards"],
                                    "parameters": original["source"]["parameters"],
                                    "config_sha256": original["source_metadata"]["config.json"]},
                          "compact": {"root": str(root), "shards": {"model.safetensors": portable["model_sha256"]},
                                      "parameters": portable["offline_cold_reload"]["parameters"],
                                      "config_sha256": portable["regular_single_link_files"]["config.json"]["sha256"]}},
                "tokenizer_sha256": original["source_metadata"]["tokenizer.json"],
                "shape": {"batch": 1, "physical_batch": original["batch"], "prompt_bucket": 64,
                          "max_prompt": original["code_shape"]["prompt_width"], "context": original["code_shape"]["context"]},
                "output_tokens": NEW, "repeats": ROUNDS, "paired_seed": SEED,
                "request": "Pretokenized 1-lane greedy requests with fixed 16-token output, original B8 FlashAttention "
                           "prefill buckets and captured decode including H2D control and per-token host readback. "
                           "The paired arms alternate on the same GPU. PyTorch peak and residency are also directly "
                           "measured with only one arm alive. Model load/capture and tokenization are outside timing."}
    if LOCK.exists() and build.READ(LOCK) != protocol:
        raise ValueError("Previously frozen deployment test differs")
    if not LOCK.exists():
        write_json(LOCK, protocol)
    return protocol


class ReplayCounter:
    def __init__(self, graph):
        if graph is None:
            raise ValueError("Fixed-shape native graph was not captured")
        self.graph = graph
        self.replays = 0

    def replay(self):
        self.graph.replay()
        self.replays += 1


def load(plan, role, device):
    spec = plan["roles"][role]
    root = Path(spec["root"])
    verify(root / "config.json", spec["config_sha256"])
    verify(root / "tokenizer.json", plan["tokenizer_sha256"])
    for name, h in spec["shards"].items():
        verify(root / name, h)
    before = torch.cuda.memory_allocated(device)
    net = build.prior.compression_nll.load_checkpoint(root, device)
    torch.cuda.synchronize(device)
    if sum(p.numel() for p in net.parameters()) != spec["parameters"] or net.dtype != torch.bfloat16:
        raise ValueError("The evaluated BF16 artifact was not loaded")
    model_residency = torch.cuda.memory_allocated(device) - before
    with decoder_layer_rope():
        decoder = FixedShapeDecoder(net, **plan["shape"])
    decoder.graph = ReplayCounter(decoder.graph)
    torch.cuda.synchronize(device)
    resident = torch.cuda.memory_allocated(device) - before
    return decoder, {"model_allocated_bytes": model_residency, "model_and_graph_allocated_bytes": resident}


def measure(decoder, prefix):
    device = decoder.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    ev0, ev1, ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    before = torch.cuda.memory_allocated(device)
    replays = decoder.graph.replays
    ev0.record()
    a = perf_counter()
    first = decoder.prefill([prefix], [0]).argmax(-1)
    ev1.record()
    tokens = [int(first.item())]
    b = perf_counter()
    for i in range(NEW - 1):
        tokens.append(decoder.step([tokens[-1]], [len(prefix) + i])[0])
    ev2.record()
    ev2.synchronize()
    c = perf_counter()
    if decoder.graph.replays - replays != NEW - 1:
        raise ValueError("Decode did not use the fixed CUDA Graph for every step")
    return {"ttft_wall_ms": 1000 * (b - a), "ttft_cuda_event_ms": ev0.elapsed_time(ev1),
            "request_wall_ms": 1000 * (c - a), "request_cuda_event_ms": ev0.elapsed_time(ev2),
            "allocated_before_request_bytes": before, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "captured_decode_replays": decoder.graph.replays - replays, "greedy_token_ids": tokens}


def summary(rows):
    rng = np.random.default_rng(SEED)
    draw = rng.integers(len(rows), size=(10000, len(rows)))
    out = {}
    for key in ("ttft_wall_ms", "ttft_cuda_event_ms", "request_wall_ms", "request_cuda_event_ms"):
        a, b = (np.array([r[role][key] for r in rows]) for role in ROLES)
        x, y = float(np.median(a)), float(np.median(b))
        change = 100 * (np.median(b[draw], axis=1) / np.median(a[draw], axis=1) - 1)
        out[key] = {"dense": x, "compact": y, "compact_change_pct": 100 * (y / x - 1),
                    "paired_percentile_95_pct": np.quantile(change, [0.025, 0.975]).tolist()}
    return out


@torch.inference_mode()
def run(device):
    p = freeze()
    initial = gpu_snapshot(device)
    cases = {key: row["input_ids"] for key, row in p["requests"].items()}
    models, memory, solo = {}, {}, {}
    models["dense"], memory["dense"] = load(p, "dense", device)
    for ids in cases.values():
        measure(models["dense"], ids)
    solo["dense"] = {n: [measure(models["dense"], v) for _ in range(3)] for n, v in cases.items()}
    print("dense warmed and measured alone", flush=True)
    models["compact"], memory["compact"] = load(p, "compact", device)
    for ids in cases.values():
        measure(models["compact"], ids)
    runs = {n: [] for n in cases}
    for i in range(ROUNDS):
        order = ROLES if i % 2 == 0 else ROLES[::-1]
        for n, ids in cases.items():
            runs[n].append({role: measure(models[role], ids) for role in order})
    del models["dense"]
    gc.collect()
    torch.cuda.empty_cache()
    solo["compact"] = {n: [measure(models["compact"], v) for _ in range(3)] for n, v in cases.items()}
    receipt = {"protocol_sha256": sha(LOCK), "cuda_device": str(device), "gpu_initial": initial,
               "gpu_final": gpu_snapshot(device), "torch_version": torch.__version__, "roles": memory,
               "dates_scope": "Single card, pretokenized, warm weighted repeated requests.",
               "batch_shape_fallback": False, "decode_eager_fallback": False, "cases": {}}
    for n, runs_n in runs.items():
        paired = summary(runs_n)
        allocations = {role: {key: int(np.median([v[key] for v in solo[role][n]]))
                             for key in ("allocated_before_request_bytes", "peak_allocated_bytes",
                                         "peak_reserved_bytes")} for role in ROLES}
        receipt["cases"][n] = {"shape": [p["shape"]["physical_batch"], (len(cases[n]) + 63) // 64 * 64],
                               "paired": paired, "paired_runs": runs_n, "isolated_allocations": allocations,
                               "isolated_runs": {r: solo[r][n] for r in ROLES},
                               "same_greedy_ids_every_pair": all(row["dense"]["greedy_token_ids"] ==
                                                                row["compact"]["greedy_token_ids"] for row in runs_n)}
        print(n, paired, allocations, flush=True)
    write_json(OUT, receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    with (build.old.archive.base.ROOT.parent / f"cuda{args.device}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(device)
