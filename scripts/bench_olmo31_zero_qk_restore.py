"""Measure exact paired restoration on the portable Math-forward compact checkpoint."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import numpy as np
import pynvml
import torch
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo3_zero_qk_restore import ZeroQueryKeyRestore
from scripts import bench_olmo31_math_forward_exact_qk as prior
from scripts.bench_olmo3_rank384_new_length_dispatch import archived_documents


REPORT = Path("reports/query_compact/olmo31_math_forward_zero_restore")
DATA = {"pg19": (Path("data/pg19_long/wiki_pg19_test.jsonl"),
                 Path("data/pg19_long/wiki_pg19_validation.jsonl")),
        "c4": (Path("data/olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl"),)}
ARMS = ("dense", "compact", "paired")
SHAPES = (117, 421)
LAYERS = (16, 21, 24, 25, 27, 30)
ROUNDS, SEED, BLOCK = 8, 949112, 64


def windows(ids):
    return (tuple(ids[i:i + BLOCK]) for i in range(len(ids) - BLOCK + 1))


def lock(args):
    protocol = args.output / "protocol.json"
    if protocol.exists():
        plan = prior.build.READ(protocol)
        if (plan["domain"], plan["gpu"]) != (args.domain, args.gpu):
            raise ValueError("A frozen run must keep its assigned domain and GPU")
        if any(sha256(Path(f)) != h for f, h in plan["pins"].items()):
            raise ValueError("A dependency of the frozen deployment protocol changed")
        return plan
    original = prior.build.READ(prior.LOCK)
    receipt = prior.build.READ(prior.OUT)
    if (receipt["protocol_sha256"] != sha256(prior.LOCK) or receipt["decode_eager_fallback"]
            or receipt["batch_shape_fallback"] or not all(v["same_greedy_ids_every_pair"] for v in receipt["cases"].values())):
        raise ValueError("Expected the original exactly paired compact deployment on fixed physical shapes")
    if not prior.build.READ(prior.REPORT / "public_quality.json")["qualified_public"]:
        raise ValueError("Expected exactly the previously qualified compact checkpoint")
    paths = DATA[args.domain]
    tokenizer_path = Path(original["roles"]["compact"]["root"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    archives = set(REPORT.parent.glob("olmo3*/**/protocol.json"))
    archives.update(prior.REPORT.parent.glob("**/protocol.json"))
    archives.update((prior.LOCK, prior.build.LOCK))
    archives = {p for p in archives if REPORT not in p.parents}
    seen, blocked, history = set(), set(), {}
    for p in sorted(archives):
        data = prior.build.READ(p)
        documents = [(key, tokens) for key, tokens in archived_documents(data) if key.startswith(args.domain)]
        if documents:
            seen.update(key for key, _ in documents)
            blocked.update(w for _, tokens in documents for w in windows(tokens))
            history[str(p)] = sha256(p)
    seen.update(r["id"] for r in original["requests"].values())
    prior_documents = prior.build.READ(prior.build.LOCK)
    seen.update(r["id"] for k in ("guide", "fit", "check") for r in prior_documents[k])
    candidates = [row for path in paths for row in sorted(read_jsonl(path), key=lambda r: hashlib.sha256(
        f"olmo31-zero-restore-v1/{args.domain}/{r['id']}".encode()).digest())]
    requests = []
    for n in (421, 117):
        for row in candidates:
            if row["id"] in seen:
                continue
            # Read a genuine interior prose window, leaving a real held forced continuation.
            start = min(14237 if n == 421 else 7651, max(0, len(row["text"]) - 5120))
            ids = tokenizer.encode(row["text"][start:start + 8192], add_special_tokens=False).ids[:n + prior.NEW - 1]
            if len(ids) != n + prior.NEW - 1:
                continue
            new = set(windows(ids))
            if new.isdisjoint(blocked):
                seen.add(row["id"])
                blocked.update(new)
                requests.append({"id": row["id"], "offset": start, "input_ids": ids[:n], "suffix": ids[n:]})
                break
        else:
            raise ValueError(f"Another independent public-prose request of {n} tokens is needed")
    locked = (Path(__file__), Path(prior.__file__), prior.LOCK, prior.OUT, *paths, tokenizer_path,
              prior.REPORT / "public_quality.json", prior.REPORT / "portable_checkpoint.json",
              Path("src/drydistill/olmo3_zero_qk_restore.py"), Path("src/drydistill/olmo_fixed_shape_decode.py"),
              Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/query_compact.py"))
    orders = [list(ARMS[i % 3:] + ARMS[:i % 3]) for i in range(ROUNDS)]
    plan = {"domain": args.domain, "gpu": args.gpu, "requests": requests, "orders": orders,
            **{k: original[k] for k in ("roles", "tokenizer_sha256", "shape", "output_tokens")},
            "pins": history | {str(f): sha256(f) for f in locked},
            "scope": "Independent PG-19/C4 prose, same 8x128/448 prefill on FlashAttention and native fixed "
                     "B8 graph decode with fifteen device replays, same host token reading. Old and new compact "
                     "arms share one model and both preserve the twelve original native thin GEMMs, full-width "
                     "BF16 RMS and RoPE. The candidate only replaces zero-fill + scatter with paired gather."}
    args.output.mkdir(parents=True, exist_ok=False)
    save(protocol, plan)
    return plan


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def seen_cache(decoder, length):
    return [[digest(layer[s, 0, :length]) for s in range(2)] for layer in decoder.cache]


def trace(decoder, prompt, forced):
    replays = decoder.graph.replays
    logits = [decoder.prefill([prompt], [0]).cpu()[0]]
    ids = [int(logits[0].argmax())]
    prefill = seen_cache(decoder, len(prompt))
    for i in range(prior.NEW - 1):
        given = ids[-1] if forced is None else forced[i]
        ids.extend(decoder.step([given], [len(prompt) + i]))
        logits.append(decoder.decode_logits[0].cpu())
    if decoder.graph.replays - replays != prior.NEW - 1:
        raise ValueError("Each actual output step has to replay the original fixed-size graph")
    return torch.stack(logits), ids, prefill, seen_cache(decoder, len(prompt) + prior.NEW - 1)


def verify(a, b):
    x, y = a[0], b[0]
    if x.shape != y.shape or x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        raise ValueError("Full original BF16 vocabulary results are required")
    by_position = (x.view(torch.int16) == y.view(torch.int16)).flatten(1).all(1).tolist()
    out = {"exact_by_position": by_position, "same_ids": a[1] == b[1], "ids": b[1],
           "prefill_kv_sha256": {"original": a[2], "paired": b[2]},
           "final_kv_sha256": {"original": a[3], "paired": b[3]}}
    out["exact"] = all(by_position) and out["same_ids"] and a[2] == b[2] and a[3] == b[3]
    return out


def summarize(rows, indexes):
    rng = np.random.default_rng(SEED)
    draw = rng.integers(len(rows), size=(10000, len(rows)))
    out = {}
    for key in ("ttft_wall_ms", "ttft_cuda_event_ms", "request_wall_ms", "request_cuda_event_ms"):
        v = {arm: np.array([median(r["arms"][arm][i][key] for i in indexes) for r in rows]) for arm in ARMS}
        out[key] = {"medians_ms": {a: float(np.median(x)) for a, x in v.items()},
                    "paired": {f"{a}_vs_{b}": {"pct": float(100 * np.median(v[a] / v[b] - 1)),
                                               "ci95": np.quantile(100 * np.median(v[a][draw] / v[b][draw] - 1, axis=1),
                                                                   [0.025, 0.975]).tolist()}
                               for a, b in (("compact", "dense"), ("paired", "compact"), ("paired", "dense"))}}
    return out


@torch.inference_mode()
def run(args):
    plan = lock(args)
    if args.plan_only:
        return
    done = args.output / "outcome.json"
    if done.exists():
        receipt = prior.build.READ(done)
        if not receipt["exact"] or any(sha256(args.output / f) != h for f, h in receipt["pins"].items()):
            raise ValueError("The completed exact receipt changed")
        return
    device = torch.device(f"cuda:{args.gpu}")
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    if pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
        raise RuntimeError("The assigned H100 must be empty before creating a context")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.empty(1, device=device)
    owner = tuple(p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle))

    def exclusive():
        if len(owner) != 1 or tuple(p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)) != owner:
            raise RuntimeError("The original H100 timing owner is no longer exclusive")

    try:
        exclusive()
        dense, dense_memory = prior.load(plan, "dense", device)
        compact, compact_memory = prior.load(plan, "compact", device)
        restore = ZeroQueryKeyRestore(compact.model)
        if tuple(restore.pairs) != LAYERS:
            raise ValueError("Only the six qualified zero-compensation layers may change restoration")
        graph_start = torch.cuda.memory_allocated(device)
        with decoder_layer_rope(), restore.active():
            paired = FixedShapeDecoder(compact.model, **plan["shape"])
        paired.graph = prior.ReplayCounter(paired.graph)
        torch.cuda.synchronize(device)
        graph_calls = {str(layer): pair.calls.copy() for layer, pair in restore.pairs.items()}
        if any(counts != {(8, 1): 4} for counts in graph_calls.values()):
            raise ValueError("Restore must cover all warm-ups and the captured fixed B8 decode at every layer")
        save(args.output / "setup.json", {"dense": dense_memory, "compact": compact_memory,
                                          "shared_model_paired_graph_bytes": torch.cuda.memory_allocated(
                                              device) - graph_start,
                                          "decode_capture_calls_by_layer": {layer: counts[(8, 1)]
                                                                            for layer, counts in graph_calls.items()},
                                          "widths": {i: p.query.weight.shape[0] for i, p in restore.pairs.items()},
                                          "capture_no_fallback": True})
        print(args.domain, "same physical weights and all six fixed B8 decode layers captured", flush=True)
        decoders = {"dense": dense, "compact": compact, "paired": paired}
        evidence_path = args.output / "parity.json"
        proofs = prior.build.READ(evidence_path) if evidence_path.exists() else {}
        for i, req in enumerate(plan["requests"]):
            if str(i) in proofs:
                continue
            exclusive()
            current = {}
            for key, forced in (("forced", req["suffix"]), ("greedy", None)):
                a = trace(compact, req["input_ids"], forced)
                with restore.active():
                    b = trace(paired, req["input_ids"], forced)
                current[key] = verify(a, b)
                if not current[key]["exact"]:
                    save(args.output / "failed_parity.json", {"request": i, "mode": key, "proof": current[key]})
                    raise ValueError(f"Compact BF16 logits, actual IDs or valid K/V changed in {req['id']}")
            proofs[str(i)] = current
            save(evidence_path, proofs)
            print(args.domain, i, "forced and greedy fully exact", flush=True)
        rounds_path = args.output / "rounds.json"
        rows = prior.build.READ(rounds_path) if rounds_path.exists() else []
        if any(row["order"] != plan["orders"][i] or set(row["arms"]) != set(ARMS) for i, row in enumerate(rows)):
            raise ValueError("Existing timing rounds do not form the frozen paired prefix")
        if len(rows) < len(plan["orders"]):
            for arm, decoder in decoders.items():
                with restore.active() if arm == "paired" else nullcontext():
                    for req in plan["requests"]:
                        prior.measure(decoder, req["input_ids"])
        for order in plan["orders"][len(rows):]:
            exclusive()
            result = {arm: [] for arm in ARMS}
            for i, req in enumerate(plan["requests"]):
                shape = (8, (len(req["input_ids"]) + 63) // 64 * 64)
                for arm in order:
                    previous = [pair.calls.get(shape, 0) for pair in restore.pairs.values()]
                    with restore.active() if arm == "paired" else nullcontext():
                        measured = prior.measure(decoders[arm], req["input_ids"])
                    expected = int(arm == "paired")
                    if any(pair.calls.get(shape, 0) - count != expected for pair, count in
                           zip(restore.pairs.values(), previous, strict=True)):
                        raise ValueError("Timed prefill did not use precisely the six registered pair replacements")
                    if arm != "dense" and measured["greedy_token_ids"] != proofs[str(i)]["greedy"]["ids"]:
                        raise ValueError("The exact timed ID delivery changed")
                    measured["paired_prefill_layers"] = 6 * expected
                    result[arm].append(measured)
            rows.append({"order": order, "arms": result})
            exclusive()
            save(rounds_path, rows)
            print(args.domain, len(rows), {a: round(sum(r["request_wall_ms"] for r in v), 2)
                                           for a, v in result.items()}, flush=True)
        summary = {str(n): summarize(rows, [i for i, q in enumerate(plan["requests"]) if len(q["input_ids"]) == n])
                   for n in SHAPES}
        save(args.output / "result.json", summary)
        files = ("protocol.json", "setup.json", "parity.json", "rounds.json", "result.json")
        save(done, {"exact": True, "decode_eager_fallback": False, "batch_shape_fallback": False,
                    "pins": {f: sha256(args.output / f) for f in files}})
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domain", choices=tuple(DATA), required=True)
    parser.add_argument("--gpu", type=int, choices=(6, 7), required=True)
    parser.add_argument("--plan-only", action="store_true")
    run(parser.parse_args())
