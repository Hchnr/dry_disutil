"""Paired real-shape timing of grouped Q/K prefill on two independent B2 inputs."""

import argparse
import fcntl
import hashlib
import itertools
import json
import random
import subprocess
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

import bench_olmo_b2_shared_prefix_storage as anchor
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, trace
from drydistill.compact_olmo3_b2 import CompactOlmo3B2Pairs
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_prefill_short_terms import CompactOlmo3GroupedPrefillPairs
from drydistill.olmo_rope import olmo_layer_rope


old = anchor.old
current = old.current
ROOT = current.ROOT / "matched_b2_prefill_short_terms"
LOCK = ROOT / "protocol.json"
C4_LOCK = current.ROOT / "protocol.json"
PG_MANIFEST = Path("data/pg19_long/manifest.json")
SEED = 202612191636
ARMS = ("teacher", "original", "grouped")
LAYERS = (0, 15, 31)
LENGTHS = {"c4": 192, "pg19": 640}


def windows(ids):
    return (tuple(ids[i:i + 64]) for i in range(len(ids) - 63))


def choose(inherited):
    excluded, seen, archives = current.known_runtime_inputs()
    for item in inherited["case"]["requests"]:
        excluded.add(item["id"])
        seen.update(windows(item["ids"]))
    pg = current.prior.read(PG_MANIFEST)["wiki_pg19_test"]
    current.prior.verify(current.PG, pg["sha256"])
    tok = Tokenizer.from_file(str(Path(inherited["models"]["teacher"]["path"]) / "tokenizer.json"))
    compressed = set(current.prior.read(current.prior.ROOT / "plan.json")["selected_ids"])
    rows = {"c4": current.prior.read(C4_LOCK)["fresh_c4"]["records"], "pg19": list(read_jsonl(current.PG))}
    cases = {}
    for kind, length in LENGTHS.items():
        chosen = []
        order = sorted(rows[kind], key=lambda item: hashlib.sha256(f"grouped-b2-v1/{kind}/{item['id']}".encode()).digest())
        for item in order:
            if item["id"] in excluded:
                continue
            ids = (item.get("ids") or tok.encode(item["text"], add_special_tokens=False).ids)[:length + current.STEPS - 1]
            fragments = set(windows(ids))
            if len(ids) != length + current.STEPS - 1 or not fragments.isdisjoint(seen):
                continue
            tail = [i for i, t in enumerate(ids[:length]) if t in compressed]
            suffix = [i for i, t in enumerate(ids[length:], length) if t in compressed]
            if not tail or not suffix or (kind == "c4" and any(x["host"] == item["host"] for x in chosen)):
                continue
            source = pg["books"][item["id"]] if kind == "pg19" else {"host": item["host"], "text_sha256": item["text_sha256"]}
            chosen.append({"id": item["id"], "ids": ids, "prefix_tail_positions": tail, "suffix_tail_positions": suffix,
                           "source": source, **({"host": item["host"]} if kind == "c4" else {})})
            seen.update(fragments)
            if len(chosen) == 2:
                break
        if len(chosen) != 2:
            raise ValueError(f"Insufficient new {kind} requests")
        cases[kind] = {"length": length, "requests": chosen}
    return cases, archives, sorted(excluded)


def freeze():
    if LOCK.exists():
        result = current.prior.read(LOCK)
        for p, digest in result["source_sha256"].items():
            current.prior.verify(Path(p), digest)
        return result
    inherited = anchor.freeze()
    cases, archives, exclude = choose(inherited)
    rng = random.Random(SEED)
    real = [{"kind": "real", "order": list(p + p[::-1])} for p in itertools.permutations(ARMS)] * 4
    sham = [{"kind": "sham", "order": list(p)} for p in ("ABBA", "BAAB")] * 4
    rounds = real + sham
    rng.shuffle(rounds)
    files = [Path(__file__), Path(anchor.__file__), anchor.LOCK, C4_LOCK, current.PG, PG_MANIFEST,
             current.prior.ROOT / "plan.json", Path("src/drydistill/olmo3_b2_prefill_short_terms.py")]
    for index in (3, 5):
        p = ROOT / f"readiness_gpu{index}" / "attempt_01" / "readiness.json"
        if p.exists():
            files.append(p)
    result = {"models": inherited["models"], "cases": cases, "known_excluded_ids": exclude,
              "source_sha256": inherited["source_sha256"] | archives | {str(p): sha256(p) for p in files},
              "rounds": rounds, "warmup": real[:2], "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
              "policy": inherited["policy"], "precision": inherited["precision"], "delivery": inherited["delivery"],
              "minimum_free_mib": 34 * 1024, "request_upper_limit_percent": 5.,
              "local_probe_layers_zero_based": list(LAYERS), "local_rounds": 12, "local_replays_per_arm": 8,
              "scope": "Same physical weights/SDPA/shared-prefix arena/greedy output buffering. Only the student "
                       "grouped arm fuses prefill pointwise squares and energy-carrier conversion. Exact eager and "
                       "local projection checks precede timing. New C4/PG inputs independently evaluate the gate "
                       "descriptively under shared load; human-readable output reports the original quiet gate separately."}
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, result)
    return result


def build(weights, cpu, seed, policy):
    graphs = {"teacher": anchor.HandoffGraph(weights[old.ROLES[0]], cpu, seed, policy, attached=True),
              "original": anchor.HandoffGraph(weights[old.ROLES[1]], cpu, seed, policy, attached=True)}
    with patch.object(anchor, "CompactOlmo3B2Pairs", CompactOlmo3GroupedPrefillPairs):
        graphs["grouped"] = anchor.HandoffGraph(weights[old.ROLES[1]], cpu, seed, policy, attached=True)
    return graphs


def proof(graphs, cpu, suffix, length):
    evidence = {r: {} for r in ARMS}
    mirror = cpu.flip(0).contiguous().pin_memory()
    states = (("forced", cpu, suffix), ("foreign_forced", mirror, suffix.flip(1).contiguous()),
              ("free_reentered", cpu, None))
    for names in (("teacher",), ("original", "grouped")):
        w = graphs[names[0]].w
        for stage, inputs, fixed in states:
            w.install(False)
            actual = old.prior.native_trace(w.model, old.prior.common.upload(inputs, w.model.device), fixed)
            w.install(True)
            for name in names:
                g = graphs[name]
                evidence[name][stage] = parity_trace(actual, trace(w.model, g.prefill, g.decode, inputs, fixed))
    passed = all(current.proof_ok(x, 2, length) for arm in evidence.values() for x in arm.values())
    return passed, evidence


def bitwise(a, b):
    return int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))


def local_proof(graphs, cpu):
    previous, grouped = graphs["original"], graphs["grouped"]
    hidden = {}

    def save_hidden(i, _module, args):
        hidden[i] = args[0].detach()

    with ExitStack() as scope:
        for i, layer in enumerate(previous.model.model.layers):
            hook = layer.self_attn.q_proj.register_forward_pre_hook(lambda m, a, j=i: save_hidden(j, m, a))
            scope.callback(hook.remove)
        scope.enter_context(previous.compact.active())
        previous.model(input_ids=old.prior.common.upload(cpu, previous.model.device), use_cache=False, logits_to_keep=1)
    evidence = []
    for i, x in hidden.items():
        a, b = (g.compact.pairs[i].normalized(x) for g in (previous, grouped))
        evidence.append({"layer": i, "shape": list(x.shape), "different_bf16_qk": [bitwise(u, v) for u, v in zip(a, b, strict=True)]})
    if len(evidence) != 32:
        raise ValueError("Unable to inspect every real prefill attention input")
    return evidence, {i: hidden[i] for i in LAYERS}


def local_timing(graphs, hidden, plan):
    device = graphs["original"].model.device
    local = []
    for i, x in hidden.items():
        kernels = {}
        outputs = {}
        for role in ("original", "grouped"):
            pair = graphs[role].compact.pairs[i]
            side = torch.cuda.Stream(device=device)
            caller = torch.cuda.current_stream(device)
            side.wait_stream(caller)
            with torch.cuda.stream(side):
                for _ in range(2):
                    pair.normalized(x)
            caller.wait_stream(side)
            kernel = torch.cuda.CUDAGraph()
            with torch.cuda.graph(kernel, stream=side):
                outputs[role] = pair.normalized(x)
            kernel.replay()
            kernels[role] = kernel
        for a, b in zip(outputs["original"], outputs["grouped"], strict=True):
            if bitwise(a, b):
                raise ValueError("Local graph capture changed its paired BF16 projection")
        rows = []
        for j in range(plan["local_rounds"]):
            order = ("original", "grouped") if j % 2 == 0 else ("grouped", "original")
            times = {}
            for role in order:
                start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(plan["local_replays_per_arm"]):
                    kernels[role].replay()
                stop.record()
                stop.synchronize()
                times[role] = start.elapsed_time(stop) / plan["local_replays_per_arm"]
            rows.append(times)
        local.append({"layer": i, "ms_per_replay": rows})
    return local


def summarize(rows, plan):
    by_kind = {kind: [r for r in rows if r["kind"] == kind] for kind in ("real", "sham")}
    result = {}
    for a, b, kind in (("grouped", "teacher", "real"), ("grouped", "original", "real"),
                       ("original", "teacher", "real"), ("B", "A", "sham")):
        blocks = by_kind[kind]
        rng = np.random.default_rng(plan["bootstrap_seed"])
        sample = rng.integers(len(blocks), size=(plan["bootstrap_replicates"], len(blocks)))
        contrast = {}
        for field in ("wall_ms", "cuda_ms", "ttft_ms", "ttft_cuda_ms", "decode_ms_per_token"):
            before, after = [np.array([np.mean([t[field] for t in block["requests"] if t["label"] == label])
                                        for block in blocks]) for label in (b, a)]
            delta = 100 * (after / before - 1)
            contrast[field] = {"median_percent": float(np.median(delta)),
                               "ci95_percent": np.quantile(np.median(delta[sample], axis=1), [.025, .975]).tolist(),
                               "mean_absolute_difference_ms": float((after - before).mean())}
        result[f"{a}_vs_{b}"] = contrast
    result["engineering_request_upper_pass"] = result["grouped_vs_teacher"]["wall_ms"]["ci95_percent"][1] <= plan["request_upper_limit_percent"]
    return result


def measure(plan, graphs, evidence, cpu, suffix, output, index):
    rows = []
    gpu = output / "gpu.csv"
    raw = output / "rounds.jsonl"
    fields = "timestamp,index,memory.free,utilization.gpu,utilization.memory,clocks.sm,power.draw"
    with gpu.open("x") as gpu_log, raw.open("x") as records, subprocess.Popen(
        ["stdbuf", "-oL", "nvidia-smi", "-i", str(index), f"--query-gpu={fields}",
         "--format=csv,noheader,nounits", "-l", "1"], stdout=gpu_log, stderr=subprocess.STDOUT, text=True
    ) as observer:
        try:
            for i, block in enumerate(plan["warmup"] + plan["rounds"]):
                item = {**block, "monotonic_start": monotonic(), "requests": []}
                for label in block["order"]:
                    role = label if block["kind"] == "real" else "teacher"
                    timing = graphs[role].measure(cpu, suffix)
                    if timing["ids"] != evidence[role]["forced"]["old_ids"]:
                        raise ValueError("Timing changed previously checked delivered IDs")
                    item["requests"].append({**timing, "label": label, "role": role})
                item["monotonic_end"] = monotonic()
                if i >= len(plan["warmup"]):
                    rows.append(item)
                    records.write(json.dumps(item, allow_nan=False) + "\n")
                    records.flush()
                    if len(rows) % 8 == 0:
                        print("blocks", len(rows), "/", len(plan["rounds"]), flush=True)
        finally:
            observer.terminate()
    return summarize(rows, plan) | {"raw_sha256": {f.name: sha256(f) for f in (gpu, raw)}}


@torch.inference_mode()
def run(plan, kind, index):
    folder = ROOT / f"{kind}_gpu{index}"
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease_path.open("r+") as lease, patch.object(old, "GPU", index):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = old.snapshot()
        if initial["memory.free"] < plan["minimum_free_mib"]:
            raise RuntimeError("Insufficient free H100 capacity for three resident graph pairs")
        folder.mkdir(exist_ok=False)
        old.validate(old.freeze())
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        weights = {r: current.Weight(r, plan["models"][r], device) for r in old.ROLES}
        case = plan["cases"][kind]
        cpu, suffix = current.tensor_inputs(case, 2, device)
        seed = cpu.flip(0).contiguous().pin_memory()
        with ExitStack() as scope:
            for w in weights.values():
                scope.enter_context(olmo_layer_rope(w.model))
            graphs = build(weights, cpu, seed, plan["policy"])
            local, hidden = local_proof(graphs, cpu)
            report = {"protocol_sha256": sha256(LOCK), "cohort": kind, "device": index, "gpu_before_load": initial,
                      "local": local, "capture": {r: g.creation for r, g in graphs.items()}}
            if any(any(row["different_bf16_qk"]) for row in local):
                save(folder / "result.json", report)
                print("local bitwise failed", local, flush=True)
                return
            exact, evidence = proof(graphs, cpu, suffix, case["length"])
            report.update(bitwise_gate=exact, proof=evidence, gpu_before=old.snapshot(), processes_before=old.processes())
            save(folder / "result.json", report)
            print("bitwise", exact, flush=True)
            if exact:
                report["local_timing"] = local_timing(graphs, hidden, plan)
                report["timing"] = measure(plan, graphs, evidence, cpu, suffix, folder, index)
                print("timing", {k: v["wall_ms"] for k, v in report["timing"].items() if k.endswith(("teacher", "original", "A"))}, flush=True)
            report["gpu_after"] = old.snapshot()
            report["processes_after"] = old.processes()
            save(folder / "result.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--cohort", choices=tuple(LENGTHS), default="c4")
    parser.add_argument("--device", type=int, choices=(3, 5, 6), default=3)
    args = parser.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), {k: [x["id"] for x in v["requests"]] for k, v in plan["cases"].items()}, flush=True)
    if args.action == "run":
        run(plan, args.cohort, args.device)
