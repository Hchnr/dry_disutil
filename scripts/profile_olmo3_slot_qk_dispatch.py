"""Inspect native Q/K CUDA dispatch and one aligned-width counterfactual."""

import argparse
import json
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median

import bench_olmo3_ragged_slot_delivery as bench
import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

REPORT = Path("reports/query_compact/olmo3_ragged_slot_delivery")
LAYERS = (0, 15, 31)
ROUNDS = 5


def capture(model, inputs, *, packed):
    grabbed = {}
    layers = model.model.layers

    def hook(i):
        def accumulate(_module, args):
            grabbed[i] = args[0]
        return accumulate

    with ExitStack() as scope:
        scope.enter_context(olmo_layer_rope(model))
        scope.enter_context(CompactPrefillRows(model).active() if packed else nullcontext())
        for i in LAYERS:
            scope.callback(layers[i].self_attn.q_proj.register_forward_pre_hook(hook(i)).remove)
        model(inputs, use_cache=True, logits_to_keep=1)
    return grabbed


def sample(hidden, weight):
    torch.cuda.synchronize(hidden.device)
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    result = F.linear(hidden, weight)
    b.record()
    b.synchronize()
    return a.elapsed_time(b), result


def probe(hidden, weight, *, packed):
    n = weight.shape[0]
    weights = {"original": weight}
    if packed:
        weights["pad128"] = F.pad(weight, (0, 0, 0, (-n) % 128))
    work, outputs, launches = {}, {}, {}
    for i in range(ROUNDS + 1):
        order = tuple(weights) if i % 2 == 0 else tuple(reversed(weights))
        for name in order:
            elapsed, outputs[name] = sample(hidden, weights[name])
            if i:
                work.setdefault(name, []).append(elapsed)
    for name, x in weights.items():
        with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as step:
            F.linear(hidden, x)
            torch.cuda.synchronize(hidden.device)
        launches[name] = [event.name for event in step.events() if str(event.device_type).endswith(".CUDA")]
    differences = {}
    for name, data in outputs.items():
        bits = outputs["original"].contiguous().view(torch.int16)
        tested = data[..., :n].contiguous().view(torch.int16)
        differences[name] = int((bits != tested).sum().item())
    return {"columns": {k: x.shape[0] for k, x in weights.items()}, "native_launches": launches,
            "all_times_ms": work, "median_ms": {k: median(x) for k, x in work.items()},
            "checked_BF16": outputs["original"].numel(), "different_BF16": differences}


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    torch.use_deterministic_algorithms(True)
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    cases, paths = {}, {}
    for domain in ("pg19", "c4"):
        source = REPORT / f"{domain}_restore" / "protocol.json"
        plan = json.loads(source.read_text())
        row = max(plan["requests"], key=lambda data: len(data["prompt"]))
        cases[domain] = row
        paths[str(source)] = sha256(source)
    save(directory / "protocol.json", {"sha256": {**paths, str(Path(__file__)): sha256(Path(__file__))},
         "device": str(device), "layers": [i + 1 for i in LAYERS], "iterations": ROUNDS,
         "real_input_prompts": {name: {"id": r["id"], "tokens": len(r["prompt"])} for name, r in cases.items()},
         "scope": "Evaluate untouched native GEMM dispatch on real prefill activations from the named checkpoint "
                  "and one padded-width counterfactual without changing the benchmarked model or runtime."})
    results = {}
    for name, path in (("teacher", bench.TEACHER), ("student", bench.STUDENT)):
        model = bench.load_checkpoint(path, device)
        packed = name == "student"
        for domain, row in cases.items():
            ids = torch.tensor([row["prompt"]], device=device)
            values = capture(model, ids, packed=packed)
            proof = {}
            for n in LAYERS:
                layer = model.model.layers[n].self_attn
                for role, proj in (("Q", layer.q_proj), ("K", layer.k_proj)):
                    weight = proj.weight[:-1] if packed and proj.diagonal else proj.weight
                    proof[f"{n+1}:{role}"] = probe(values[n], weight, packed=packed)
            results[f"{domain}:{name}"] = proof
            save(directory / "dispatch.json", results)
            print(domain, name, proof["16:Q"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
