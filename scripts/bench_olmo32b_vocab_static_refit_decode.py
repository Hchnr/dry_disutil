"""Measure the graph-captured one-token embedding inside actual 32B greedy requests."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
from pathlib import Path
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import olmo32b_vocab_context_metric as experiment
import torch

from bench_olmo32b_vocab_single_token_graph import branchless_one_token

ROLE, NEW, ROUNDS = "static_refit", 24, 8
REPORT = experiment.REPORT / ROLE / "greedy_codec_graph"


def capture(codec, verify=False):
    eager = codec.forward
    device = codec.weight.device
    ids = torch.zeros((1, 1), dtype=torch.long, device=device)
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(8):
            branchless_one_token(codec, ids)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        buffer = branchless_one_token(codec, ids)

    def decode(x):
        if x.shape != ids.shape:
            return eager(x)
        ids.copy_(x)
        graph.replay()
        if verify and not eager(x).view(torch.int16).equal(buffer.view(torch.int16)):
            raise ValueError(f"Actual one-token embedding changed at ID {int(x.item())}")
        return buffer

    return decode


def request(model, prompt, accelerated=None, proof=False):
    codec = model.get_input_embeddings()
    mode = patch.object(codec, "forward", accelerated) if accelerated is not None else nullcontext()
    pending = prompt
    generated, scores, steps = [], [], []
    cache = None
    torch.cuda.synchronize(codec.weight.device)
    with mode:
        begin = perf_counter_ns()
        for _ in range(NEW):
            stamp = perf_counter_ns()
            out = model(input_ids=pending, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            pending = out.logits[:, -1:].argmax(dim=-1)
            generated.append(int(pending[0, 0]))
            steps.append((perf_counter_ns() - stamp) / 1e6)
            if proof:
                scores.append(out.logits.detach().cpu())
        elapsed = (perf_counter_ns() - begin) / 1e6
    result = {"ids": generated, "prefill_first_token_ms": steps[0], "later_mean_ms": float(np.mean(steps[1:])),
              "total_ms": elapsed}
    if proof:
        cache_pieces = [(layer.keys.detach().cpu(), layer.values.detach().cpu()) for layer in cache.layers]
        return result, torch.cat(scores, dim=1), cache_pieces
    return result


def paired(timings, field, rng):
    base = np.array([row["eager"][field] for row in timings])
    graph = np.array([row["graph"][field] for row in timings])
    draws = rng.integers(0, len(base), size=(10_000, len(base)))
    effects = 100 * (graph[draws].mean(1) / base[draws].mean(1) - 1)
    return {"eager_ms": float(base.mean()), "graph_ms": float(graph.mean()),
            "difference_pct": float(100 * (graph.mean() / base.mean() - 1)),
            "paired_request_95_pct": np.quantile(effects, [0.025, 0.975]).tolist()}


def compare(reference, other):
    logits_changed = reference[1].view(torch.int16).ne(other[1].view(torch.int16)).sum(-1)
    cache_changed = []
    cache_values = 0
    for layer, (head, counterpart) in enumerate(zip(reference[2], other[2], strict=True)):
        for field, a, b in zip(("K", "V"), head, counterpart, strict=True):
            changed = int(a.view(torch.int16).ne(b.view(torch.int16)).sum())
            if changed:
                cache_changed.append((layer, field, changed))
            cache_values += a.numel()
    return {"ids_match": reference[0]["ids"] == other[0]["ids"],
            "logit_bits_changed_per_step": logits_changed.flatten().tolist(),
            "cache_changed": cache_changed, "cache_values": cache_values}


def is_exact(comparison):
    return (comparison["ids_match"] and not any(comparison["logit_bits_changed_per_step"])
            and not comparison["cache_changed"])


@torch.inference_mode()
def run(devices):
    torch.set_float32_matmul_precision("highest")
    admission_path = experiment.REPORT / ROLE / "development.json"
    admission = experiment.base.read(admission_path)
    if not all(row["passes_2pct"] for row in admission.values()):
        raise ValueError("Timing expects the frozen dev-admitted static refit")
    folder = experiment.OUT / ROLE
    with patch.object(experiment.multi, "ROLE", ROLE):
        model = experiment.multi.load_multi(folder, devices)
    device = model.get_input_embeddings().weight.device
    corpus = experiment.GLOBAL / "protocol.json"
    records = experiment.base.read(corpus)["fresh"]["records"]
    rand = random.Random(392112)
    rng = np.random.default_rng(392112)
    report = {}
    with experiment.shared.olmo_layer_rope(model):
        accelerated = capture(model.get_input_embeddings())
        checked_capture = capture(model.get_input_embeddings(), verify=True)
        for row, length in zip(records[:2], (192, 384), strict=True):
            prompt = torch.tensor([row["ids"][:length]], device=device)
            eager = request(model, prompt, proof=True)
            control = compare(eager, request(model, prompt, proof=True))
            graph = request(model, prompt, checked_capture, proof=True)
            comparison = compare(eager, graph)
            del eager, graph
            check = {"prompt_length": length, "eager_repeat": control, "one_token_graph": comparison}
            experiment.shared.save(REPORT / f"parity_{length}.json", check)
            if not (is_exact(control) and is_exact(comparison)):
                raise ValueError(f"Model parity failed for {length} tokens. See parity_{length}.json")
            print(f"Verified cached generation for the {length}-token prompt", flush=True)
            rows = []
            for _ in range(ROUNDS):
                order = list(("eager", "graph"))
                rand.shuffle(order)
                responses = {name: request(model, prompt, accelerated if name == "graph" else None) for name in order}
                if responses["eager"]["ids"] != responses["graph"]["ids"]:
                    raise ValueError("Timed real requests changed greedy actions")
                rows.append(responses)
            report[str(length)] = {"id": row["id"], "bitwise_logits_values": NEW * model.config.vocab_size,
                                   "bitwise_cache_values": comparison["cache_values"], "raw": rows,
                                   "relative": {field: paired(rows, field, rng) for field in (
                                       "prefill_first_token_ms", "later_mean_ms", "total_ms")}}
    experiment.shared.save(REPORT / "result.json", {"requests": report, "greedy_steps": NEW, "paired_rounds": ROUNDS,
                           "model_parameters": sum(p.numel() for p in model.parameters()),
                           "same_model_manifest_sha256": experiment.shared.sha256(folder / experiment.MANIFEST),
                           "prompt_protocol_sha256": experiment.shared.sha256(corpus),
                           "timing_scope": "Single-stream B1 native 32B model, prefill and 24 actual greedy tokens. Only the one-token codec is captured."})
    print({k: v["relative"] for k, v in report.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, default=("cuda:1", "cuda:5"))
    args = parser.parse_args()
    devices = [torch.device(item) for item in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for i in sorted(d.index for d in devices):
            f = locks.enter_context((experiment.base.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(devices[0])
        run(devices)
