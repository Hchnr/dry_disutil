"""Offline diagnostics of fixed FFN exports, never used to fit the maps.

Both teachers supply their own natural hidden states. On each set of states
we compare every exported candidate with the double-width target, before and
after post-feedforward RMSNorm. Compare both the normalized double-width
output and the average of the separately normalized teacher outputs.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from .fusion import FFN
from .fusion_export import Weights, sha256, write_json

METRICS = ("pre_double", "post_double", "post_math", "post_code", "post_teacher_mean")


def _capture(source: Weights, ids, device, batch):
    from transformers import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(
            source.path,
            local_files_only=True,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
        )
        .model.eval()
        .to(device)
    )
    pieces = [[] for _ in model.layers]
    handles = []
    for layer, values in zip(model.layers, pieces):

        def store(module, args, chunks=values):
            chunks.append(args[0].detach().cpu())

        handles.append(layer.mlp.register_forward_pre_hook(store))
    try:
        for part in ids.split(batch):
            model(input_ids=part.to(device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return [torch.cat(v, dim=0) for v in pieces]


def run_ffn(ffn: FFN, x):
    # Float32 replay isolates distortion of the exported parameters from
    # decompositions of BF16 reductions across differently sized kernels.
    gate, up, down = ffn
    return F.linear(F.silu(F.linear(x, gate.float())) * F.linear(x, up.float()), down.float())


def postnorm(x, gain, eps):
    return gain * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))


def energy(z):
    return z.square().sum(dim=(-2, -1), dtype=torch.float64)


def layer_probe(a, b, candidates, layer, inputs, device):
    name = f"model.layers.{layer}.post_feedforward_layernorm.weight"
    eps = a.cfg["rms_norm_eps"]
    gain_a, gain_b = a.tensor(name, device).float(), b.tensor(name, device).float()
    gain = ((gain_a + gain_b) * 0.5).to(a.tensor(name, device).dtype).float()
    wa, wb = a.ffn(layer, device), b.ffn(layer, device)
    refs = []
    for x in inputs:
        u, v = run_ffn(wa, x), run_ffn(wb, x)
        target = (u + v) * 0.5
        refs.append((target, postnorm(target, gain, eps), postnorm(u, gain_a, eps), postnorm(v, gain_b, eps)))
    del wa, wb
    result = {}
    for kind, model in candidates.items():
        student, norm = model.ffn(layer, device), model.tensor(name, device).float()
        pairs = []
        for x, (pre, post, math_post, code_post) in zip(inputs, refs):
            y = run_ffn(student, x)
            z = postnorm(y, norm, eps)
            separate = (math_post + code_post) * 0.5
            errs = torch.stack(
                [
                    energy(y - pre),
                    energy(pre),
                    energy(z - post),
                    energy(post),
                    energy(z - math_post),
                    energy(math_post),
                    energy(z - code_post),
                    energy(code_post),
                    energy(z - separate),
                    energy(separate),
                ]
            )
            pairs.append(errs.T.cpu().numpy())
        result[kind] = np.stack(pairs)
        del student
    return result


def aggregate(err):
    # Sum squared errors before taking ratios; each document remains separately
    # available in the sidecar for paired uncertainty estimates.
    total = err.reshape(-1, 2 * len(METRICS)).sum(0)
    return {
        name: float(np.sqrt(total[i * 2] / max(total[i * 2 + 1], 1.0e-35))) for i, name in enumerate(METRICS)
    }


@torch.inference_mode()
def run(cfg, methods, device, probes, length=128, batch=8):
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    teachers = [Weights(cfg[k]) for k in ("math", "code")]
    candidates = {}
    for name in methods:
        folder = Path(cfg["output"]) / name
        if not (folder / "fusion.json").exists():
            raise FileNotFoundError(f"missing completion marker at {folder}")
        candidates[name] = Weights(folder)
    rows = [json.loads(line) for line in Path(probes).read_text().splitlines()]
    tok = Tokenizer.from_file(str(teachers[0].path / "tokenizer.json"))
    ids = torch.tensor([tok.encode(r["text"], add_special_tokens=False).ids[:length] for r in rows])
    if ids.shape != (len(rows), length):
        raise ValueError("short diagnostic text")
    captures = [_capture(t, ids, device, batch) for t in teachers]
    report = {name: [] for name in methods}
    for layer in range(teachers[0].cfg["num_hidden_layers"]):
        x = [c[layer].to(device=device, dtype=torch.float32) for c in captures]
        values = layer_probe(*teachers, candidates, layer, x, device)
        for name, v in values.items():
            report[name].append(v)
        print(f"layer {layer} complete after {time.perf_counter()-start:.1f}s", flush=True)
    masks = {"all": np.ones(len(rows), bool)}
    for field in ("domain", "split"):
        for v in sorted({r[field] for r in rows}):
            masks[v] = np.array([r[field] == v for r in rows])
    out = Path(cfg["results"])
    for name, layers in report.items():
        vals = np.stack(layers)  # [layer, input teacher, document, energy component]
        np.savez_compressed(
            out / f"{name}_probe.npz",
            energies=vals,
            ids=[r["id"] for r in rows],
            input_teachers=["math", "code"],
            splits=[r["split"] for r in rows],
            domains=[r["domain"] for r in rows],
            metrics=METRICS,
        )
        write_json(
            out / f"{name}_probe.json",
            {
                "method": name,
                "metric": "relative L2 error, sum of squares pooled across layers, examples and source inputs",
                "pre_double": "FFN output vs arithmetic mean of both teacher FFN outputs on the same input",
                "post_double": "vs pre_double target passed through the mean post-FFN norm",
                "post_math": "vs math FFN output passed through the math post-FFN norm",
                "post_code": "vs code FFN output passed through the code post-FFN norm",
                "post_teacher_mean": "vs mean of the two separately normalized teacher FFN outputs",
                "diagnostic_only": True,
                "teacher_input_tokens_each": ids.numel(),
                "sha256_probes": sha256(Path(probes)),
                "length": length,
                "batch": batch,
                "teacher_forward_calls_each": len(ids.split(batch)),
                "local_replay_calls_per_model": len(captures) * len(layers),
                "local_replay_tokens_per_model": len(captures) * len(layers) * ids.numel(),
                "replay_dtype": "float32",
                "run_methods": methods,
                "aggregate": {k: aggregate(vals[:, :, mask, :]) for k, mask in masks.items()},
                "per_layer": [aggregate(x) for x in layers],
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                "run_seconds": time.perf_counter() - start,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fusion.json"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["mean", "math_ffn", "code_ffn", "double", "pair", "allocate", "random"],
    )
    parser.add_argument("--probes", type=Path, default=Path("data/diagnostics/probes.jsonl"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda:2" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(8)
    run(
        json.loads(args.config.read_text()),
        args.methods,
        torch.device(args.device),
        args.probes,
        batch=args.batch,
    )
