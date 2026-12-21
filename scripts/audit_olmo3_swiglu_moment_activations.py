"""Measure complete FFN mixture error at common native and Gaussian inputs."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_think_complementarity as prior
from scripts import olmo3_swiglu_moment_interpolation as build
from scripts.ifeval_run import sha, verify, write_json

CLOSED = prior.REPORT / "closed_code_protocol.json"
LOCK = build.REPORT / "activation_protocol.json"
OUT = build.REPORT / "activation_comparison.json"
SEED = 201721
CHUNK = 256
REGIMES = ("real_states", "unit_gaussian", "token_rms_gaussian")


def freeze():
    if LOCK.exists():
        p = prior.read(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        return p
    recipe, artifact = build.freeze(), prior.read(build.OUT)
    verify(build.LOCK, artifact["protocol_sha256"])
    pins = [Path(__file__), prior.LOCK, CLOSED, build.OUT, build.LOCK, Path("src/drydistill/olmo_decode.py")]
    p = {"pins": {str(f): sha(f) for f in pins}, "sources": recipe["sources"] | {"moments": artifact["model"]},
         "seed": SEED, "chunk": CHUNK,
         "scope": "Read exposed development input IDs after fixing the candidate. Compare full FP32 "
                  "FFN outputs on the exact same native input states and Gaussian controls. "
                  "The diagnostic reads no task results and does not select weights."}
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def capture(model, prompts):
    states = [[] for _ in model.model.layers]
    with ExitStack() as hooks, decoder_layer_rope():
        for index, layer in enumerate(model.model.layers):
            def collect(_module, args, i=index):
                states[i].append(args[0][0].cpu())

            hooks.callback(layer.mlp.register_forward_pre_hook(collect).remove)
        decoder = Decoder(model, batch=1, context=256, graph=False)
        for row in prompts:
            decoder.prefill([row["input_ids"]], [0])
    return states


def ffn(x, weights):
    g, u, d = weights
    return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)


def score_layer(real, weights, generator):
    rms = real.square().mean(1, keepdim=True).sqrt()
    sums = torch.zeros((len(REGIMES), 3), dtype=torch.float64, device=real.device)
    for x, scale in zip(real.split(CHUNK), rms.split(CHUNK), strict=True):
        sample = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
        for regime, inputs in enumerate((x, sample, sample * scale)):
            target = torch.lerp(ffn(inputs, weights["anchor"]), ffn(inputs, weights["think"]), build.ALPHA)
            first = ffn(inputs, weights["mixed"])
            second = ffn(inputs, weights["moments"])
            sums[regime] += torch.stack((target.square().sum(dtype=torch.float64),
                                         (first - target).square().sum(dtype=torch.float64),
                                         (second - target).square().sum(dtype=torch.float64)))
    return dict(zip(REGIMES, sums.tolist(), strict=True)), float(rms.median())


def summary(first, second):
    return {"mixed_loss": first, "moments_loss": second, "relative_loss_change_pct": (second / first - 1) * 100}


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    generator = torch.Generator(device=device).manual_seed(p["seed"])
    prompts = {"math": prior.read(prior.LOCK)["rows"]["math"], "code": prior.read(CLOSED)["rows"]}
    with ExitStack() as stack:
        lease = stack.enter_context((build.WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        sources = {role: build.reference.Checkpoint(stack, spec) for role, spec in p["sources"].items()}
        model = prior.common.load_model(Path(p["sources"]["mixed"]["path"]), device)
        states = {domain: capture(model, rows) for domain, rows in prompts.items()}
        del model
        records = []
        for index in range(32):
            weights = {r: tuple(s.tensor(name).to(device).float() for name in build.keys(index))
                       for r, s in sources.items()}
            for domain, inputs in states.items():
                real = torch.cat(inputs[index]).to(device).float()
                data, rms = score_layer(real, weights, generator)
                records.append({"layer_zero_based": index, "domain": domain, "tokens": len(real),
                                "token_rms_median": rms, "result": {
                                    k: summary(first, second) | {"target_energy": energy}
                                    for k, (energy, first, second) in data.items()}})
            print(index, *(round(r["result"]["real_states"]["relative_loss_change_pct"], 2)
                           for r in records[-2:]), flush=True)

    totals = {d: {k: summary(*[sum(r["result"][k][f"{role}_loss"] for r in records if r["domain"] == d)
                              for role in ("mixed", "moments")]) for k in REGIMES} for d in prompts}
    write_json(OUT, {"protocol_sha256": sha(LOCK), "totals": totals, "layers": records})
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    run(parser.parse_args().gpu)
