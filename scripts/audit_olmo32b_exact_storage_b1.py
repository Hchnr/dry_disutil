"""Cold-open both exact storage formats and compare native B1 outputs on one H100."""

import argparse
import fcntl
import gc
import hashlib
from pathlib import Path
from time import perf_counter

import torch

import bench_olmo32b_packed_gain_runtime as paired
import olmo32b_exact_storage as storage

packed = storage.packed
REPORT = storage.REPORT
LOCK = REPORT / "native_b1_protocol.json"
RESULT = REPORT / "native_b1_exact.json"
PROMPT = paired.PROMPT
LENGTHS = (256, 3584)


def freeze(device):
    root = storage.read(REPORT / "physical_storage.json")
    if storage.sha(storage.OUT / "storage.json") != root["storage_sha256"]:
        raise ValueError("The stored checkpoint changed after its verified construction")
    old = storage.read(PROMPT)["prompt"]["ids"]
    if len(old) != LENGTHS[-1]:
        raise ValueError("Expected the archived native PG-19 B1 prompt")
    plan = {
        "pins": {str(path): storage.sha(path) for path in
                 (Path(__file__), Path(storage.__file__), Path(paired.__file__), PROMPT, storage.LOCK,
                  REPORT / "physical_storage.json", storage.PARENT / storage.MANIFEST,
                  storage.OUT / storage.MANIFEST, storage.OUT / "storage.json")},
        "device": str(device), "accelerator": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "lengths": list(LENGTHS), "requests": {str(length): old[:length] for length in LENGTHS},
        "steps": paired.native.STEPS, "parameters": root["same_native_parameter_count"],
        "scope": "Load the fully admitted packed reference and independently cold-load the lossless storage bundle "
                 "in that order, one model resident at a time on the same H100. Check complete BF16 prefill "
                 "logits and all 24 cached decode logits, greedy IDs and all 64 retained K/V tensors. The storage "
                 "decoder costs are measured separately from native loading. Cold-open wall times are order-sensitive.",
    }
    if LOCK.exists() and storage.read(LOCK) != plan:
        raise ValueError("Frozen B1 audit changed")
    if not LOCK.exists():
        storage.write_json(LOCK, plan)
    return plan


def bytes_of(value):
    if value.dtype != torch.bfloat16:
        raise ValueError("Expected only complete BF16 logits/KV in the native witness")
    return value.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def checks(model, cases, device):
    result = {}
    with packed.shared.olmo_layer_rope(model):
        for key, ids in cases.items():
            prefix = torch.tensor([ids], device=device)
            prompt = paired.full_prompt_logits(model, prefix)
            stream, (logits, cache) = paired.native.stream(model, prefix, [device], audit=True)
            flat = hashlib.sha256()
            for row in logits:
                flat.update(bytes_of(row))
            values = sum(row.numel() for row in logits)
            layers = []
            for layer in cache.layers:
                layers.append({k: {"shape": list(getattr(layer, k).shape),
                                   "sha256": hashlib.sha256(bytes_of(getattr(layer, k))).hexdigest()}
                               for k in ("keys", "values")})
            if len(layers) != 64 or values != 24 * 100278 or prompt["values"] != len(ids) * 100278:
                raise ValueError("Incomplete model witness")
            result[key] = {"prompt_logits": prompt, "decode_all_logits_sha256": flat.hexdigest(),
                           "decode_logits_values": values, "delivered": stream["delivered"], "kv_layers": layers,
                           "kv_elements": sum(torch.tensor(v["shape"]).prod().item()
                                              for layer in layers for v in layer.values())}
            del logits, cache
            print("B1 exact witness", key, prompt["sha256"], flat.hexdigest(), flush=True)
    return result


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    before = perf_counter()
    reference = packed.load_packed(storage.PARENT, [device, device])
    timings = {"native_reference_load_seconds": perf_counter() - before}
    baseline = checks(reference, plan["requests"], device)
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    t = perf_counter()
    encoded, receipt = storage.open_model(storage.OUT, [device, device], scratch_parent=storage.OUT.parent)
    timings.update(receipt | {"final_total_seconds": perf_counter() - t})
    native = checks(encoded, plan["requests"], device)
    if baseline != native or sum(v.numel() for v in encoded.parameters()) != plan["parameters"]:
        raise ValueError("Encoded storage changes the physical native model or bitwise model outputs")
    del encoded
    gc.collect()
    torch.cuda.empty_cache()
    storage.write_json(RESULT, {"protocol_sha256": storage.sha(LOCK), "all_bitwise": True, "timings": timings,
                                "witness": native, "unchanged_parameters": plan["parameters"]})
    print("Exact native archive audit passed", timings, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, choices=(5,), default=5)
    args = cli.parse_args()
    with (packed.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.gpu)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(torch.device(f"cuda:{args.gpu}"))
