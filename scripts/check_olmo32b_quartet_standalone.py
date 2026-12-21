"""Compare normal inference from the standalone quartet against its physical overlay."""

import argparse
import fcntl
import gc
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import export_olmo32b_quartet_standalone as release
import score_sharded_olmo_qk as sharded
import torch
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

PROMPTS = (
    "The library kept a record of every edition, even when the cover had changed.",
    "At low tide the river left shallow pools between the rocks.",
)


def from_model(net, ids):
    state = {}
    with olmo_layer_rope(net):
        for index, context in enumerate(ids):
            context = context.to(net.get_input_embeddings().weight.device)
            prefix = net(input_ids=context, use_cache=True, logits_to_keep=0)
            next_id = prefix.logits[:, -1].argmax(-1, keepdim=True)
            step = net(input_ids=next_id, past_key_values=prefix.past_key_values,
                       use_cache=True, logits_to_keep=1)
            layers = step.past_key_values.layers
            state[index] = {
                "prefix_logits": prefix.logits.cpu(),
                "step_logits": step.logits.cpu(),
                "step_input": next_id.cpu(),
                "kv": [(layer.keys.cpu(), layer.values.cpu()) for layer in layers],
            }
    return state


def compare(original, packed):
    result = {}
    for index, reference in original.items():
        candidate = packed[index]
        for key in ("prefix_logits", "step_logits", "step_input"):
            a, b = reference[key], candidate[key]
            if a.dtype != b.dtype or a.shape != b.shape or not a.view(torch.uint8).equal(b.view(torch.uint8)):
                raise ValueError(f"The package changed native inference: request {index} {key}")
        for old, new in zip(reference["kv"], candidate["kv"], strict=True):
            for a, b in zip(old, new, strict=True):
                if a.dtype != b.dtype or a.shape != b.shape or not a.view(torch.uint8).equal(b.view(torch.uint8)):
                    raise ValueError(f"The package changed native KV: request {index}")
        result[index] = {
            "prefix_logits": reference["prefix_logits"].numel(), "decode_logits": reference["step_logits"].numel(),
            "kv_layers": len(reference["kv"]), "first_ids": reference["step_input"].tolist(),
        }
    return result


@torch.inference_mode()
def run(package, device):
    package = package.resolve()
    tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
    ids = [torch.tensor(tokenizer.encode(p, add_special_tokens=False).ids)[None] for p in PROMPTS]
    indices = set()
    real = sharded.safe_open

    def only_package(path, *args, **kwargs):
        path = Path(path).resolve()
        if not path.is_relative_to(package):
            raise ValueError(f"Model loading accessed a tensor outside the standalone directory: {path}")
        indices.add(path.name)
        return real(path, *args, **kwargs)

    devices = [str(device), "cpu"]
    with patch.object(sharded, "safe_open", only_package):
        packed = release.load_standalone(package, devices)
        actual = from_model(packed, ids)
    if len(indices) != 14:
        raise ValueError("The standalone loader did not read the complete sharded index")
    del packed
    gc.collect()
    original = release.load_variable_sharded(release.SOURCE, devices, 41, release.OVERLAY)
    reference = from_model(original, ids)
    status = {
        "package_manifest_sha256": sha256(package / "standalone.json"),
        "verified_native_requests": compare(reference, actual), "device": str(device),
        "package_tensor_files_opened": sorted(indices),
        "scope": "The guarded standalone phase loads only package tensor files. The original "
                 "physical overlay is loaded afterwards to compare native inference under the same device settings.",
    }
    suffix = "_cuda" if device.type == "cuda" else ""
    save(release.LANGUAGE / f"standalone_native_parity{suffix}.json", status)
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=release.DEFAULT_PACKAGE)
    parser.add_argument("--cuda-device", type=int)
    args = parser.parse_args()
    torch.set_num_threads(12)
    device = torch.device("cpu" if args.cuda_device is None else f"cuda:{args.cuda_device}")
    lease_path = release.ROOT.parent / f"cuda{args.cuda_device}.lease"
    with (lease_path.open("r+") if device.type == "cuda" else nullcontext()) as lease:
        if lease is not None:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(device)
        run(args.package, device)
