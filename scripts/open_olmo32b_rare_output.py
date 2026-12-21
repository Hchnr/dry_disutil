"""Independently load a complete 32B vocabulary-head experiment directory."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import olmo32b_rare_output_mass as artifact
from safetensors import safe_open
from safetensors.torch import load_file
import torch


def load(folder, devices):
    folder = Path(folder)
    manifest = artifact.base.read(folder / artifact.accepted.MANIFEST)
    index = artifact.base.read(folder / artifact.INDEX)["weight_map"]
    head = folder / index["lm_head.weight"]
    keys = ("lm_head.weight", "lm_head.basis", "lm_head.coefficients", "lm_head.bias")
    if {index[k] for k in keys} != {head.name}:
        raise ValueError("Head tensors must come from the same actual output shard")
    ints = folder / artifact.LAYOUT
    if artifact.shared.sha256(ints) != manifest["files"][ints.name]:
        raise ValueError("Output index does not match the sealed bundle")
    rows = load_file(ints, device=str(devices[0]))["output_logical_rows"].long()
    if rows.sort().values.tolist() != list(range(manifest["vocab_size"])):
        raise ValueError("Output index must cover the entire logical vocabulary exactly once")
    with safe_open(head, framework="pt") as handle:
        sizes = {k: tuple(handle.get_slice(k).get_shape()) for k in keys}
    weight, basis, coefficient, bias = (sizes[k] for k in keys)
    if (len(basis) != 2 or coefficient != (bias[0], basis[0]) or weight[1] != basis[1]
            or weight[0] + bias[0] != manifest["vocab_size"]):
        raise ValueError("Packed head shapes do not describe the complete vocabulary")
    factory = artifact.work.loader.AutoModelForCausalLM.from_config

    def make(config, **kwargs):
        model = factory(config, **kwargs)
        params = {k: torch.empty(s, dtype=torch.bfloat16, device="meta") for k, s in sizes.items()}
        model.set_output_embeddings(artifact.RareReadout(params, rows))
        return model

    with patch.object(artifact.work.loader.AutoModelForCausalLM, "from_config", side_effect=make), \
            patch.object(artifact.multi, "ROLE", manifest["role"]):
        model = artifact.multi.load_multi(folder, devices)
    if sum(x.numel() for x in model.parameters()) != manifest["physical_parameters"]:
        raise ValueError("The independently loaded model differs from its physical parameter count")
    return model


@torch.inference_mode()
def probe(folder, devices):
    model = load(folder, devices)
    manifest = artifact.base.read(folder / artifact.accepted.MANIFEST)
    with artifact.shared.olmo_layer_rope(model):
        receipt = artifact.work.generation_check(model, {"mask": manifest["tail_ids"]})
    if (receipt["native"] != receipt["repeated_without_cache"]
            or receipt["complete_id_count"] != manifest["vocab_size"]):
        raise ValueError("The physical bundle did not pass the native generation probe")
    return receipt | {"parameters": manifest["physical_parameters"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--devices", nargs=2, type=int, default=(0, 2))
    args = cli.parse_args()
    with ExitStack() as locks:
        for gpu in sorted(set(args.devices)):
            lease = locks.enter_context((artifact.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        devices = [torch.device(f"cuda:{gpu}") for gpu in args.devices]
        print(probe(args.folder, devices))
