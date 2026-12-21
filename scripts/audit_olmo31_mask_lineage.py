"""Compare zero-data FFN rankings across Code versions and their two fusions."""

import argparse
import gc
import hashlib
import json
from itertools import combinations
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo2_ffn_diagonal_propagation import measure_masks

from scripts import transfer_olmo31_ffn128_topology as transfer
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


@torch.inference_mode()
def run(device):
    locked = transfer.freeze()
    layers = read_json(transfer.REFERENCE)["ffn"]
    rescore = transfer.receipt("code31_rescore")
    revised = read_json(rescore)
    verify(transfer.LOCK, revised["protocol_sha256"])
    masks = {"old_fusion": [x["removed"] for x in layers], "code31": revised["ffn_indices"]}
    old_code = Path("data/models/olmo-code")
    source = old_code / "source.json"
    for shard in read_json(source)["entries"]:
        if shard["path"].endswith(".safetensors"):
            verify(old_code / shard["path"], shard["lfs"]["oid"])
    transfer.verify_source("fused31", locked)
    config = read_json(transfer.budget.ART / "ffn128/config.json")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    times = {}
    for role, path in (("old_code", old_code), ("new_fusion", transfer.SOURCE["fused31"])):
        transfer.compat(read_json(path / "config.json"), config)
        teacher = load_checkpoint(path, device)
        masks[role], _, times[role] = measure_masks(
            teacher, locked["ranking"] | {"removed_per_layer": 128}, device, diagonal=True
        )
        del teacher
        torch.cuda.empty_cache()
        gc.collect()
    groups = {}
    for first, second in combinations(masks, 2):
        overlap = [len(set(a) & set(b)) for a, b in zip(masks[first], masks[second], strict=True)]
        groups[f"{first}__{second}"] = {"per_layer": overlap, "total": sum(overlap),
                                        "eight_layer_blocks": [sum(overlap[i:i + 8]) for i in range(0, 32, 8)]}
    out = {"protocol_sha256": sha(transfer.LOCK), "script_sha256": sha(Path(__file__)),
           "sources": {str(p): sha(p) for p in (transfer.REFERENCE, rescore, source, transfer.RECEIPTS["fused31"])},
           "rankings": {name: hashlib.sha256(json.dumps(rows).encode()).hexdigest() for name, rows in masks.items()},
           "new_analytic_rankings": times, "counts": groups, "tokens": 0, "forwards": 0, "backwards": 0}
    write_json(transfer.REPORT / "mask_lineage.json", out)
    print({k: v["eight_layer_blocks"] for k, v in groups.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args().device)
