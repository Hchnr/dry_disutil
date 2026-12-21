"""Run the frozen energy oracle with capture-compatible constant row indexes."""

import argparse
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.fusion_export import Weights
from scripts import repair_fused_qk_energy as energy
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


def install(model, device):
    source = Weights(energy.DENSE)
    for file, checksum in read_json(energy.cohort.MODELS["anchor"])["shards"].items():
        verify(energy.DENSE / file, checksum)
    for key, (layer, kind, _) in energy.projection_inventory().items():
        projection = getattr(model.model.layers[layer].self_attn, f"{kind}_proj")
        dense = source.tensor(key, device)
        dropped = torch.ones(projection.out_features, dtype=torch.bool, device=device)
        dropped[projection.keep] = False
        ids = dropped.nonzero(as_tuple=True)[0]
        old = projection.forward

        def exact(self, hidden, *, dense=dense, indexes=ids, old=old):
            result = old(hidden)
            values = F.linear(hidden, dense).index_select(-1, indexes).float()
            result[..., self.energy_slot] = values.square().sum(-1).sqrt().to(result.dtype)
            return result

        projection.forward = MethodType(exact, projection)


def run(stages, device):
    energy.freeze()
    record = energy.REPORT / "oracle_capture_protocol.json"
    info = {"energy_protocol_sha256": sha(energy.LOCK), "runner_sha256": sha(Path(__file__)),
            "recovery": "CUDA graph cannot capture the boolean gather's dynamic nonzero. "
                        "Materialize its exact sorted row indices before capture and use index_select. "
                        "No generation was saved by the failed attempt.",
            "invariant": "Preserve sorted gathering, full teacher Q/K matmul, FP32 sum, BF16 cast, "
                         "and original model/runtime/cases."}
    energy.previous.seal(record, info)
    with patch.object(energy, "install_oracle", install):
        for stage in stages:
            energy.run(stage, "oracle", device)
    for stage in stages:
        path = energy.WORK / f"{stage}_oracle.json"
        write_json(energy.REPORT / f"{stage}_oracle_receipt.json",
                   {"oracle_capture_protocol_sha256": sha(record), "raw_sha256": sha(path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--stages", nargs="+", choices=energy.STAGES, default=energy.STAGES)
    args = parser.parse_args()
    run(args.stages, args.device)
