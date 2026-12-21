"""Rebase the previously frozen physical edit onto Code 3.1 without new fitting."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from scripts import math_delta_path_protocol as old
from scripts import math_revision_trajectory_fold as fit
from scripts import math_revision_trajectory_protocol as protocol
from scripts.ifeval_run import sha, verify
from scripts.math_code_readiness import read_json

ROLE = "additive-transport-code31"
TARGET = protocol.ARTIFACTS / ROLE
LOCK = protocol.FOLDER / "additive_transport_plan.json"


def freeze():
    protocol.freeze()
    model = old.receipt("directional")
    verify(model, old.checked_run("holdout", "directional")["checkpoint_sha256"])
    return fit.seal(LOCK, {"source_sha256": sha(Path(__file__)), "revised_protocol_sha256": sha(protocol.LOCK),
                          "original_student_sha256": sha(model), "original_source_sha256": sha(old.receipt("code")),
                          "rule": "BF16(Code3.1 + (OriginalDirectedBF16 - Code3)) on the original 112 projections.",
                          "extra_fitting_positions": 0, "evaluation": "Post-fit weight-only control on frozen cohorts."})


@torch.inference_mode()
def export(plan, device):
    frozen = protocol.freeze()
    for role in ("code", "legacy"):
        protocol.verify_checkpoint(role, frozen)
    older_manifest = old.receipt("directional")
    verify(older_manifest, plan["original_student_sha256"])
    verify(old.receipt("code"), plan["original_source_sha256"])
    previous = read_json(older_manifest)
    for file, digest in previous["shards"].items():
        verify(older_manifest.parent / file, digest)
    weights = [Weights(protocol.MODELS["code"]), Weights(protocol.MODELS["legacy"]), Weights(older_manifest.parent)]
    anchor = weights[0]
    selected = set(previous["changed_tensors"])
    TARGET.mkdir(parents=True, exist_ok=True)
    if (TARGET / "fusion.json").exists():
        verify(LOCK, read_json(TARGET / "fusion.json")["transport_lock_sha256"])
        return
    stats = torch.zeros(3, dtype=torch.float64, device=device)
    record = {"method": ROLE, "lock_sha256": sha(protocol.LOCK), "transport_lock_sha256": sha(LOCK), "shards": {},
              "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    with ExitStack() as files:
        opened = [{name: files.enter_context(safe_open(w.path / name, framework="pt", device="cpu"))
                   for name in sorted(set(w.mapping.values()))} for w in weights]
        for file, incoming in opened[0].items():
            tensors = {}
            keys = incoming.keys()
            for key in keys:
                original = incoming.get_tensor(key)
                if key not in selected:
                    tensors[key] = original
                    continue
                a = original.to(device=device, dtype=torch.float32)
                before, edited = [r[w.mapping[key]].get_tensor(key).to(device=device, dtype=torch.float32)
                                  for r, w in zip(opened[1:], weights[1:], strict=True)]
                direction = edited - before
                new = (a + direction).bfloat16()
                realized = new.float() - a
                stats += torch.stack((realized.square().sum(dtype=torch.float64),
                                      (realized * (a - before)).sum(dtype=torch.float64),
                                      (realized - direction).square().sum(dtype=torch.float64)))
                tensors[key] = new.cpu()
            shared = None if selected.intersection(keys) else (anchor.path / file, anchor.source["weights"][file])
            saved, _ = _serialize(TARGET, file, tensors, record, shared=shared)
            with safe_open(saved, framework="pt", device="cpu") as check:
                if any(not torch.equal(w, check.get_tensor(k)) for k, w in tensors.items()):
                    raise ValueError(f"Physical shard differs from computed transport in {file}")
    if record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("Weight transport changed the parameter budget")
    actual, dot, rounding = stats.tolist()
    record.update(projections=len(selected), actual_squared_movement=actual, dot_with_upgrade=dot,
                  additive_rounding_square_error=rounding)
    finalize(ROLE, anchor, TARGET, {"results": str(protocol.WORK)}, record)
    print("transport", actual, dot, rounding, sha(TARGET / "fusion.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    torch.set_num_threads(4)
    export(freeze(), args.device)
