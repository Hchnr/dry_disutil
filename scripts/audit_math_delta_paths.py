"""Measure the real merged weights on the complete trajectories used by the tangent."""

import argparse

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_delta_path_protocol as protocol
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_delta_path_fold import FIT, FIT_LOCK, log_score


@torch.inference_mode()
def run(role, device):
    report = REPORTS / f"math_delta_path_{role}_trajectory_audit.json"
    if report.exists():
        raise FileExistsError(report)
    _, settings, _ = protocol.plan()
    lock, first = read_json(FIT_LOCK), read_json(FIT)
    verify(FIT_LOCK, first["fit_lock_sha256"])
    receipt = protocol.receipt(role)
    model_manifest = read_json(receipt)
    verify(protocol.LOCK, model_manifest["lock_sha256"])
    verify(FIT, model_manifest["fit_sha256"])
    for shard, digest in model_manifest["shards"].items():
        verify(receipt.parent / shard, digest)
    torch.cuda.set_device(device)
    model = load_model(receipt.parent, device)
    scores = {}
    tokens = 0
    with olmo_layer_rope(model):
        for pair in lock["pairs"]:
            for polarity in ("good", "bad"):
                record = {"input": pair["input"]} | pair[polarity]
                scores.setdefault(pair["id"], {})[polarity] = float(log_score(model, record, device, settings["stops"]))
                tokens += len(record["input"]) + len(record["continuation"])
        for original in lock["guards"]:
            scores[original["id"]] = {"guard": float(log_score(model, original, device, settings["stops"]))}
            tokens += len(original["input"]) + len(original["continuation"])
    pred = first["selected"]
    if role == "uniform":
        energy = first["group_energy"]
        density = sum(x * p for x, p in zip(energy, pred, strict=True)) / sum(energy)
        pred = [density] * len(pred)
    measured = {}
    for key, parts in scores.items():
        measured[key] = {}
        for label, score in parts.items():
            ref = first["anchor_scores"][key][label]
            linear = sum(x * y for x, y in zip(pred, first["gradient"][key][label], strict=True))
            measured[key][label] = {"anchor_score": ref, "merged_score": score,
                                    "predicted_change": linear, "actual_change": score - ref}
    result = {"role": role, "device": device, "native_checkpoint_sha256": sha(receipt),
              "fit_sha256": sha(FIT), "audit_input_tokens": tokens, "outputs": measured}
    write_json(report, result)
    print(role, sha(report), {key: [data[k]["actual_change"] for k in data] for key, data in measured.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=protocol.ROLES[2:])
    p.add_argument("--device", default="cuda:5")
    args = p.parse_args()
    run(args.role, args.device)
