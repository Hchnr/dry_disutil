"""Separate a fixed gain-only ceiling from the free Q/K projection rank floor."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

from drydistill import rope_gain_merge as weights
from scripts import olmo31_joint_gain_rounding as base
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_rope_rms_preserving_fusion import kernel_inner
from scripts.query_plane_merge_scan import adjacent_rank_one_tail

LOCK = base.REPORT / "projection_rank_protocol.json"
OUT = base.REPORT / "projection_rank_floor.json"


def effective_plane(rows, gain):
    value = rows * gain.double()[..., None]
    return torch.complex(value[:, 0], value[:, 1])


def errors(midpoint, expert0, expert1):
    q_mid, k_mid = midpoint
    q0, k0 = expert0
    q1, k1 = expert1
    q_axes = torch.stack((q0, q1), dim=1) * .5
    k_axes = torch.stack((k0, k1), dim=1)
    floor, target_energy, _ = (value.flatten() for value in adjacent_rank_one_tail(q_axes, k_axes))
    midpoint_loss = (
        target_energy + kernel_inner(q_mid, k_mid, q_mid, k_mid)
        - kernel_inner(q_mid, k_mid, q0, k0) - kernel_inner(q_mid, k_mid, q1, k1)
    ).clamp_min(0.)
    if bool((floor > midpoint_loss + 1e-10 * target_energy.clamp_min(1e-24)).any()):
        raise ValueError("The midpoint is a feasible complex rank-one operator")
    return midpoint_loss, floor, target_energy


def freeze(plan):
    if LOCK.exists():
        stored = base.READ(LOCK)
        for key, digest in stored["pins"].items():
            verify(Path(key), digest)
        return stored
    dependencies = (
        Path(__file__), base.LOCK, Path("scripts/query_plane_merge_scan.py"),
        Path("scripts/olmo3_rope_rms_preserving_fusion.py"),
        Path("src/drydistill/rope_gain_merge.py"), base.REPORT / "activation_response.json",
    )
    record = {
        "pins": {str(p): sha(p) for p in dependencies},
        "heads": plan["heads"], "layers": plan["layers"],
        "method": "For each same-frequency two-coordinate plane, use the identical isotropic RMS "
                  "normalization proxy as the joint gain rounding experiment. A real Q/K row pair "
                  "forms a complex rank-one score kernel, whose real and imaginary coefficient "
                  "errors sum to the phase objective. The equally weighted teacher average has rank "
                  "at most two. Report the exact smaller squared singular value from its two Gram "
                  "matrices as the best free real Q/K projection-pair error. This oracle does not "
                  "constrain BF16 representability, real input-dependent RMS, or cross-plane terms.",
    }
    write_json(LOCK, record)
    return record


@torch.inference_mode()
def run():
    plan = base.freeze()
    record = freeze(plan)
    if OUT.exists():
        verify(LOCK, base.READ(OUT)["protocol_sha256"])
        return
    head_count = record["heads"]
    stats = []
    with ExitStack() as stack:
        models = [base.writer.source.reference.Checkpoint(stack, plan["models"][role])
                  for role in ("half", "code", "math31")]
        for layer in range(record["layers"]):
            stem = f"model.layers.{layer}.self_attn."
            names = tuple(stem + f"{part}_norm.weight" for part in ("q", "k"))
            projections = tuple(stem + f"{part}_proj.weight" for part in ("q", "k"))
            gain_vectors = [weights.paired_gains(*(m.tensor(n) for n in names), head_count) for m in models]
            _, tie = weights.tie_alternatives(gain_vectors[1], gain_vectors[2], gain_vectors[0])
            pairs = [
                tuple(effective_plane(weights.paired_rows(m.tensor(k), head_count), gain)
                      for k, gain in zip(projections, gs.split(2, dim=-1), strict=True))
                for m, gs in zip(models, gain_vectors, strict=True)
            ]
            midpoint, floor, energy = errors(*pairs)
            tied = tie.any(dim=-1)
            stats.append({"layer": layer, "planes": len(midpoint), "tied_planes": int(tied.sum()),
                          "midpoint_loss": float(midpoint.sum()), "rank_one_error_floor": float(floor.sum()),
                          "teacher_mixture_energy": float(energy.sum()),
                          "midpoint_tied_loss": float(midpoint[tied].sum()),
                          "rank_one_tied_error_floor": float(floor[tied].sum())})
            print(layer, stats[-1]["midpoint_loss"], stats[-1]["rank_one_error_floor"], flush=True)
    sums = {key: sum(layer[key] for layer in stats) for key in stats[0] if key != "layer"}
    test = base.READ(base.REPORT / "activation_response.json")["gain_only_proxy_bound"]
    measured = sum(x["all"]["midpoint_loss"] for x in test)
    if abs(sums["midpoint_loss"] - measured) > 1e-8 * measured:
        raise ValueError("Rank floor and gain ceiling must use precisely the same phase objective")
    answer = {"protocol_sha256": sha(LOCK), "summary": sums, "layers": stats}
    write_json(OUT, answer)
    print(sums, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
