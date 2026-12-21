"""Check an exactly dose-matched BF16 attention-output amplitude, using only weights."""

from pathlib import Path

import torch

from drydistill.fusion_export import Weights
from scripts import eval_olmo31_phase_selective_branch_gains as phase
from scripts.ifeval_run import sha, verify

ROOT = phase.ROOT.parent / "symmetric_attention_head_scale"
LOCK = ROOT / "protocol.json"
LAYERS, HEADS = (4, 8, 16, 24), (1, 9, 17, 25)
SCALE = 1 / 32


def freeze():
    anchor = phase.math.independent.checkpoint_sources()["fixed_masked"]
    p = {"source_sha256": sha(Path(__file__)), "anchor": anchor, "layers_one_based": LAYERS,
         "heads_zero_based": HEADS, "continuous_relative_amplitude": SCALE,
         "rule": "Take nearest equal-distance BF16 up/down pair around each O weight, allowing zero movement. "
                 "Enumerate at most 16 adjacent representable values on each side of the absolute anchor weight; "
                 "choose the minimum absolute error to the requested movement. Report dose and relative error "
                 "for a hypothetical constant head rescale folded into its original O input columns.",
         "gate": {"min_dose_fraction_for_each_head": .95, "max_relative_Frobenius_rescale_error": .15},
         "scope": "Weight-only feasibility. No prompts, forward calls, or evaluation and no checkpoint written."}
    ROOT.mkdir(parents=True, exist_ok=True)
    phase.seal(LOCK, p)
    phase_read = phase.read(LOCK)
    verify(Path(__file__), phase_read["source_sha256"])
    return phase_read


def symmetric_move(anchor):
    v = anchor.abs()
    bits = v.view(torch.int16)
    center = v.float()
    goal = center * SCALE
    err = goal.clone()
    move = torch.zeros_like(goal)
    for k in range(1, 17):
        up = (bits + k).view(torch.bfloat16).float() - center
        lo = center - torch.clamp_min(bits - k, 0).view(torch.bfloat16).float()
        cand = (up - goal).abs()
        keep = (up == lo) & (up > 0) & (cand < err)
        err[keep] = cand[keep]
        move[keep] = up[keep]
    return anchor.sign().float() * move


def squared(x):
    return float(x.square().sum(dtype=torch.float64))


@torch.inference_mode()
def run():
    p = freeze()
    path = Path(p["anchor"]["path"])
    for name, h in p["anchor"]["shards"].items():
        verify(path / name, h)
    torch.set_num_threads(4)
    w = Weights(path)
    dims = w.cfg["hidden_size"] // w.cfg["num_attention_heads"]
    results = []
    for l in LAYERS:
        tensor = w.tensor(f"model.layers.{l-1}.self_attn.o_proj.weight", "cpu")
        for h in HEADS:
            anchor = tensor[:, h * dims:(h + 1) * dims].contiguous()
            move = symmetric_move(anchor)
            up, down = [(anchor.float() + sign * move).bfloat16().float() for sign in (1, -1)]
            if not (torch.equal(up-anchor.float(), move) and torch.equal(anchor.float()-down, move)):
                raise ValueError("Exact same-coordinate BF16 dose symmetry failed")
            goal = anchor.float() * SCALE
            results.append({"layer_one_based": l, "head_zero_based": h,
                            "fraction_coordinates_changed": float((move != 0).float().mean()),
                            "fraction_continuous_squared_dose_realized": squared(move) / squared(goal),
                            "relative_frobenius_error": (squared(move - goal) / squared(goal)) ** .5,
                            "actual_relative_amplitude": (squared(move) / squared(anchor.float())) ** .5})
    gate = all(r["fraction_continuous_squared_dose_realized"] >= p["gate"]["min_dose_fraction_for_each_head"]
               and r["relative_frobenius_error"] <= p["gate"]["max_relative_Frobenius_rescale_error"] for r in results)
    q = {"protocol_sha256": sha(LOCK), "heads": results, "physical_gate_passed": gate}
    phase.seal(ROOT / "results.json", q)
    print("exact symmetric head rescale", gate,
          min(r["fraction_continuous_squared_dose_realized"] for r in results),
          max(r["relative_frobenius_error"] for r in results), sha(ROOT / "results.json"), flush=True)


if __name__ == "__main__":
    run()
