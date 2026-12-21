"""Compare actual early BF16 gaps at archived intact-model histories."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import olmo31_causal_ffn_margin_floor as stage
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

full, prior = stage.full, stage.prior
READ = stage.READ


def held_panels(plan):
    return {
        g: {row["id"]: ("archive", plan["early_positions"]) for row in rows if prior.fold_id(row["id"]) == 0}
        for g, rows in READ(full.OLD.CASES).items()
    }


def assess(net, choices, states, rivals, floor):
    layer = net.model.layers[-1].post_feedforward_layernorm
    outputs = {name: {"same_top1": 0, "positions": 0, "bounds_satisfied": 0, "bounds": 0,
                      "mean_absolute_pair_change": 0.} for name in choices}
    for i in range(0, len(states), 8):
        subset = states[i:i + 8]
        m = len(subset)
        features, skip = (F.pad(torch.stack([r[k] for r in subset]), (0, 0, 0, 8 - m)) for k in ("features", "skip"))
        expected = torch.tensor([r["next"] for r in subset], device=features.device)
        row = torch.arange(m, device=features.device)
        options, anchor_gap = None, None
        for name, weight in choices.items():
            logits = net.lm_head(net.model.norm(skip + layer(F.linear(features, weight))))[:m].float()
            winner = logits.argmax(-1)
            first = logits[row, expected].clone()
            if name == "anchor":
                logits[row, expected] = -torch.inf
                options = logits.topk(rivals, dim=-1).indices
                anchor_gap = first[:, None] - logits.gather(1, options)
                if not torch.equal(winner, expected):
                    raise ValueError("Archived anchor action differs under the audit shape")
            compared = first[:, None] - logits.gather(1, options)
            rec = outputs[name]
            rec["same_top1"] += int((winner == expected).sum())
            rec["positions"] += m
            rec["bounds_satisfied"] += int((compared >= anchor_gap.clamp(max=floor)).sum())
            rec["bounds"] += m * rivals
            rec["mean_absolute_pair_change"] += (compared - anchor_gap).abs().double().sum().item()
    for rec in outputs.values():
        rec["mean_absolute_pair_change"] /= rec["bounds"]
    return outputs


@torch.inference_mode()
def run(device):
    plan = stage.freeze()
    build = READ(stage.BUILD)
    verify(stage.LOCK, build["protocol_sha256"])
    record = READ(full.previous.BUILD)
    verify(full.previous.LOCK, record["protocol_sha256"])
    specs = {"anchor": plan["recipient"], "previous": record["checkpoints"]["writeback"]["model"],
             **{k: x["model"] for k, x in build["checkpoints"].items()}}
    with ExitStack() as stack:
        net = full.OLD.BASE.common.load_model(Path(specs["anchor"]["path"]), device)
        weights = {k: Checkpoint(stack, s).tensor(prior.KEY).to(device) for k, s in specs.items()}
        watched = full.capture(net, plan, full.panels(plan))
        archive = full.capture(net, plan, held_panels(plan))
        results = {p: assess(net, weights, rows, plan["rivals"], build["selected"]["guard_floor"])
                   for p, rows in (watched | archive).items()}
    write_json(stage.REPORT / "native_bound_audit.json", {"build_sha256": sha(stage.BUILD),
               "script_sha256": sha(Path(__file__)), "frozen_competitors": plan["rivals"],
               "scoring": "Compare entered and fixed native anchor histories without forcing a new generated token "
                          "on either writeback. NumPy interval not used; choices are counted exactly on this panel.",
               "panels": results})
    print(results, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=7)
    args = cli.parse_args()
    with (full.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(device)
