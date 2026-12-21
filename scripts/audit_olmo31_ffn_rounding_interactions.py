"""Locate the end-to-end arithmetic distribution change with all 16 FFN layer subsets."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch

from drydistill.olmo_decode import olmo_layer_rope
from scripts import olmo31_ffn_tie_rounding as trial
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

OUT = trial.REPORT / "layer_interactions.json"


def load(spec, device):
    directory = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(directory / name, digest)
    return trial.controls.panel.BASE.common.load_model(directory, device)


def inputs_by_domain(plan, device):
    return {d: torch.tensor([row["ids"] for row in rows], device=device) for d, rows in plan["held"].items()}


def reference(distributions, d):
    a, b = (output[d][:, :-1].double().log_softmax(-1) for output in distributions)
    mean = torch.logaddexp(a, b) - torch.log(a.new_tensor(2.))
    return mean, mean.exp()


def position_scores(logits, target, ids):
    scores = logits[:, :-1].double().log_softmax(-1)
    mean, probability = target
    return ((probability * (mean - scores)).sum(-1).cpu(),
            -scores.gather(-1, ids[:, 1:, None]).squeeze(-1).cpu())


def interactions(all_masks):
    zero, full = all_masks[0], all_masks[len(all_masks) - 1]
    bits = 1 << torch.arange(len(trial.LAYERS))
    singleton = torch.stack([all_masks[int(bit)] - zero for bit in bits])
    total = full - zero
    main = torch.stack([torch.stack([all_masks[i | int(bit)] - all_masks[i] for i in range(len(all_masks))
                                     if i & int(bit) == 0]).mean(0) for bit in bits])
    by_position = total.mean(0)
    worst = by_position.abs().argsort(descending=True)[:8]
    return {
        "full_minus_original": float(total.mean()),
        "single_layer_deltas": singleton.mean((1, 2)).tolist(),
        "factorial_main_effects": main.mean((1, 2)).tolist(),
        "nonadditivity_full_minus_sum_of_singles": float((total - singleton.sum(0)).mean()),
        "mean_change_positions_0_to_15": float(total[:, :16].mean()),
        "mean_change_remaining_positions": float(total[:, 16:].mean()),
        "largest_absolute_mean_changes": [{"position": int(i), "delta": float(by_position[i])} for i in worst],
        "fixed_mask_means": {str(m): float(values.mean()) for m, values in sorted(all_masks.items())},
    }


@torch.inference_mode()
def run(device):
    plan = trial.freeze()
    models = trial.stored_models(plan)
    prior = trial.READ(trial.REPORT / "posterior.json")
    verify(trial.LOCK, prior["protocol_sha256"])
    inputs = inputs_by_domain(plan, device)
    distributions = []
    for role in ("code", "math31"):
        net = load(models[role], device)
        with olmo_layer_rope(net, enabled=True):
            distributions.append({d: net(ids, use_cache=False).logits for d, ids in inputs.items()})
        del net
    targets = {d: reference(distributions, d) for d in inputs}
    del distributions
    net = load(models["half"], device)
    with ExitStack() as stack:
        selected = Checkpoint(stack, models["coordinated"])
        slots = [net.model.layers[i].mlp.down_proj.weight for i in trial.LAYERS]
        originals = [slot.clone() for slot in slots]
        alternatives = [selected.tensor(trial.weight_key(i, "down")).to(device) for i in trial.LAYERS]
    kl, nll = ({d: {} for d in inputs} for _ in range(2))
    previous_mask = 0
    with olmo_layer_rope(net, enabled=True):
        for index in range(1 << len(trial.LAYERS)):
            mask = index ^ (index >> 1)
            if mask:
                changed = (mask ^ previous_mask).bit_length() - 1
                weights = alternatives if mask & (1 << changed) else originals
                slots[changed].copy_(weights[changed])
            for d, ids in inputs.items():
                output = net(ids, use_cache=False).logits
                kl[d][mask], nll[d][mask] = position_scores(output, targets[d], ids)
            previous_mask = mask
            print(f"layer-mask {mask:04b}", flush=True)
    result, rows = {}, {}
    for d, cohort in prior["by_domain"].items():
        full_mask = len(kl[d]) - 1
        for mask, role in ((0, "half"), (full_mask, "coordinated")):
            target = kl[d][mask].new_tensor([doc["roles"][role]["teacher_mixture_kl"] for doc in cohort])
            if not torch.allclose(kl[d][mask].mean(1), target, atol=1e-12, rtol=1e-8):
                raise ValueError(f"Existing cold-load posterior differs for {d} {role}")
        result[d] = {"teacher_mixture_kl": interactions(kl[d]), "nll": interactions(nll[d])}
        rows[d] = {"kl": {str(k): t.tolist() for k,t in kl[d].items()},
                   "nll": {str(k): t.tolist() for k,t in nll[d].items()}}
    files = (Path(__file__), trial.LOCK, trial.BUILD, trial.REPORT / "posterior.json")
    write_json(OUT, {"pins": {str(p): sha(p) for p in files}, "bit_to_0_based_layer": trial.LAYERS,
                     "method": "Post hoc attribution only on the same frozen 36 held prefixes. "
                               "Toggle the physical BF16 down matrix one layer at a time in a Gray-code sweep. "
                               "Verify both cold-loaded endpoints, and keep all positions of all 16 combinations. "
                               "These results do not select a replacement checkpoint.",
                     "summary": result, "per_position": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    with (trial.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(device)
