"""Match the frozen Fisher comparison across discrete BF16 dose boundaries."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo31_grouped_donor_output_fisher as original
from scripts.ifeval_run import sha, verify

ROOT = original.ROOT / "boundary_dose_recovery"
LOCK, OUT = ROOT / "protocol.json", ROOT / "results.json"
SEED = 2026121905


def freeze():
    p = original.freeze()
    failed_path = original.ROOT / "dose_failure.json"
    verify(original.LOCK, original.READ(failed_path)["protocol_sha256"])
    policy = {"sources": {str(q): sha(q) for q in (Path(__file__), Path(original.__file__), original.LOCK, failed_path)},
              "stage_score_sha256": sha(original.LOCK), "seed": SEED,
              "scope": "Only replace physical BF16 dose realization. Use the two neighboring attainable BF16 steps of the "
                       "original global scalar search. On their changed coordinates, use a frozen randomized order and choose "
                       "the prefix closest to the required actual difference of squared distances. The full/diagonal matrices, "
                       "training spans, untouched MATH roles, objective and final tolerance are exactly the original design. "
                       "Use no token data to choose any boundary coordinate. Preserve the original failed dose receipt."}
    ROOT.mkdir(parents=True, exist_ok=True)
    original.seal(LOCK, policy)
    return p


def sign_boundary(base, direction, target):
    low, high = 0., 1.
    left, right = base, original.value_updates(base, direction, high)
    smaller, bigger = 0., original.distance(base, right)
    for _ in range(8):
        if bigger >= target:
            break
        high *= 2
        right = original.value_updates(base, direction, high)
        bigger = original.distance(base, right)
    if bigger < target:
        raise ValueError("No physically reachable dose on the frozen ray")
    for _ in range(24):
        mid = (low + high) / 2
        trial = original.value_updates(base, direction, mid)
        n = original.distance(base, trial)
        if n <= target:
            low, left, smaller = mid, trial, n
        else:
            high, right, bigger = mid, trial, n
        if abs(n - target) / target <= .0025:
            return trial, n, mid, {"direct": True, "scale": mid, "dose": n}
    if not smaller <= target <= bigger:
        raise ValueError("Invalid negative/positive BF16 energy brackets")
    patches, energy, begin = {}, [], 0
    for k in sorted(base):
        a, b, c = (x[k].reshape(-1) for x in (base, left, right))
        idx = (b != c).nonzero(as_tuple=True)[0]
        if not idx.numel():
            continue
        cost = (c[idx].double() - a[idx].double()).square() - (b[idx].double() - a[idx].double()).square()
        if bool((cost <= 0).any()):
            raise ValueError("BF16 step away from the anchor should increase squared cost on every crossing")
        patches[k] = (begin, begin + idx.numel(), idx)
        begin += idx.numel()
        energy.append(cost)
    if not energy:
        raise ValueError("Nonzero bracket fell between identical physical steps")
    energy = torch.cat(energy)
    generator = torch.Generator(device=energy.device)
    generator.manual_seed(SEED)
    perm = torch.randperm(begin, device=energy.device, generator=generator)
    cum = energy[perm].cumsum(0)
    want = target - smaller
    cross = int(cum.searchsorted(want).clamp_max(begin - 1))
    before, after = float(cum[cross - 1]) if cross else 0., float(cum[cross])
    count = cross + (abs(after - want) < abs(before - want))
    keep = torch.zeros(begin, dtype=torch.bool, device=energy.device)
    keep[perm[:count]] = True
    result = {}
    for k, y in left.items():
        if k not in patches:
            result[k] = y
            continue
        a, b, idx = patches[k]
        chosen = idx[keep[a:b]]
        z = y.clone()
        z.view(-1)[chosen] = right[k].reshape(-1)[chosen]
        result[k] = z
    realized = original.distance(base, result)
    return result, realized, low, {"direct": False, "lower_scalar": low, "upper_scalar": high, "lower_dose": smaller,
                                    "upper_dose": bigger, "changed_coordinates_between_endpoints": begin,
                                    "coordinates_on_upper_step": count, "dose": realized,
                                    "relative_error": abs(realized - target) / target}


def run(index):
    freeze()
    records = []

    def realize(base, direction, target):
        x, dose, scalar, note = sign_boundary(base, direction, target)
        records.append(note)
        original.seal(ROOT / (f"boundary_arm_{len(records)}.json"), {"protocol_sha256": sha(LOCK), **note})
        print("recovered actual dose", len(records), note, flush=True)
        return x, dose, scalar

    with patch.multiple(original, ROOT=ROOT, OUT=OUT, draw_dosed=realize):
        original.run(index)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    freeze() if args.stage == "freeze" else run(args.gpu)
