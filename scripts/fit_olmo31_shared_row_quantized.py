"""Refine fixed row fits on low-amplitude BF16 coordinates using development only."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from scripts import fit_olmo31_shared_row_modes as source
from scripts.ifeval_run import sha, write_json

REPORT = source.REPORT / "quantized"
WORK = source.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
PASSES = 24
SUBSETS = (1536, 768, 384)
NEIGHBORS = 3
MAX_BIN_DISTANCE = 4e-6


def freeze():
    prior = source.freeze()
    protocol = {
        "pins": {str(p): sha(p) for p in (source.LOCK, source.OUT, Path(__file__).resolve())},
        "subsets": list(SUBSETS), "passes_per_subset": PASSES, "neighbors": NEIGHBORS,
        "max_rounding_bin_distance": MAX_BIN_DISTANCE, "dose_tolerance": source.DOSE_TOL,
        "scope": "Follow-up to the strict CPU-to-CUDA delta gate. Reconstruct discrepant recorded event "
                 "deltas from adjacent BF16 cells, using a unique nearest compatible pair. "
                 "Guarded low-amplitude coordinate refinement only uses the same old development data. "
                 "All distinct-nearby and unmeasured CUDA score checks remain a native verification gate.",
        "artifact": "Write a nominal CPU BF16 row bundle if all constrained CPU scores are equal and "
                    "both physical dose errors pass. This bundle requires native verification.",
    }
    if LOCK.is_file():
        if source.modes.READ(LOCK) != protocol:
            raise ValueError("Quantized row protocol changed")
    else:
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, protocol)
    return prior


def next_values(x):
    scalar = x.to(torch.bfloat16)
    down, up = scalar, scalar
    result = [scalar.double()]
    for _ in range(NEIGHBORS):
        down = torch.nextafter(down, torch.full_like(down, -torch.inf))
        up = torch.nextafter(up, torch.full_like(up, torch.inf))
        result.extend((down.double(), up.double()))
    return torch.stack(result)


def bin_distance(value, real):
    q = value.to(torch.bfloat16)
    left = (torch.nextafter(q, torch.full_like(q, -torch.inf)).double() + value) / 2
    right = (torch.nextafter(q, torch.full_like(q, torch.inf)).double() + value) / 2
    return torch.maximum(left - real, real - right).clamp_min(0.0)


def reconstruct(cohort, ids, base, dense):
    inventory = source.prepare(cohort, ids, base, dense)
    states = inventory["states"]
    raw_base, raw_dense = states @ base.T, states @ dense.T
    observed = []
    for i, (key, (_, events)) in enumerate(cohort.items()):
        for event in events:
            j = ids.index(event["row"])
            original = inventory["base"][i, j]
            updated = inventory["dense"][i, j]
            if float(updated - original) == event["delta"]:
                continue
            left = next_values(raw_base[i, j])
            right = next_values(raw_dense[i, j])
            a = bin_distance(left, raw_base[i, j])
            b = bin_distance(right, raw_dense[i, j])
            allowed = ((right[None] - left[:, None]) == event["delta"]) & (
                a[:, None] <= MAX_BIN_DISTANCE) & (b[None] <= MAX_BIN_DISTANCE)
            scores = ((left - raw_base[i, j]).square()[:, None] +
                      (right - raw_dense[i, j]).square()[None]).masked_fill(~allowed, torch.inf)
            best = scores.min()
            hit = (scores == best).nonzero()
            if not best.isfinite() or len(hit) != 1:
                raise ValueError(f"No unique nearby BF16 score pair at {key}")
            ai, bi = hit[0]
            inventory["base"][i, j] = left[ai]
            inventory["dense"][i, j] = right[bi]
            original_top = left[ai] - event["gap"]
            inventory["gaps"][i] = inventory["base"][i] - original_top
            observed.append({"id": key[0], "view": key[1], "step": key[2], "row": event["row"],
                             "raw_base": float(raw_base[i, j]), "raw_dense": float(raw_dense[i, j]),
                             "compatible_pairs": int(allowed.sum()), "base": float(left[ai]),
                             "dense": float(right[bi])})
    return inventory, observed


def low_magnitude_quantize(initial, x, y, inverse, norms):
    reference, step = ORIGINAL_QUANTIZE(initial, x, y, inverse, norms)

    def key(w):
        got = x @ w
        return int((got.to(torch.bfloat16).double() != y).sum()), float((got - y).square().sum())

    best = key(reference)
    for subset in SUBSETS:
        if best[0] == 0:
            break
        order = reference.abs().argsort()[:subset]
        local = x[:, order]
        _, pinv = source.basis(local / norms[:, None])
        fixed = reference.clone()
        active = fixed[order].clone()
        for iteration in range(PASSES):
            w = fixed.clone()
            w[order] = active.to(torch.bfloat16).double()
            draw = key(w)
            if draw < best:
                best, reference, step = draw, w, subset + iteration
            if best[0] == 0:
                break
            active += pinv @ ((y - x @ w) / norms)
    return reference, step


def run(prior):
    cohorts = source.collect()
    keys, w, d = source.weights(prior)
    code, code_fix = reconstruct(cohorts["code_dev"], keys, w, d)
    math, math_fix = reconstruct(cohorts["math_dev"], keys, w, d)
    rows, controls, results = [], [], {}
    with patch.object(source, "quantize", low_magnitude_quantize):
        # The refinement calls the original implementation for its first pass.
        for token in source.ROWS:
            i = keys.index(token)
            left, right, stats = source.construct(code, math, i, token, w[i], d[i])
            rows.append(left)
            controls.append(right)
            results[token] = stats
    receipt = {"protocol_sha256": sha(LOCK), "mode": "CPU-only development fit",
               "reconstructed_events": code_fix + math_fix, "rows": results, "artifact": None}
    if all(all(q["gates"].values()) for q in results.values()):
        artifact = WORK / "replacement_rows.safetensors"
        save_file({"fit": torch.stack(rows), "control": torch.stack(controls),
                   "before": d[:len(source.ROWS)].to(torch.bfloat16).contiguous(),
                   "row_ids": torch.tensor(source.ROWS)}, artifact)
        receipt["artifact"] = {"path": str(artifact), "sha256": sha(artifact),
                               "required_next_gate": "exact native full vocabulary BF16 B8"}
    write_json(REPORT / "construction.json", receipt)


ORIGINAL_QUANTIZE = source.quantize


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "fit"))
    args = cli.parse_args()
    prior = freeze()
    if args.mode == "fit":
        torch.set_num_threads(4)
        run(prior)
    else:
        print(sha(LOCK))
