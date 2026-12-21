"""Fit head-local orthogonal Q/K transforms at exactly fixed continuous RMS forms."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts import olmo3_rope_rms_preserving_fusion as plane
from scripts.ifeval_run import sha, verify, write_json

REPORT = plane.REPORT / "head_orthogonal"
WORK = plane.WORK / "head_orthogonal"
LOCK = REPORT / "protocol.json"
STEPS = (0., 1 / 256, 1 / 128, 1 / 64, 1 / 32)
ROLES = ("head_aligned", "head_reversed")


def freeze():
    if LOCK.exists():
        p = plane.source.reference.trial.read(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    old = plane.freeze()
    pins = (Path(__file__), plane.LOCK, Path(plane.__file__))
    REPORT.mkdir(parents=True, exist_ok=True)
    p = {"pins": {str(f): sha(f) for f in pins}, "sources": old["sources"], "layers": old["layers"],
         "parameters": old["parameters"], "alpha": old["alpha"], "radii": list(STEPS), "roles": list(ROLES),
         "calibration_tokens": 0, "sample_forwards": 0, "gradients_on_data": 0,
         "scope": "One analytic first variation of the weighted endpoint complex Q/K kernel at the "
                  "mixed physical weights. Project each variation onto block-diagonal skew matrices "
                  "over the 128 Q or K outputs of each head, then use Cayley transforms. The radius "
                  "is capped using the leading singular value of each Q/K skew and selected from "
                  "a fixed BF16-scored grid per head; forward and transpose controls use the same "
                  "angles. The input RMS forms are unchanged over reals. No task input is used."}
    write_json(LOCK, p)
    return p


def to_heads(rows):
    return rows.reshape(plane.HEADS, plane.PLANES, 2, -1).transpose(1, 2).reshape(
        plane.HEADS, 2 * plane.PLANES, -1)


def to_planes(rows):
    return rows.reshape(plane.HEADS, 2, plane.PLANES, -1).transpose(1, 2).reshape(
        plane.HEADS * plane.PLANES, 2, -1)


def variation(pair, targets, side):
    q, k = pair
    this, other = (q, k) if side == 0 else (k, q)
    beneficial = -this * other.abs().square().sum(1, keepdim=True)
    for p, a, b in targets:
        donor, opposite = (a, b) if side == 0 else (b, a)
        beneficial += p * donor * (opposite.conj() * other).sum(1, keepdim=True)
    return beneficial


def tangent(rows, gains, rms, preferred):
    delta = torch.stack((preferred.real * gains[:, :1], preferred.imag * gains[:, 1:]), dim=1) / rms
    cross = to_heads(delta) @ to_heads(rows).mT
    skew = (cross - cross.mT) * .5
    size = torch.linalg.matrix_norm(skew, ord=2).reshape(-1, 1, 1).clamp_min(1e-28)
    return skew / size


def cayley(skew, radius):
    eye = torch.eye(skew.shape[-1], dtype=skew.dtype, device=skew.device)
    step = skew * (radius / 2)
    return torch.linalg.solve(eye - step, eye + step)


def rounded(original, transform, gains, rms):
    matrix = to_planes(transform @ to_heads(original)).bfloat16()
    consistent = plane.effective(matrix.to(original), gains, rms)
    return matrix, consistent


def errors(q, k, targets):
    return plane.error(q, k, targets).reshape(plane.HEADS, plane.PLANES).sum(dim=1)


def fit_projections(mixed, targets):
    pair = tuple(plane.effective(*projection) for projection in mixed)
    skews = tuple(tangent(*p, variation(pair, targets, side)) for side, p in enumerate(mixed))
    base = errors(*pair, targets)
    best = base.clone()
    radii = base.new_zeros(len(base))
    selected = tuple(p[0].bfloat16() for p in mixed)
    for radius in STEPS[1:]:
        proposed = [rounded(p[0], cayley(skew, radius), *p[1:])
                    for p, skew in zip(mixed, skews, strict=True)]
        err = errors(proposed[0][1], proposed[1][1], targets)
        better = err < best
        best = torch.where(better, err, best)
        radii = torch.where(better, radius, radii)
        mask = better.repeat_interleave(plane.PLANES)[:, None, None]
        selected = tuple(torch.where(mask, x[0], y) for x, y in zip(proposed, selected, strict=True))

    transforms = tuple(cayley(skew, radii[:, None, None]) for skew in skews)
    opposite = [rounded(p[0], transform.mT, *p[1:]) for p, transform in zip(mixed, transforms, strict=True)]
    active = radii.ne(0).repeat_interleave(plane.PLANES)[:, None, None]
    reversed_rows = tuple(torch.where(active, x[0], p[0].bfloat16())
                          for x, p in zip(opposite, mixed, strict=True))
    reversed_error = torch.where(radii.ne(0), errors(opposite[0][1], opposite[1][1], targets), base)
    dose = {}
    identity = torch.eye(transforms[0].shape[-1], dtype=base.dtype, device=base.device)
    orthogonality = max(float((u @ u.mT - identity).abs().max()) for u in transforms)
    for role, projections, row_matrix in zip(ROLES, (selected, reversed_rows),
                                               (transforms, tuple(u.mT for u in transforms)), strict=True):
        dose[role] = {}
        for branch, (physical, projection, u) in enumerate(zip(projections, mixed, row_matrix, strict=True)):
            original = projection[0]
            analytic = to_planes(u @ to_heads(original))
            item = {"squared_writeback": float((physical.double() - original).square().sum()),
                    "squared_rounding_error": float((physical.double() - analytic).square().sum()),
                    "base_squared_norm": float(original.square().sum())}
            dose[role][("q", "k")[branch]] = item
    metrics = {
        "squared_proxy_error": {"mixed": float(base.sum()), ROLES[0]: float(best.sum()),
                                ROLES[1]: float(reversed_error.sum())},
        "radii_histogram": {str(radius): int(radii.eq(radius).sum()) for radius in STEPS},
        "bf16_weights": dose, "max_continuous_orthogonality_error": orthogonality,
    }
    return {ROLES[0]: selected, ROLES[1]: reversed_rows}, radii, metrics


@torch.inference_mode()
def construct(gpu):
    p = freeze()
    if (REPORT / "construction.json").exists():
        raise ValueError("A frozen physical head-orthogonal construction already exists")
    WORK.mkdir(parents=True, exist_ok=True)
    ordered = tuple(p["sources"][k] for k in ("anchor", "think", "mixed"))
    root = Path(ordered[-1]["path"])
    eps = tuple(float(plane.source.reference.trial.read(Path(s["path"]) / "config.json")["rms_norm_eps"])
                for s in ordered)
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    buffers, radii, layers = {k: {} for k in ROLES}, {}, []
    with ExitStack() as stack:
        lease = stack.enter_context((plane.WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        models = tuple(plane.source.reference.Checkpoint(stack, s) for s in ordered)
        if any(set(m.index) != set(models[-1].index) for m in models):
            raise ValueError("The target and endpoint inventories differ")
        for layer in p["layers"]:
            keys = plane.names(layer)
            a, t, mixed = [[plane.load_projection(m, k, device, e) for k in keys]
                           for m, e in zip(models, eps, strict=True)]
            targets = tuple((w, *(plane.effective(*b) for b in blocks))
                            for w, blocks in ((1 - p["alpha"], a), (p["alpha"], t)))
            result, steps, metrics = fit_projections(mixed, targets)
            radii[f"layer_{layer:02d}"] = steps.cpu()
            layers.append({"layer_zero_based": layer} | metrics)
            for role in ROLES:
                buffers[role].update({k[0]: plane.packed(w.cpu()) for k, w in zip(keys, result[role], strict=True)})
            print(layer, metrics["squared_proxy_error"], metrics["radii_histogram"], flush=True)
        data = WORK / "radii.safetensors"
        save_file(radii, data)
        models = {role: plane.write_model(models[-1], tensors, root, role, p["parameters"])
                  for role, tensors in buffers.items()}
    report = {"protocol_sha256": sha(LOCK), "layers": layers, "artifacts": models,
              "frozen_physical_radii": {"path": str(data), "sha256": sha(data)}}
    write_json(REPORT / "construction.json", report)
    for role, spec in models.items():
        write_json(REPORT / f"{role}_model_receipt.json", {"construction_sha256": sha(REPORT / "construction.json"),
                   "parameters": spec["parameters"], "model": {k: spec[k] for k in ("path", "shards")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.gpu is None:
        freeze()
    else:
        construct(args.gpu)
