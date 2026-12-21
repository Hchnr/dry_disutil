"""Rotate Q and K rows toward the teacher kernel mixture at fixed RMS forms."""

import argparse
import fcntl
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import olmo3_swiglu_moment_interpolation as source
from scripts.ifeval_run import sha, verify, write_json

REPORT = source.REPORT.parent / "rope_rms_preserving_fusion"
WORK = source.WORK.parent / "rope_rms_preserving_fusion"
LOCK = REPORT / "protocol.json"
ALPHA = .75
GRID_STEPS = 8
ANGLE_STEP = 1 / 256
HEADS = 32
PLANES = 64
CHUNK = 256
ROLES = ("aligned", "reversed")


def kernel_inner(q, k, r, s):
    """Real Frobenius inner product of q kᴴ and r sᴴ without their expansion."""
    return ((q.conj() * r).sum(-1) * (s.conj() * k).sum(-1)).real


def effective(weight, gain, scale):
    return torch.complex(weight[:, 0] * gain[:, :1], weight[:, 1] * gain[:, 1:2]) / scale


def rotation_basis(weight, gain, scale):
    skew = torch.stack((weight[:, 1], -weight[:, 0]), dim=1)
    return effective(weight, gain, scale), effective(skew, gain, scale)


def rotate(weight, theta):
    c, s = theta[:, None].cos(), theta[:, None].sin()
    first, second = weight.unbind(1)
    return torch.stack((c * first + s * second, -s * first + c * second), dim=1)


def make_grid(device, dtype):
    theta = torch.arange(-GRID_STEPS, GRID_STEPS + 1, device=device, dtype=dtype) * ANGLE_STEP
    angles = torch.cartesian_prod(theta, theta)
    # Ties prefer the smallest joint perturbation, including identity.
    angles = angles[angles.square().sum(1).argsort(stable=True)]
    q, k = angles.unbind(1)
    coeff = torch.stack((q.cos() * k.cos(), q.cos() * k.sin(),
                         q.sin() * k.cos(), q.sin() * k.sin()), dim=1)
    coeff[:, 0] -= 1
    return angles, coeff


def project(qb, kb, teachers, grid):
    angles, coeff = grid
    terms = tuple((q, k) for q in qb for k in kb)
    gram = torch.stack(tuple(torch.stack(tuple(kernel_inner(q, k, r, s) for r, s in terms), dim=1)
                             for q, k in terms), dim=1)
    residual_projection = sum(
        p * torch.stack(tuple(kernel_inner(q, k, qe, ke) for q, k in terms), dim=1)
        for p, qe, ke in teachers
    ) - gram[:, :, 0]
    quadratic = ((gram @ coeff.T) * coeff.T).sum(1)
    relative_error = quadratic - 2 * (residual_projection @ coeff.T)
    return angles[relative_error.argmin(dim=1)]


def error(q, k, teachers):
    norm = kernel_inner(q, k, q, k)
    target_norm = sum(p * r * kernel_inner(a, b, c, d)
                      for p, a, b in teachers for r, c, d in teachers)
    cross = sum(p * kernel_inner(q, k, a, b) for p, a, b in teachers)
    return norm + target_norm - 2 * cross


def fit_chunk(q0, k0, target, scales, grid):
    qweight, qgain = q0
    kweight, kgain = k0
    sq, sk = scales
    qb, kb = rotation_basis(qweight, qgain, sq), rotation_basis(kweight, kgain, sk)
    angles = project(qb, kb, target, grid)
    base_error = error(qb[0], kb[0], target).double()
    forward = tuple(rotate(w, a).bfloat16() for w, a in zip((qweight, kweight), angles.T, strict=True))
    changed_error = error(effective(forward[0].to(qweight), qgain, sq),
                          effective(forward[1].to(kweight), kgain, sk), target).double()
    # A no-op at planes where BF16 rounding erases the projected improvement.
    apply = (changed_error < base_error) & angles.ne(0).any(1)
    angles = torch.where(apply[:, None], angles, 0)
    reverse = tuple(rotate(w, -a).bfloat16() for w, a in zip((qweight, kweight), angles.T, strict=True))
    forward = tuple(torch.where(apply[:, None, None], new, old.bfloat16())
                    for new, old in zip(forward, (qweight, kweight), strict=True))
    reverse_error = error(effective(reverse[0].to(qweight), qgain, sq),
                          effective(reverse[1].to(kweight), kgain, sk), target).double()
    reverse = tuple(torch.where(apply[:, None, None], new, old.bfloat16())
                    for new, old in zip(reverse, (qweight, kweight), strict=True))
    reverse_error = torch.where(apply, reverse_error, base_error)
    statistics = torch.stack((base_error, torch.where(apply, changed_error, base_error), reverse_error))
    return forward, reverse, angles, statistics


def freeze():
    if LOCK.exists():
        cfg = source.reference.trial.read(LOCK)
        for name, digest in cfg["pins"].items():
            verify(Path(name), digest)
        return cfg

    previous = source.freeze()
    paths = [Path(__file__), source.LOCK, source.ROOT_RECEIPT]
    for spec in previous["sources"].values():
        paths.append(Path(spec["path"]) / "config.json")
    REPORT.mkdir(parents=True, exist_ok=True)
    cfg = {"pins": {str(p): sha(p) for p in paths}, "sources": previous["sources"],
           "parameters": previous["parameters"], "layers": previous["layers"], "alpha": ALPHA,
           "maximum_abs_radians": GRID_STEPS * ANGLE_STEP, "angle_step": ANGLE_STEP, "roles": list(ROLES),
           "calibration_tokens": 0, "sample_forwards": 0, "gradients": 0,
           "scope": "Select independent real 2x2 Q and K rotations within every native RoPE plane. "
                    "Fit both real and imaginary parts of the anchor/Think complex kernel by a fixed "
                    "angular grid. Retain the mixed gains, relative positions and all other weights. "
                    "Each real rotation preserves the exact input RMS quadratic form before BF16 rounding. "
                    "Normalize the target teacher factors by weight-only isotropic projection RMS. "
                    "Select identity if rounding removes local geometric improvement. Compare identical "
                    "per-plane angles with reversed signs and unchanged physical interpolation."}
    write_json(LOCK, cfg)
    return cfg


def names(layer):
    prefix = f"model.layers.{layer}.self_attn"
    return tuple((f"{prefix}.{branch}_proj.weight", f"{prefix}.{branch}_norm.weight") for branch in ("q", "k"))


def load_projection(checkpoint, keys, device, eps):
    matrix = checkpoint.tensor(keys[0])
    gain = checkpoint.tensor(keys[1])
    if matrix.shape[0] != HEADS * 2 * PLANES or gain.shape != matrix.shape[:1]:
        raise ValueError("Expected native OLMo 3 7B head and RMS dimensions")
    w = matrix.to(device).double()
    gain = gain.to(device).double()
    rms = (w.square().sum() / w.shape[0] + eps).sqrt()
    return (w.reshape(HEADS, 2, PLANES, -1).transpose(1, 2).reshape(-1, 2, w.shape[1]),
            gain.reshape(HEADS, 2, PLANES).transpose(1, 2).reshape(-1, 2), rms)


def packed(planes):
    return planes.reshape(HEADS, PLANES, 2, planes.shape[-1]).transpose(1, 2).reshape(
        HEADS * 2 * PLANES, -1).contiguous()


@torch.inference_mode()
def fit_layer(layer, models, device, grid, eps):
    parts = names(layer)
    w = [[load_projection(model, keys, device, epsilon) for keys in parts]
         for model, epsilon in zip(models, eps, strict=True)]
    shapes = w[2][0][0].shape
    q_new, k_new, q_rev, k_rev = (torch.empty(shapes, dtype=torch.bfloat16) for _ in range(4))
    stats = torch.zeros(3, dtype=torch.float64, device=device)
    norm_changes = torch.zeros((2, 2, 3), dtype=torch.float64, device=device)
    all_angles = torch.empty(shapes[0], 2)
    for i in range(0, shapes[0], CHUNK):
        ix = slice(i, min(i + CHUNK, shapes[0]))
        anchors, teachers, mixed = [
            [(matrix[ix], g[ix], scale) for matrix, g, scale in blocks] for blocks in w
        ]
        targets = tuple((prob, *(effective(*p) for p in blocks))
                        for prob, blocks in ((1 - ALPHA, anchors), (ALPHA, teachers)))
        scales = tuple(p[2] for p in mixed)
        chosen, opposite, angles, losses = fit_chunk(*(p[:2] for p in mixed), targets, scales, grid)
        for slot, block in zip((q_new, k_new, q_rev, k_rev), (*chosen, *opposite), strict=True):
            slot[ix] = block.cpu()
        for role, (direction, changed) in enumerate(((1, chosen), (-1, opposite))):
            for branch, (physical, (baseline, _, _)) in enumerate(zip(changed, mixed, strict=True)):
                actual = physical.double()
                analytic = rotate(baseline, direction * angles[:, branch])
                norm_changes[role, branch, 0] += (actual - baseline).square().sum()
                norm_changes[role, branch, 1] += (actual - analytic).square().sum()
                norm_changes[role, branch, 2] += baseline.square().sum()
        all_angles[ix] = angles.cpu()
        stats += losses.sum(1)

    fit_angles = all_angles.ne(0).any(1)
    result = {role: {keys[0]: packed(matrix) for keys, matrix in zip(parts, matrices, strict=True)}
              for role, matrices in zip(ROLES, ((q_new, k_new), (q_rev, k_rev)), strict=True)}
    norm_stats = {r: {b: {"squared_writeback": v[0], "squared_rounding_error": v[1], "base_squared_norm": v[2]}
                      for b, v in zip(("q", "k"), side, strict=True)}
                  for r, side in zip(ROLES, norm_changes.tolist(), strict=True)}
    return result, all_angles, {"layer_zero_based": layer, "planes": len(all_angles),
                                "changed_planes": int(fit_angles.sum()), "squared_proxy_error": dict(
                                    zip(("mixed", *ROLES), stats.tolist(), strict=True)),
                                "bf16_weights": norm_stats}


def write_model(parent, changes, root, name, expected):
    weights = {key: changes[key] if key in changes else parent.tensor(key) for key in sorted(parent.index)}
    count = sum(value.numel() for value in weights.values())
    if count != expected:
        raise ValueError("The native parameter count changed")
    destination = (WORK / name).resolve()
    assets = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json")
    file = "model.safetensors"
    with TemporaryDirectory(dir=WORK) as scratch:
        stage = Path(scratch) / name
        stage.mkdir()
        for asset in assets:
            if (root / asset).is_file():
                shutil.copyfile(root / asset, stage / asset)
                if destination.is_dir():
                    verify(destination / asset, sha(stage / asset))
        if not destination.is_dir():
            save_file(weights, stage / file, metadata={"format": "pt"})
        location = destination if destination.is_dir() else stage
        with safe_open(location / file, framework="pt", device="cpu") as stored:
            if set(stored.keys()) != set(weights):
                raise ValueError("Wrong checkpoint inventory")
            for key, value in weights.items():
                if not torch.equal(stored.get_tensor(key).view(torch.int16), value.view(torch.int16)):
                    raise ValueError(f"BF16 weights differ on cold read: {key}")
        if location == stage:
            stage.rename(destination)
    return {"path": str(destination), "shards": {file: sha(destination / file)}, "parameters": count,
            "changed_keys": sorted(changes), "identical_other_tensors": len(weights) - len(changes)}


def construct(gpu):
    p = freeze()
    receipt = REPORT / "construction.json"
    if receipt.exists():
        old = source.reference.trial.read(receipt)
        verify(LOCK, old["protocol_sha256"])
        for spec in old["artifacts"].values():
            for name, digest in spec["shards"].items():
                verify(Path(spec["path"]) / name, digest)
        verify(Path(old["rotation_path"]), old["rotation_sha256"])
        return
    WORK.mkdir(parents=True, exist_ok=True)
    ordered = tuple(p["sources"][r] for r in ("anchor", "think", "mixed"))
    root = Path(ordered[-1]["path"])
    eps = [float(source.reference.trial.read(Path(spec["path"]) / "config.json")["rms_norm_eps"])
           for spec in ordered]
    lease_path = WORK.parent.parent / f"cuda{gpu}.lease"
    device = torch.device(f"cuda:{gpu}")
    with ExitStack() as stack:
        lease = stack.enter_context(lease_path.open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        grid = make_grid(device, torch.float64)
        models = tuple(source.reference.Checkpoint(stack, spec) for spec in ordered)
        if any(set(m.index) != set(models[-1].index) for m in models):
            raise ValueError("Q/K sources do not share a native tensor inventory")
        results, angle_records, layers = {r: {} for r in ROLES}, {}, []
        for layer in p["layers"]:
            weights, angles, record = fit_layer(layer, models, device, grid, eps)
            for role in ROLES:
                results[role].update(weights[role])
            angle_records[f"layer_{layer:02d}"] = angles
            layers.append(record)
            print(layer, record["changed_planes"], record["squared_proxy_error"], flush=True)
        angle_path = WORK / "radians.safetensors"
        save_file(angle_records, angle_path)
        artifacts = {role: write_model(models[-1], weights, root, role, p["parameters"])
                     for role, weights in results.items()}
    write_json(receipt, {"protocol_sha256": sha(LOCK), "artifacts": artifacts, "layers": layers,
                         "rotation_path": str(angle_path), "rotation_sha256": sha(angle_path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.gpu is None:
        freeze()
    else:
        construct(args.gpu)
