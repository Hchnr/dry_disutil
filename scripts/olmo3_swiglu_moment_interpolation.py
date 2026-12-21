"""Fold a weighted teacher SwiGLU response into the original channels and gate."""

import argparse
import fcntl
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from scripts import olmo3_think_row_transport as reference
from scripts.ifeval_run import sha, verify, write_json

REPORT = reference.REPORT.parent / "swiglu_moment_interpolation"
WORK = reference.WORK.parent / "swiglu_moment_interpolation"
LOCK = REPORT / "protocol.json"
ROOT_RECEIPT = reference.REPORT / "anchor_alias_rows" / "interpolate_75.json"
ROLE = "swiglu_moment_75"
OUT = REPORT / f"{ROLE}.json"
ALPHA = .75
ORDER = 16
CHUNK = 384


def quadrature(device, dtype):
    positions, weight = np.polynomial.hermite.hermgauss(ORDER)
    z = torch.as_tensor(positions * 2 ** .5, dtype=dtype, device=device)
    p = torch.as_tensor(weight / np.pi ** .5, dtype=dtype, device=device)
    a, b = torch.meshgrid(z, z, indexing="ij")
    return z, p, a.reshape(1, -1), b.reshape(1, -1), (p[:, None] * p[None, :]).reshape(1, -1)


def norm_direction(x):
    value = x.norm(dim=-1, keepdim=True)
    return value, x / value.clamp_min(torch.finfo(x.dtype).tiny)


def self_moments(gate, grid):
    z, p = grid[:2]
    scale, direction = norm_direction(gate)
    activation = F.silu(scale.to(z.dtype) * z).square() * p
    return direction, activation.sum(-1, keepdim=True).to(gate.dtype), (
        activation * z.square()
    ).sum(-1, keepdim=True).to(gate.dtype)


def cross_moments(gate, other, grid):
    z0, z1, density = grid[2:]
    length, direction = norm_direction(gate)
    axial = (other * direction).sum(-1, keepdim=True)
    height, side = norm_direction(other - axial * direction)
    measure = F.silu(length.to(z0.dtype) * z0) * F.silu(
        axial.to(z0.dtype) * z0 + height.to(z0.dtype) * z1
    ) * density
    coeff = tuple((measure * term).sum(-1, keepdim=True).to(gate.dtype)
                  for term in (1, z0.square(), z1.square(), z0 * z1))
    return direction, side, coeff


def second_action(x, direction, side, coeff):
    i, aa, bb, ab = coeff
    a = (x * direction).sum(-1, keepdim=True)
    b = (x * side).sum(-1, keepdim=True)
    return i * x + ((aa - i) * a + ab * b) * direction + ((bb - i) * b + ab * a) * side


def metric_action(x, direction, cross, along, power):
    p = cross.clamp_min(1e-12).pow(power)
    q = along.clamp_min(1e-12).pow(power)
    projection = (x * direction).sum(-1, keepdim=True)
    return p * x + (q - p) * projection * direction


def pair_basis(a, b):
    length, e = norm_direction(a)
    overlap = (b * e).sum(-1, keepdim=True)
    remaining, f = norm_direction(b - overlap * e)
    valid = remaining > (length + overlap.abs()) * (4 * torch.finfo(a.dtype).eps)
    remaining = torch.where(valid, remaining, 0)
    f = torch.where(valid, f, 0)
    triangle = torch.stack((torch.cat((length, overlap), dim=-1),
                            torch.cat((torch.zeros_like(length), remaining), dim=-1)), dim=-2)
    return e, f, triangle


def apply_rank_one(d0, d1, w0, w1, ref_u, ref_d, mix_gate, cov):
    direction, cross, along = cov
    w0, w1 = (metric_action(w, direction, cross, along, -.5) for w in (w0, w1))
    a, b, left = pair_basis(d0, d1)
    x, y, right = pair_basis(w0, w1)
    p, sigma, qt = torch.linalg.svd(left @ right.mT, full_matrices=False)
    d = a * p[:, 0, :1] + b * p[:, 1, :1]
    x = x * qt[:, 0, :1] + y * qt[:, 0, 1:2]
    u = metric_action(x, direction, cross, along, -.5) * sigma[:, :1]
    un, dn = u.norm(dim=-1, keepdim=True), d.norm(dim=-1, keepdim=True)
    balance = ((un * ref_d.norm(dim=-1, keepdim=True)) / (
        dn * ref_u.norm(dim=-1, keepdim=True)
    ).clamp_min(1e-12)).clamp_min(1e-12).sqrt()
    d, u = d * balance, u / balance
    sign = torch.where((d * ref_d).sum(-1, keepdim=True) / ref_d.square().sum(-1, keepdim=True).clamp_min(1e-12)
                       + (u * ref_u).sum(-1, keepdim=True) / ref_u.square().sum(-1, keepdim=True).clamp_min(1e-12) < 0,
                       -1, 1)
    usable = (sigma[:, :1] > 1e-12) & (mix_gate.norm(dim=-1, keepdim=True) > 1e-8)
    return torch.where(usable, u * sign, ref_u), torch.where(usable, d * sign, ref_d)


def fit_channels(anchor, think, mixed, grid):
    g0, u0, d0 = anchor
    g1, u1, d1 = think
    gate, ref_u, ref_d = mixed
    cov = self_moments(gate, grid)
    b0 = second_action(u0, *cross_moments(gate, g0, grid))
    b1 = second_action(u1, *cross_moments(gate, g1, grid))
    d0, d1 = d0 * (1 - ALPHA), d1 * ALPHA
    up, down = apply_rank_one(d0, d1, b0, b1, ref_u, ref_d, gate, cov)

    e0 = (u0 * metric_action(u0, *self_moments(g0, grid), 1)).sum(-1)
    e1 = (u1 * metric_action(u1, *self_moments(g1, grid), 1)).sum(-1)
    e01 = (u0 * second_action(u1, *cross_moments(g0, g1, grid))).sum(-1)
    target = (
        e0 * d0.square().sum(-1) + e1 * d1.square().sum(-1) + 2 * e01 * (d0 * d1).sum(-1)
    ).double()

    def loss(a, b):
        energy = (a * metric_action(a, *cov, 1)).sum(-1) * b.square().sum(-1)
        dot = (a * b0).sum(-1) * (b * d0).sum(-1) + (a * b1).sum(-1) * (b * d1).sum(-1)
        return target + energy.double() - 2 * dot.double()

    rounded_up, rounded_down = up.bfloat16(), down.bfloat16()
    errors = torch.stack((target, loss(ref_u, ref_d), loss(up, down), loss(rounded_up.float(), rounded_down.float())))
    return rounded_up, rounded_down, errors


def freeze():
    if LOCK.exists():
        config = reference.trial.read(LOCK)
        for path, digest in config["pins"].items():
            verify(Path(path), digest)
        return config
    old = reference.trial.read(reference.LOCK)
    fixed = reference.trial.read(ROOT_RECEIPT)
    verify(ROOT_RECEIPT.parent / "protocol.json", fixed["protocol_sha256"])
    verify(reference.LOCK, fixed["before_alias_protocol_sha256"])
    sources = {"anchor": old["sources"]["anchor"], "think": old["sources"]["think"], "mixed": fixed["model"]}
    base = Path(fixed["model"]["path"])
    refs = [Path(__file__), reference.LOCK, ROOT_RECEIPT, ROOT_RECEIPT.parent / "protocol.json",
            base / "config.json", base / "tokenizer.json"]
    REPORT.mkdir(exist_ok=True)
    lock = {"pins": {str(p): sha(p) for p in refs}, "sources": sources, "parameters": fixed["parameters"],
            "layers": list(range(32)), "think_alpha": ALPHA, "quadrature_order": ORDER, "chunk": CHUNK,
            "calibration_tokens": 0, "model_forwards": 0, "backwards": 0,
            "scope": "Keep the actual alias-corrected interpolation gate, attention, embedding and readout. "
                     "Fit one rank-one up/down product per matched channel to the weighted teacher response "
                     "under a unit isotropic Gaussian. Use two-axis Gauss-Hermite moments, rank-two thin "
                     "factorization and the original up/down norm ratio. No prompts or activations enter construction."}
    write_json(LOCK, lock)
    print("moment merge frozen", sha(LOCK), len(lock["layers"]), flush=True)
    return lock


def keys(layer):
    return tuple(f"model.layers.{layer}.mlp.{part}_proj.weight" for part in ("gate", "up", "down"))


@torch.inference_mode()
def layer_fit(layer, sources, device, grid):
    gate, up, down = keys(layer)
    blocks = [tuple(weights.tensor(k) for k in (gate, up, down)) for weights in sources]
    n = blocks[-1][0].shape[0]
    fitted_up, fitted_down = torch.empty_like(blocks[-1][1]), torch.empty_like(blocks[-1][2])
    summary = torch.zeros(4, dtype=torch.float64, device=device)
    lower, worse, dose_u, dose_d = 0, 0, 0., 0.
    for i in range(0, n, CHUNK):
        ix = slice(i, min(i + CHUNK, n))
        data = [(g[ix].to(device).float(), u[ix].to(device).float(), d[:, ix].T.contiguous().to(device).float())
                for g, u, d in blocks]
        new_u, new_d, loss = fit_channels(*data, grid)
        summary += loss.sum(-1)
        lower += int((loss[3] < loss[1]).sum())
        worse += int((loss[3] > loss[1]).sum())
        dose_u += float((new_u.float() - data[-1][1]).square().sum(dtype=torch.float64))
        dose_d += float((new_d.float() - data[-1][2]).square().sum(dtype=torch.float64))
        fitted_up[ix] = new_u.cpu()
        fitted_down[:, ix] = new_d.T.cpu()
    ref_u, ref_d = blocks[-1][1:]
    error = summary.tolist()
    record = {"layer": layer, "channels": n, "target_energy": error[0], "baseline_loss": error[1],
              "unrounded_loss": error[2], "bf16_loss": error[3], "bf16_better": lower, "bf16_worse": worse,
              "bf16_squared_change": {"up": dose_u, "down": dose_d},
              "bf16_changed_elements": {"up": int((fitted_up.view(torch.int16) != ref_u.view(torch.int16)).sum()),
                                        "down": int((fitted_down.view(torch.int16) != ref_d.view(torch.int16)).sum())}}
    return {up: fitted_up, down: fitted_down}, record


def construct(gpu):
    protocol = freeze()
    if OUT.exists():
        receipt = reference.trial.read(OUT)
        verify(LOCK, receipt["protocol_sha256"])
        for name, digest in receipt["model"]["shards"].items():
            verify(Path(receipt["model"]["path"]) / name, digest)
        return receipt
    WORK.mkdir(parents=True, exist_ok=True)
    lease_path = WORK.parent.parent / f"cuda{gpu}.lease"
    with ExitStack() as stack:
        lease = stack.enter_context(lease_path.open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        torch.cuda.set_device(gpu)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        device = torch.device(f"cuda:{gpu}")
        grid = quadrature(device, torch.float64)
        sources = [reference.Checkpoint(stack, protocol["sources"][role])
                   for role in ("anchor", "think", "mixed")]
        if not all(set(item.index) == set(sources[-1].index) for item in sources):
            raise ValueError("Weight inventories disagree")
        overrides, layers = {}, []
        for layer in protocol["layers"]:
            tensors, record = layer_fit(layer, sources, device, grid)
            overrides.update(tensors)
            layers.append(record)
            print(layer, record["baseline_loss"], record["bf16_loss"], flush=True)

        arrays = {key: overrides[key] if key in overrides else sources[-1].tensor(key)
                  for key in sorted(sources[-1].index)}
        parameters = sum(value.numel() for value in arrays.values())
        if parameters != protocol["parameters"]:
            raise ValueError("The stored parameter count changed")
        path = (WORK / ROLE).resolve()
        name = "model.safetensors"
        baseline = Path(protocol["sources"]["mixed"]["path"])
        assets = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json")
        with TemporaryDirectory(dir=WORK) as stage:
            staging_path = Path(stage) / ROLE
            staging_path.mkdir()
            for asset in assets:
                if (baseline / asset).is_file():
                    shutil.copyfile(baseline / asset, staging_path / asset)
            if path.exists():
                verify_path = path
                for asset in assets:
                    if (baseline / asset).is_file():
                        verify(path / asset, sha(baseline / asset))
            else:
                save_file(arrays, staging_path / name, metadata={"format": "pt"})
                verify_path = staging_path
            with safe_open(verify_path / name, framework="pt", device="cpu") as stored:
                if set(stored.keys()) != set(arrays):
                    raise ValueError("Saved tensor inventory differs from the fitted inventory")
                for key, value in arrays.items():
                    if not torch.equal(stored.get_tensor(key).view(torch.int16), value.view(torch.int16)):
                        raise ValueError(f"Saved BF16 weight differs: {key}")
            if verify_path == staging_path:
                staging_path.rename(path)

        totals = {metric: sum(row[metric] for row in layers)
                  for metric in ("target_energy", "baseline_loss", "unrounded_loss", "bf16_loss",
                                 "bf16_better", "bf16_worse", "channels")}
        receipt = {
            "protocol_sha256": sha(LOCK), "model": {"path": str(path), "shards": {name: sha(path / name)}},
            "parameters": parameters, "tensors": len(arrays), "unchanged_tensors": len(arrays) - len(overrides),
            "fitted_tensors": sorted(overrides), "gaussian_independent_channel_totals": totals, "layers": layers,
        }
        write_json(OUT, receipt)
        print(totals, flush=True)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("freeze")
    write = commands.add_parser("construct")
    write.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        construct(args.gpu)
