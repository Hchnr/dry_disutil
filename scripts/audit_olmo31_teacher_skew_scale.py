"""Measure the teacher-sized reciprocal action and its BF16 representation."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.optimize import brentq

from drydistill.fusion_export import Weights
from scripts import olmo31_teacher_skew_reciprocal as trial
from scripts.ifeval_run import sha, verify, write_json

OUT = trial.REPORT / "teacher_scale_audit.json"
BOUND = 0.5 * np.log(2.0)


def gram_rows(source, layer, heads, planes):
    result = []
    for n, w in zip(trial.weight_keys(layer, "norm"), trial.weight_keys(layer, "proj"), strict=True):
        gain = source.tensor(n, "cpu").reshape(trial.HEADS, 2, trial.PLANES_PER_HEAD)[heads, :, planes]
        projection = source.tensor(w, "cpu").reshape(trial.HEADS, 2, trial.PLANES_PER_HEAD, trial.WIDTH)
        result.append((projection[heads, :, planes].double(), gain.double()))
    return result


def outer_gram(q, k):
    return (q @ q.transpose(1, 2)) * (k @ k.transpose(1, 2))


def objective(coefficients, gram):
    return torch.einsum("ni,nij,nj->n", coefficients, gram, coefficients).clamp_min(0)


def positive_stationary(g, code_gains, math_gains):
    """Solve the stationary quartic inside the established reciprocal scale range."""
    errors, scales = [], []
    for matrix, (u, v), (m, n) in zip(g.numpy(), code_gains.numpy(), math_gains.numpy(), strict=True):
        aa = matrix[0, 0] * u * u
        bb = matrix[1, 1] * v * v
        cc = u * (matrix[0, 2] * m - matrix[0, 3] * n)
        dd = v * (matrix[1, 2] * m - matrix[1, 3] * n)
        poly = np.asarray((aa, -cc, 0.0, -dd, -bb))
        if not aa or not bb:
            errors.append(False)
            scales.append(0.0)
            continue
        # Rescale x so that the quartic's constant and leading coefficients
        # have equal magnitude even when the two physical BF16 gains differ greatly.
        balance = np.exp(0.25 * (np.log(bb) - np.log(aa)))
        scaled = poly * balance ** np.arange(4, -1, -1)
        roots = [float(x.real * balance) for x in np.roots(scaled / max(abs(scaled)))
                 if abs(x.imag) < 1e-9 * max(1, abs(x.real)) and x.real > 0]
        def derivative(s):
            x = np.exp(2 * s)
            return aa * x * x - bb / (x * x) - cc * x - dd / x

        grid = np.linspace(-BOUND, BOUND, 65)
        slopes = derivative(grid)
        for j in np.flatnonzero(np.sign(slopes[:-1]) * np.sign(slopes[1:]) < 0):
            roots.append(float(np.exp(2 * brentq(derivative, grid[j], grid[j + 1]))))
        roots.extend(np.exp(2 * grid[slopes == 0]))

        def residual(x):
            coef = np.asarray([u * x, -v / x, -m, n])
            return max(0.0, float(coef @ matrix @ coef))

        lower, upper = np.exp(-2 * BOUND), np.exp(2 * BOUND)
        choice = min([lower, upper, 1.0, *(x for x in roots if lower <= x <= upper)], key=residual)
        scales.append(0.5 * np.log(choice))
        errors.append(True)
    return torch.tensor(scales, dtype=torch.float64), torch.tensor(errors, dtype=torch.bool)


def cross(a, b):
    return a * b.flip(1)


def row_diagonals(a, b):
    return a * b


def layer_audit(layer, records, source, bundle):
    heads = torch.tensor([x["head"] for x in records])
    planes = torch.tensor([x["plane"] for x in records])
    (cq, aq), (ck, ak) = gram_rows(source["code31"], layer, heads, planes)
    (mq, bq), (mk, bk) = gram_rows(source["math31"], layer, heads, planes)
    q, k = torch.cat((cq, mq), dim=1), torch.cat((ck.flip(1), mk.flip(1)), dim=1)
    gram = outer_gram(q, k)
    c, m = cross(aq, ak), cross(bq, bk)
    old_step = torch.tensor([r["native_s"] for r in records], dtype=torch.float64)
    optimum, valid = positive_stationary(gram, c, m)
    orientations = torch.stack((optimum, -optimum), dim=1)
    exact_q, exact_k = aq * orientations.exp(), ak * (-orientations).exp()
    quant_q = exact_q.bfloat16().double()
    quant_k = exact_k.bfloat16().double()
    role_cross = {"code31": c, "exact_teacher_sized": cross(exact_q, exact_k),
                  "bf16_teacher_sized": cross(quant_q, quant_k)}
    qkey, kkey = trial.weight_keys(layer, "norm")
    for role in trial.ROLES:
        src_q = bundle[f"{role}/{qkey}"].reshape(trial.HEADS, 2, trial.PLANES_PER_HEAD)[heads, :, planes].double()
        src_k = bundle[f"{role}/{kkey}"].reshape(trial.HEADS, 2, trial.PLANES_PER_HEAD)[heads, :, planes].double()
        role_cross[role] = cross(src_q, src_k)
    # Comparing the two teachers does not materialize their rank-two kernels.
    errors = {role: objective(torch.cat((value, m), dim=1) * torch.tensor([1, -1, -1, 1]), gram)
              for role, value in role_cross.items()}
    diagonal_base = row_diagonals(aq, ak)
    adjusted_diagonal = row_diagonals(quant_q, quant_k)
    return [{
        "layer": layer + 1, "head": int(heads[i]), "plane": int(planes[i]), "solvable": bool(valid[i]),
        "old_scale_abs": float(old_step[i].abs()), "teacher_sized_scale": float(optimum[i]),
        "bf16_coordinate_changes": int((quant_q[i] != aq[i]).sum() + (quant_k[i] != ak[i]).sum()),
        "bf16_relative_diagonal_change": float((adjusted_diagonal[i] - diagonal_base[i]).norm()
                                               / diagonal_base[i].norm().clamp_min(1e-30)),
        "skew_squared_error_to_math": {r: float(e[i]) for r, e in errors.items()},
    } for i in range(len(records))]


def main():
    p = trial.checked()
    states = trial.read(trial.PLANES)
    verify(trial.LOCK, states["protocol_sha256"])
    verify(trial.BUNDLE, states["bundle_sha256"])
    trial.verify_models(p)
    torch.set_num_threads(5)
    bundle = load_file(trial.BUNDLE)
    reads = {r: Weights(p["models"][r]["path"]) for r in ("code31", "math31")}
    all_rows = []
    for layer in states["layers"]:
        if layer["planes"]:
            all_rows.extend(layer_audit(layer["layer"] - 1, layer["planes"], reads, bundle))
    used = [r for r in all_rows if r["solvable"]]
    errors = {role: sum(t["skew_squared_error_to_math"][role] for t in used)
              for role in used[0]["skew_squared_error_to_math"]}
    result = {
        "protocol_sha256": sha(trial.LOCK), "planes_sha256": sha(trial.PLANES), "source_sha256": sha(Path(__file__)),
        "method": "For each selected historical plane, find the single reciprocal gain amplitude that minimizes "
                  "the exact rank-two skew-kernel Frobenius error to Math when retaining Code's projection rows. "
                  "Positive roots of the quartic in the established reciprocal range and both boundaries "
                  "compete with the zero edit. Assess the ideal and rounded gains "
                  "on the same analytic metric. No task inputs, calibration, scoring, or extra checkpoint.",
        "absolute_reciprocal_log_bound": BOUND,
        "solvable_planes": len(used), "total_planes": len(all_rows),
        "median_abs_optimal_s": float(np.median([abs(t["teacher_sized_scale"]) for t in used])),
        "median_historical_s": float(np.median([t["old_scale_abs"] for t in used])),
        "median_optimal_to_historical_amplitude": float(np.median(
            [abs(t["teacher_sized_scale"]) / t["old_scale_abs"] for t in used])),
        "completely_rounded_away": sum(t["bf16_coordinate_changes"] == 0 for t in used),
        "relative_skew_squared_error_to_math": {r: x / errors["code31"] for r, x in errors.items()},
        "rows": all_rows,
    }
    write_json(OUT, result)
    print({k: v for k, v in result.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
