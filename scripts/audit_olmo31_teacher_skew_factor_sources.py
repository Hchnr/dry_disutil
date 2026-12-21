"""Separate projection-row and RMS-gain contributions to the teacher skew signal."""

from pathlib import Path

import numpy as np
import torch

from drydistill.fusion_export import Weights
from scripts import olmo31_teacher_skew_reciprocal as trial
from scripts.ifeval_run import sha, verify, write_json

OUT = trial.REPORT / "teacher_factor_audit.json"


def effective(source, index, heads, planes, gain_source):
    pairs = []
    for w, g in zip(trial.weight_keys(index, "proj"), trial.weight_keys(index, "norm"), strict=True):
        vectors = source.tensor(w, "cpu").reshape(trial.HEADS, 2, trial.PLANES_PER_HEAD, trial.WIDTH)
        gains = gain_source.tensor(g, "cpu").reshape(trial.HEADS, 2, trial.PLANES_PER_HEAD)
        pairs.append(vectors[heads, :, planes].double() * gains[heads, :, planes].double().unsqueeze(-1))
    return pairs


def sign_projection(code_q, code_k, x_q, x_k):
    return trial.relative_direction(code_q, code_k, x_q, x_k)[0]


def share(g, d):
    both = g + d
    return {
        "signed_norm": float(np.linalg.norm(both)),
        "gain_only_rms": float(np.sqrt(np.mean(np.square(g)))),
        "projection_only_rms": float(np.sqrt(np.mean(np.square(d)))),
        "sign_agreement_gain_component": int(np.sum(g * both > 0)),
        "sign_agreement_projection_component": int(np.sum(d * both > 0)),
        "gain_component_dominates_absolute": int(np.sum(np.abs(g) > np.abs(d))),
        "projection_component_dominates_absolute": int(np.sum(np.abs(d) > np.abs(g))),
        "components_negative_product": int(np.sum(g * d < 0)),
    }


@torch.inference_mode()
def main():
    p, plan = trial.checked(), trial.read(trial.PLANES)
    verify(trial.LOCK, plan["protocol_sha256"])
    trial.verify_models(p)
    torch.set_num_threads(5)
    code, math = [Weights(p["models"][role]["path"]) for role in ("code31", "math31")]
    results = []
    for layer in plan["layers"]:
        if not layer["planes"]:
            continue
        i = layer["layer"] - 1
        heads = torch.tensor([r["head"] for r in layer["planes"]])
        planes = torch.tensor([r["plane"] for r in layer["planes"]])
        code_native = effective(code, i, heads, planes, code)
        math_native = effective(math, i, heads, planes, math)
        math_proj = effective(math, i, heads, planes, code)
        math_gain = effective(code, i, heads, planes, math)
        proj_path, gain_path, full = [
            sign_projection(*code_native, *rows) for rows in (math_proj, math_gain, math_native)
        ]
        # Marginal contribution averaged over the two possible factor-replacement orders.
        gain = 0.5 * (gain_path + full - proj_path)
        proj = 0.5 * (proj_path + full - gain_path)
        expected = torch.tensor([r["teacher_projection"] for r in layer["planes"]], dtype=torch.float64)
        torch.testing.assert_close(full, expected, rtol=1e-9, atol=1e-14)
        torch.testing.assert_close(gain + proj, full, rtol=1e-9, atol=1e-14)
        for j, record in enumerate(layer["planes"]):
            results.append({"layer": i + 1, "head": record["head"], "plane": record["plane"],
                            "projection_only": float(proj_path[j]), "gain_only": float(gain_path[j]),
                            "full": float(full[j]), "projection_contribution": float(proj[j]),
                            "gain_contribution": float(gain[j])})
    g = np.array([r["gain_contribution"] for r in results])
    d = np.array([r["projection_contribution"] for r in results])
    normalized = np.maximum(np.abs(g + d), 1e-30)
    result = {
        "protocol_sha256": sha(trial.LOCK), "planes_sha256": sha(trial.PLANES), "source_sha256": sha(Path(__file__)),
        "method": "Measure exact signed projections onto the Code reciprocal rotational derivative under "
                  "all four combinations of the original teacher projection rows and normalization gains. "
                  "Average each factor's marginal difference over the two replacement orders. The sum "
                  "reproduces the actual teacher signal, with no task data or new model.",
        "raw_projection_scale": share(g, d), "normalized_per_plane": share(g / normalized, d / normalized),
        "planes": len(results), "rows": results,
    }
    write_json(OUT, result)
    print(result["planes"], result["raw_projection_scale"], result["normalized_per_plane"], flush=True)


if __name__ == "__main__":
    main()
