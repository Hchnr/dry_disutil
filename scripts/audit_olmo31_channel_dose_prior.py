"""Test sensitivity of the zero-text donor ordering to numerical and input priors."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from drydistill.fusion_export import Weights
from scripts import eval_olmo31_channel_dose_reallocation as study
from scripts.ifeval_run import sha, verify, write_json

REPORT = study.REPORT / "input_prior"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "stability.json"
SEED = 202612210520
PRIORS = ("unit", "embedding", "inverse_half_embedding", "tempered", "inverse_tempered")


def freeze():
    design = study.freeze()
    pins = (study.DESIGN, Path(__file__))
    record = {
        "pins": {str(p): sha(p) for p in pins},
        "teachers": design["teachers"],
        "all_layers": design["layers"],
        "priors": list(PRIORS), "seed": SEED,
        "construction_samples": 0, "model_forwards": 0,
        "scope": "Keep the two exported checkpoints unchanged. Recompute teacher energy "
                 "ratios under diagonal Gaussian input priors, normalized to unit mean variance. "
                 "Embedding prior uses Code's raw embedding column second moment over all vocabulary "
                 "rows. Inverse half and paired fixed seeded log-variance tilts are stress tests, "
                 "not estimates of late-layer activity. Pure numerical control increases the "
                 "Gauss-Hermite order to 64 and uses FP64 for the one-dimensional integral.",
    }
    REPORT.mkdir(exist_ok=True, parents=True)
    if LOCK.exists():
        if study.READ(LOCK) != record:
            raise ValueError("Witness stability protocol changed")
    else:
        write_json(LOCK, record)
    return record, design


def prior_bank(source):
    vocab = source.tensor("model.embed_tokens.weight", "cpu")
    widths = vocab.shape[1]
    square = torch.zeros(widths, dtype=torch.float64)
    for block in vocab.split(4096):
        square += block.double().square().sum(0)
    del vocab
    scale = square.clamp_min(1e-30)
    scale /= scale.mean()
    tilted = torch.randn(scale.shape, generator=torch.Generator().manual_seed(SEED), dtype=torch.float64)
    tilted = (.25 * tilted.clamp(-2, 2)).exp()
    matrix = torch.stack((torch.ones_like(scale), scale, scale.rsqrt(), tilted, tilted.reciprocal()), dim=1)
    return (matrix / matrix.mean(0)).contiguous()


def moment(gvar, uvar, covar, energy, n):
    x, w = np.polynomial.hermite.hermgauss(n)
    z = torch.from_numpy(x * np.sqrt(2))
    p = torch.from_numpy(w / np.sqrt(np.pi))
    var = gvar.double().clamp_min(1e-20)
    sigma = var.sqrt()
    codeviation = (covar.double() / sigma).square()
    residual = (uvar.double() - codeviation).clamp_min(0)
    values = torch.nn.functional.silu(sigma.unsqueeze(-1) * z).square()
    g = (values * (residual.unsqueeze(-1) + codeviation.unsqueeze(-1) * z.square())) @ p
    return (g * energy[:, None].double()).clamp_min(1e-20)


def profile(source, layer, p, norm):
    base = f"model.layers.{layer}.mlp"
    gate, up, down = [
        source.tensor(base + f".{k}_proj.weight", "cpu").float() for k in ("gate", "up", "down")
    ]
    actual = (down * norm[:, None]).square().sum(0)
    moments = [w @ p for w in (gate.square(), up.square(), gate * up)]
    return moment(*moments, actual, 20), moment(*(t[:, :1] for t in moments), actual, 64)


def compare(numerical, observed):
    a, b = numerical.numpy(), observed.numpy()
    k = len(a) // 10
    order_a, order_b = (x.argsort(kind="stable") for x in (a, b))
    upper = len(set(order_a[-k:]) & set(order_b[-k:])) / k
    lower = len(set(order_a[:k]) & set(order_b[:k])) / k
    ra, rb = rankdata(a), rankdata(b)
    return {"score_rmse": float(np.sqrt(np.square(a - b).mean())),
            "Spearman": float(np.corrcoef(ra, rb)[0, 1]),
            "sign_agreement": float((np.sign(a) == np.sign(b)).mean()),
            "retained_top_decile": float(upper), "retained_bottom_decile": float(lower)}


@torch.inference_mode()
def run():
    plan, original = freeze()
    if OUT.exists():
        verify(LOCK, study.READ(OUT)["protocol_sha256"])
        return
    for model in plan["teachers"].values():
        for part, mark in model["shards"].items():
            verify(Path(model["path"]) / part, mark)
    code, math = [Weights(plan["teachers"][r]["path"]) for r in study.TEACHERS]
    bank = prior_bank(code)
    p = bank.float()
    rows = {}
    for layer in plan["all_layers"]:
        gain = code.tensor(f"model.layers.{layer}.post_feedforward_layernorm.weight", "cpu").float()
        c20, c64 = profile(code, layer, p, gain)
        m20, m64 = profile(math, layer, p, gain)
        kept = torch.ones(len(c20), dtype=torch.bool)
        kept[original["excluded_columns"][layer]] = False
        s = (m20[kept] / c20[kept]).log()
        s64 = (m64[kept, 0] / c64[kept, 0]).log()
        rows[str(layer)] = {"unit_64_vs_unit_20": compare(s64, s[:, 0])}
        for j, name in enumerate(PRIORS[1:], 1):
            rows[str(layer)][name] = compare(s[:, 0], s[:, j])
        print("channel prior sensitivity layer", layer + 1, flush=True)
    median = {name: {metric: float(np.median([r[name][metric] for r in rows.values()]))
                     for metric in rows["16"][name]} for name in rows["16"]}
    output = {"protocol_sha256": sha(LOCK), "layerwise": rows, "layerwise_medians": median,
              "variance_minmax": {x: [float(bank[:, j].min()), float(bank[:, j].max())] for j, x in enumerate(PRIORS)}}
    write_json(OUT, output)
    print(OUT, sha(OUT), median, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run()
