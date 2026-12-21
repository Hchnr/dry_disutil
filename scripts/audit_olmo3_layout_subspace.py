"""Check whether the fitted batch-layout noise subspace transfers to new prompts."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts import fit_olmo3_shape_projected_readout as fit
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts import olmo3_shape_projected_readout as shape
from scripts.ifeval_run import sha, verify, write_json

OUT = shape.REPORT / "held_subspace_geometry.json"


def tables(rows, pair):
    count = Counter(r["case_id"] for r in rows)
    means, deltas, weights = [], [], []
    for r in rows:
        name = r["path_id"] + ".hidden"
        a, b = (tape.get_tensor(name).double() for tape in pair)
        means.append((a + b) / 2)
        deltas.append(b - a)
        weights.append(torch.full((len(a),), 1 / (count[r["case_id"]] * len(a)), dtype=torch.float32))
    return torch.cat(means), torch.cat(deltas), torch.cat(weights).double()


def measurement(h, d, weight, basis):
    h_weighted, d_weighted = (x * weight.sqrt()[:, None] for x in (h, d))
    return {"layout_difference_squared_fraction_in_fit_span":
            float((d_weighted @ basis.T).square().sum() / d_weighted.square().sum()),
            "average_hidden_squared_fraction_in_fit_span":
            float((h_weighted @ basis.T).square().sum() / h_weighted.square().sum()),
            "positions": len(h)}


@torch.inference_mode()
def run():
    p = fit.freeze()
    creation = shape.READ(shape.OUT)
    verify(fit.LOCK, creation["fit_protocol_sha256"])
    cases = shape.READ(exp.CASES)
    with ExitStack() as stack:
        layouts = fit.load_layouts(stack)
        pair = tuple(layouts[b] for b in shape.SHAPES)
        train, direction, w = tables([r for r in cases if r["cohort"] == "fit"], pair)
        basis, spectrum = fit.layout_basis(direction, w, p["tolerance_relative_for_shape_span"])
        if len(basis) != creation["finite_layout_span"] or not torch.allclose(
            spectrum, torch.tensor(creation["singular_values"], dtype=spectrum.dtype), atol=1e-8, rtol=1e-7
        ):
            raise ValueError("The CPU rank witness did not reproduce the physical fit's layout spectrum")
        observations = {}
        for domain in exp.DOMAIN_NAMES:
            h, d, weight = tables([r for r in cases if r["cohort"] == "monitor" and r["domain"] == domain], pair)
            observations[domain] = measurement(h, d, weight, basis)
    value = {"fit_protocol_sha256": sha(fit.LOCK), "construction_sha256": sha(shape.OUT),
             "audit_code_sha256": sha(Path(__file__)), "rank": len(basis), "hidden_width": train.shape[1],
             "isotropic_reference_fraction": len(basis) / train.shape[1],
             "fit_measurement": measurement(train, direction, w, basis), "monitor": observations}
    write_json(OUT, value)
    print(value, flush=True)


if __name__ == "__main__":
    run()
