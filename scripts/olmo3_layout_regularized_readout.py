"""Match the physical dose while softly penalizing high-variance layout directions."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts import fit_olmo3_prefix_posterior_readout as belief
from scripts import fit_olmo3_shape_projected_readout as fit
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts import olmo3_shape_projected_readout as shape
from scripts.ifeval_run import sha, verify, write_json

REPORT = shape.REPORT / "regularized"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "construction.json"
RETENTION = .9
ROLE = "regularized"


def freeze():
    physical = shape.READ(shape.OUT)
    verify(fit.LOCK, physical["fit_protocol_sha256"])
    if LOCK.exists():
        p = shape.READ(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        return p
    files = (Path(__file__), shape.OUT, fit.LOCK, Path(fit.__file__),
             shape.REPORT / "held_subspace_geometry.json")
    REPORT.mkdir(parents=True, exist_ok=True)
    p = {"pins": {str(f): sha(f) for f in files}, "minimum_weighted_input_energy_retained": RETENTION,
         "squared_bf16_dose_ceiling": physical["matched_physical_squared_dose"], "max_relative_penalty_scale": 4096,
         "scope": "Post-monitor exploratory ablation: use the same two native fit layouts and posterior targets "
                  "without reading any cold outcome. Ridge weighting on edit directions scales with "
                  "observed fit layout variance, with a ceiling chosen solely to retain 90% of "
                  "weighted mean input energy. This candidate is separate from the frozen paired "
                  "versus hard projection contrast. Same output head, BF16 dose, and parameter count."}
    write_json(LOCK, p)
    return p


def shrink_parameters(hidden, weights, vectors, spectrum, retention, max_scale):
    if len(vectors) == 0:
        return spectrum[:0], 0.0, 1.0
    weighted = hidden * weights.sqrt()[:, None].double()
    energy_by_direction = (weighted @ vectors.T).square().sum(dim=0)
    total_energy = weighted.square().sum()
    relative_variance = (spectrum[:len(vectors)] / spectrum[0]).square()
    low, high = 0.0, float(max_scale)
    for _ in range(40):
        mid = (low + high) / 2
        inv = (1 + mid * relative_variance).reciprocal()
        remains = 1.0 - float((energy_by_direction * (1 - inv)).sum() / total_energy)
        if remains >= retention:
            low = mid
        else:
            high = mid
    inv = (1 + low * relative_variance).reciprocal()
    remains = 1.0 - float((energy_by_direction * (1 - inv)).sum() / total_energy)
    return inv.sqrt() - 1.0, low, remains


def shrink(x, vectors, factors):
    return x + ((x @ vectors.T) * factors) @ vectors


@torch.inference_mode()
def run(gpu):
    p = freeze()
    if OUT.exists():
        r = shape.READ(OUT)
        verify(LOCK, r["protocol_sha256"])
        for f, expected in r["model"]["shards"].items():
            verify(Path(r["model"]["path"]) / f, expected)
        return
    source = shape.freeze()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    aliases = torch.tensor(source["unsupported_alias_ids"], device=device, dtype=torch.long)
    with ExitStack() as stack:
        lease = stack.enter_context((shape.WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        tape = belief.load_tapes(exp.freeze(), stack)
        layouts = fit.load_layouts(stack)
        root = Path(source["base"]["path"])
        base = exp.base.reference.Checkpoint(stack, source["base"])
        original = base.tensor(exp.READOUT)
        h, d, w, y = fit.fit_tables(shape.READ(exp.CASES), layouts, tape, aliases, device)
        vectors, spec = fit.layout_basis(d, w, shape.RANK_TOL)
        scaling, s, retained = shrink_parameters(h, w, vectors, spec, RETENTION, p["max_relative_penalty_scale"])
        active = y.ne(0).any(dim=0)
        active_cpu = active.cpu()
        old_rows = original[active_cpu].to(device).double()
        solution, ridge = fit.solve(shrink(h, vectors, scaling), w, y[:, active].contiguous())
        del y
        delta = belief.row_bound(shrink(solution, vectors, scaling), old_rows)
        values, dose, physical_scale = belief.match_dose(old_rows, delta, p["squared_bf16_dose_ceiling"])
        if not dose > 0:
            raise ValueError("The measured soft edit has no BF16 response")
        updated = original.clone()
        updated[active_cpu] = values.cpu()
        model = exp.physical.write_model(base, {exp.READOUT: updated}, root, "shape_regularized_readout",
                                         source["parameters"])
        stats, measured = {}, values.double() - old_rows
        for cohort in ("fit", "monitor"):
            for domain in exp.DOMAIN_NAMES:
                noise, mean = 0., 0.
                n = 0
                for row in shape.READ(exp.CASES):
                    if row["cohort"] != cohort or row["domain"] != domain:
                        continue
                    key = row["path_id"] + ".hidden"
                    a, b = (layouts[layout].get_tensor(key).to(device).double() for layout in shape.SHAPES)
                    noise += float(((b - a) @ measured.T).square().sum())
                    mean += float((((b + a) / 2) @ measured.T).square().sum())
                    n += a.shape[0] * measured.shape[0]
                stats[f"{cohort}_{domain}"] = {"shape_disagreement_rms": (noise / n) ** .5,
                                               "signal_to_shape_noise": (mean / max(noise, 1e-40)) ** .5}
        result = {"protocol_sha256": sha(LOCK), "model": {k: model[k] for k in ("path", "shards")},
                  "parameters": model["parameters"], "regularization_scale": s, "retained_mean_energy": retained,
                  "ridge": ridge, "squared_bf16_dose": dose, "physical_scale": physical_scale,
                  "post_round_layout_response": stats}
        write_json(OUT, result)
        print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int)
    args = p.parse_args()
    if args.gpu is None:
        freeze()
    else:
        run(args.gpu)
