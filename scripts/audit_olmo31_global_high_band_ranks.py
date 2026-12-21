"""Compare globally funded shared and separate highest-frequency Q/K factors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from warnings import catch_warnings, filterwarnings

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from drydistill.query_compact import read_weights
from scripts import audit_olmo31_high_band_shared_factor as local
from scripts.ifeval_run import sha, verify

REPORT = local.REPORT.parent / "global_high_band_ranks"
LOCK, RESULT = (REPORT / name for name in ("protocol.json", "spectrum.json"))
BUDGET = local.PER_LAYER * 32
READ, WRITE = local.READ, local.WRITE
CATALOG = {
    "balanced_inplace_gain": {"shared_floor": 64, "separate_floor": 32, "new_gains": False},
    "no_floor_inplace_gain": {"shared_floor": 0, "separate_floor": 0, "new_gains": False},
    "balanced_explicit_gain": {"shared_floor": 64, "separate_floor": 32, "new_gains": True},
}


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(path, digest)
        return plan
    reference = READ(local.LOCK)
    verify(local.LOCK, READ(local.RESULT)["protocol_sha256"])
    source = reference["source_action_config"]
    paths = (Path(__file__), Path(local.__file__), local.LOCK, local.RESULT, Path(source))
    plan = {
        "pins": {str(path): sha(path) for path in paths},
        "exact_parameter_budget": BUDGET,
        "dense": reference["dense"],
        "action_config": source,
        "catalog": CATALOG,
        "rank_ranges": "Every integer from the respective floor up to the omitted output row count. "
                       "Use exact full squared singular spectra of gain-weighted omitted rows in FP64.",
        "cost": "A shared rank stores one input-direction vector and its Q and K coefficients. A separate "
                "rank stores one input vector and only the corresponding side's coefficients. Charge raw "
                "BF16 scalar counts: r*(hidden + omitted_output_rows). In-place gains occupy the original "
                "already stored norm slots, or pay one new BF16 scalar per omitted row in the explicit "
                "sensitivity. The original row-index mask is metadata. No trainable denominator changes.",
        "allocation": "Optimize captured FP64 squared singular values under the total integer budget. "
                      "Fractional density bound, then remove ranks whose dual loss exceeds the incumbent "
                      "optimality gap. Use HiGHS binary selection under one rank per group and exact integer "
                      "cost. Report an upper bound and discrete assignment. Budget remainder is unused.",
        "reconstruction": "Measure actual BF16 unweighted coefficient and basis reconstruction in FP32 for "
                          "the prespecified balanced in-place assignments against the same omitted rows. "
                          "Run weights only on CPU, with no model forward. No end-to-end or latency claim.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WRITE(LOCK, plan)
    return plan


def spectrum(raw, gain):
    weighted = raw.double() * gain.double()[:, None]
    gram = (weighted @ weighted.T).numpy()
    values, vectors = eigh(gram, check_finite=False, driver="evd")
    spectrum = np.maximum(values[::-1].copy(), 0)
    return spectrum, vectors[:, ::-1].copy(order="F"), float(np.trace(gram))


def layer_groups(dense, config, layer):
    width = config["hidden_size"]
    half = width // config["num_attention_heads"] // 2
    band = torch.arange(width).remainder(half) < half // 4
    groups, original_high = {}, 0
    for side, field in local.lag.SIDES.items():
        omit = torch.ones(width, dtype=torch.bool)
        omit[config[field][layer]["keep"]] = False
        prefix = f"model.layers.{layer}.self_attn.{side}"
        raw, gain = [dense[prefix + suffix].float() for suffix in ("_proj.weight", "_norm.weight")]
        original_high += float((raw[band] * gain[band, None]).double().square().sum())
        groups[side] = (raw[omit & band], gain[omit & band])
    groups["shared"] = tuple(torch.cat([groups[s][i] for s in ("q", "k")]) for i in range(2))
    return groups, original_high


def allocation(blocks, budget, floor):
    costs = np.array([b["cost"] for b in blocks])
    ranks0 = np.full(len(blocks), floor, dtype=int)
    if budget < ranks0 @ costs or any(floor > len(b["spectrum"]) for b in blocks):
        raise ValueError("The balanced rank floor cannot fit")
    curves = [np.r_[0., np.cumsum(b["spectrum"])] for b in blocks]
    maximum = sum(t[-1] for t in curves)
    order = sorted(((-float(value)/costs[i], i, r) for i, b in enumerate(blocks)
                    for r, value in enumerate(b["spectrum"][floor:], start=floor+1)))
    incumbent_ranks = ranks0.copy()
    spent, multiplier = int(incumbent_ranks @ costs), None
    for negative_density, group, rank in order:
        if spent + costs[group] <= budget and rank == incumbent_ranks[group] + 1:
            incumbent_ranks[group] = rank
            spent += int(costs[group])
        elif multiplier is None:
            multiplier = -negative_density
    multiplier = 0 if multiplier is None else multiplier
    incumbent = sum(float(curve[r]) for curve, r in zip(curves, incumbent_ranks, strict=True))
    duals = [curve - multiplier*int(cost)*np.arange(len(curve)) for curve, cost in zip(curves, costs, strict=True)]
    peaks = [float(reduced[floor:].max()) for reduced in duals]
    upper = budget*multiplier + sum(peaks)
    if upper < incumbent - 1e-8 * maximum:
        raise ValueError("Fractional certificate lower than a feasible rank assignment")
    tolerance = 1e-12 * maximum
    gap = max(upper - incumbent, 0.)
    choices = [np.flatnonzero((reduced >= peak-gap-tolerance) & (np.arange(len(reduced)) >= floor))
               for reduced, peak in zip(duals, peaks, strict=True)]
    if any(rank not in candidates for rank, candidates in zip(incumbent_ranks, choices, strict=True)):
        raise ValueError("Dual pruning discarded the measured integer incumbent")

    ranks = incumbent_ranks
    sizes = [len(c) for c in choices]
    groups = np.repeat(np.arange(len(blocks)), sizes)
    rows = np.concatenate(choices)
    column = np.arange(len(rows))
    fits = rows * costs[groups]
    value = np.concatenate([curve[selected] - curve[selected[0]]
                            for curve, selected in zip(curves, choices, strict=True)])
    matrix = csc_matrix((np.r_[np.ones(len(rows)), fits],
                         (np.r_[groups, np.full(len(rows), len(blocks))], np.r_[column, column])))
    constraints = LinearConstraint(matrix, np.r_[np.ones(len(blocks)), 0],
                                   np.r_[np.ones(len(blocks)), budget])
    with catch_warnings():
        filterwarnings("ignore", message="Unrecognized options detected")
        solved = milp(-value/maximum, integrality=np.ones(len(rows)), bounds=Bounds(0, 1),
                      constraints=constraints, options={"time_limit": 35., "mip_rel_gap": 1e-10, "threads": 1})
    if solved.x is not None:
        picked = np.flatnonzero(solved.x > .5)
        if not np.array_equal(groups[picked], np.arange(len(blocks))) or int(fits[picked].sum()) > budget:
            raise ValueError("Integer solver returned an invalid allocation")
        optimum = sum(float(curve[r]) for curve, r in zip(curves, rows[picked], strict=True))
        if optimum >= incumbent - tolerance:
            ranks = rows[picked]
            incumbent = optimum
    solver_bound = getattr(solved, "mip_dual_bound", None)
    if solver_bound is not None and np.isfinite(solver_bound):
        solver_upper = sum(float(c[x[0]]) for c, x in zip(curves, choices, strict=True)) - solver_bound * maximum
        upper = min(upper, max(solver_upper, incumbent))
    return {
        "factor_parameters": int(ranks @ costs),
        "floor_rank": floor, "remaining_choices_after_dual_pruning": sum(sizes),
        "ranks": ranks.tolist(), "ideal_captured_energy": incumbent,
        "ideal_upper_energy": max(upper, incumbent), "ideal_gain_recovered_pct": 100*incumbent/maximum,
        "ideal_upper_pct": 100*max(upper, incumbent)/maximum,
        "solver_status": int(solved.status), "solver_message": solved.message,
        "certificate_includes_storage_coefficients": True,
    }


def bf16_reconstruct(raw, gain, vectors, values, rank):
    if rank == 0:
        energy = float((raw * gain[:, None]).double().square().sum())
        return [energy, energy, float(raw.double().square().sum())]
    left = torch.from_numpy(vectors[:, :rank])
    weighted = raw.double() * gain.double()[:, None]
    basis = ((weighted.T @ left) / torch.from_numpy(values[:rank]).clamp_min(1e-30).sqrt()).float()
    return local.reconstruction(raw, gain, basis)


def run(threads):
    plan = freeze()
    root = Path(plan["dense"]["path"])
    files = [(root / name, h) for name, h in plan["dense"]["shards"].items()]
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda item: verify(*item), files))
    cfg = READ(plan["action_config"])
    dense = read_weights(root)
    modes, prepared, details = {"shared": [], "separate": []}, [], []
    for layer, kind in enumerate(cfg["layer_types"]):
        started = monotonic()
        groups, original_high = layer_groups(dense, cfg, layer)
        prepared.append({})
        summary = {"layer": layer, "type": kind, "dense_high_band_gain_energy": original_high, "blocks": {}}
        for side, (raw, gain) in groups.items():
            values, vectors, trace = spectrum(raw, gain)
            cost = cfg["hidden_size"] + len(raw)
            block = {"layer": layer, "side": side, "cost": cost, "omitted_rows": len(raw), "spectrum": values}
            modes["shared" if side == "shared" else "separate"].append(block)
            summary["blocks"][side] = {"omitted_rows": len(raw), "unit_cost": cost,
                                       "weighted_energy": trace, "full_squared_singular_values": values.tolist()}
            prepared[-1][side] = values, vectors
        details.append(summary)
        print("full spectra", layer, kind, round(monotonic() - started, 2), flush=True)

    omitted_count = sum(b["omitted_rows"] for b in modes["shared"])
    solutions = {}
    for scenario, spec in plan["catalog"].items():
        overhead = omitted_count if spec["new_gains"] else 0
        solutions[scenario] = {}
        for mode, blocks in modes.items():
            result = allocation(blocks, plan["exact_parameter_budget"]-overhead, spec[mode + "_floor"])
            result["additional_gain_parameters"] = overhead
            result["all_parameters"] = result["factor_parameters"] + overhead
            result["unused_budget"] = plan["exact_parameter_budget"] - result["all_parameters"]
            solutions[scenario][mode] = result
            print(scenario, mode, result["all_parameters"], result["ideal_gain_recovered_pct"],
                  result["ideal_upper_pct"], result["solver_status"], flush=True)

    primary = solutions["balanced_inplace_gain"]
    ranks = {(b["layer"], b["side"]): rank for mode, blocks in modes.items()
             for b, rank in zip(blocks, primary[mode]["ranks"], strict=True)}
    sums = {mode: np.zeros(3) for mode in modes}
    for layer, spectrum_vectors in enumerate(prepared):
        groups, _ = layer_groups(dense, cfg, layer)
        for side, (raw, gain) in groups.items():
            rank = ranks[layer, side]
            values, vectors = spectrum_vectors[side]
            measurement = bf16_reconstruct(raw, gain, vectors, values, rank)
            report = details[layer]["blocks"][side]
            report["primary_rank"] = rank
            report["primary_bf16_weighted_energy"] = measurement[0]
            report["primary_bf16_weighted_residual"] = measurement[1]
            report["primary_bf16_unweighted_residual"] = measurement[2]
            sums["shared" if side == "shared" else "separate"] += measurement

    dense_high = sum(d["dense_high_band_gain_energy"] for d in details)
    for mode, (energy, residual, ordinary) in sums.items():
        primary[mode]["bf16_precision_gain_recovered_pct"] = 100*(1-residual/energy)
        primary[mode]["bf16_residual_as_dense_high_band_pct"] = 100*residual/dense_high
        primary[mode]["bf16_measured_weighted_energy"] = energy
        primary[mode]["bf16_measured_weighted_residual"] = residual
        primary[mode]["bf16_measured_unweighted_residual"] = ordinary
    result = {"protocol_sha256": sha(LOCK), "budget": BUDGET, "threads": threads, "layers": details,
              "zero_data": True, "gpu_ops": 0, "dense_high_band_gain_energy": dense_high,
              "per_layer_shared_reference_sha256": sha(local.RESULT), "solutions": solutions}
    WRITE(RESULT, result)
    print(RESULT, sha(RESULT), {m: primary[m]["bf16_precision_gain_recovered_pct"] for m in modes}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=12)
    options = parser.parse_args()
    if not 1 <= options.threads <= 16:
        parser.error("Choose between 1 and 16 CPU threads for this audit")
    torch.set_num_threads(options.threads)
    run(options.threads)
