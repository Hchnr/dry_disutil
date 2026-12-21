"""Select individually removable RoPE axes and allocate a fixed RMS repair budget by covariance tail."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from olmo2_plane_validation import olmo2_config
from query_layered_frontier import write_student
from query_plane_frontier import projection_names

from drydistill.eval_data import sha256
from drydistill.query_compact import PROJECTION_CONFIGS, read_weights
from drydistill.single_probe import dump


def plane_bound(gain, base, selected):
    """An upper bound uniform over the relative RoPE angle for the incremental removed block."""
    before, after = ~base, ~selected
    q, k = gain.unbind(-2)
    old = before[..., 0, :, None] & before[..., 1, None, :]
    new = after[..., 0, :, None] & after[..., 1, None, :]
    lost = q[..., :, None] * k[..., None, :] * (old & ~new)
    diagonal = lost.diagonal(dim1=-2, dim2=-1)
    crossed = torch.stack((lost[..., 0, 1], lost[..., 1, 0]), dim=-1)
    triangle = torch.hypot(diagonal.amax(-1), crossed.amax(-1))
    frobenius = torch.maximum(diagonal.norm(dim=-1), crossed.norm(dim=-1))
    bound = torch.minimum(triangle, frobenius)
    qmax, kmax = (gain * before).amax(-1).unbind(-1)
    return torch.where((~after.any(dim=-1)).any(-1), torch.minimum(bound, qmax * kmax), bound)


def most_axes(gain, base, block_limit):
    chosen, counts, bounds = base.clone(), torch.zeros_like(base[..., 0, 0], dtype=torch.long), torch.zeros_like(gain[..., 0, 0])
    for code in range(1, 16):
        subset = torch.tensor([bool(code & (1 << i)) for i in range(4)], device=base.device).reshape(2, 2)
        candidate = base | subset
        additional = (candidate & ~base).sum((-2, -1))
        certificate = plane_bound(gain, base, candidate)
        preferred = (additional > counts) | ((additional == counts) & (certificate < bounds))
        update = preferred & (certificate <= block_limit)
        counts = torch.where(update, additional, counts)
        bounds = torch.where(update, certificate, bounds)
        chosen = torch.where(update[..., None, None], candidate, chosen)
    return chosen, bounds, counts


def covariance_tails(rows, sketches):
    """Frobenius norm of RᵀR minus the Gram of each prefix of the sketch."""
    total = (rows @ rows.T).double().square().sum()
    overlap = (rows @ sketches.T).double().square().sum(0).cumsum(0)
    kept = (sketches @ sketches.T).double().square().cumsum(0).cumsum(1).diagonal()
    return torch.cat((total.sqrt()[None], (total - 2 * overlap + kept).clamp_min(0).sqrt()))


def choose_ranks(costs, budget):
    """Globally minimize the largest listed tail subject to a row budget, including one diagonal row each."""
    if budget < len(costs):
        raise ValueError("RMS budget cannot reserve one diagonal correction per projection")
    possible = sorted({value for row in costs for value in row})

    def at_threshold(value):
        return [next((rank for rank, error in enumerate(row, 1) if error <= value), budget + 1) for row in costs]

    low, high = 0, len(possible) - 1
    while low < high:
        mid = (low + high) // 2
        if sum(at_threshold(possible[mid])) <= budget:
            high = mid
        else:
            low = mid + 1
    ranks = at_threshold(possible[low])
    for _ in range(budget - sum(ranks)):
        eligible = [(row[r-1] - row[r], i) for i, (row, r) in enumerate(zip(costs, ranks, strict=True))
                    if r < len(row) and row[r] < row[r-1]]
        if not eligible:
            break
        ranks[max(eligible)[1]] += 1
    return ranks


def plane_view(x, layers, heads, width):
    return x.reshape(layers, 2, heads, 2, width // 2).permute(0, 2, 4, 1, 3)


def axis_view(x, layers, size):
    return x.permute(0, 3, 1, 4, 2).reshape(layers, 2, size)


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    plan = json.loads(args.plan.read_text())
    teacher, base, output = (Path(plan[key]) for key in ("teacher", "base", "candidate"))
    frozen = {"teacher_config": teacher / "config.json", "teacher_source": teacher / "source.json",
              "base_mapping": base / "mapping.json", "base_config": base / "config.json",
              "native_scorer": Path(__file__).with_name("olmo2_plane_validation.py")}
    if output.exists() or any(sha256(file) != plan[f"{name}_sha256"] for name, file in frozen.items()):
        raise ValueError("The output must be fresh and source files must match the frozen design")
    cfg = olmo2_config(teacher)
    native = json.loads(frozen["teacher_config"].read_text())
    if cfg.num_attention_heads != cfg.num_key_value_heads or native.get("rope_scaling") is not None:
        raise ValueError("The fixed direct-score bound assumes native unit-amplitude MHA RoPE")
    state, student = read_weights(teacher), read_weights(base)
    if sum(w.numel() for w in student.values()) != plan["base_parameters"]:
        raise ValueError("The published base has a different parameter count")
    meta = json.loads(frozen["base_config"].read_text())
    names = list(projection_names(cfg.num_hidden_layers))
    roles = tuple(PROJECTION_CONFIGS)
    gains = torch.stack([torch.stack([state[name + "_norm.weight"].float() for name in layer]) for layer in names])
    old = torch.ones_like(gains, dtype=torch.bool)
    for side, role in enumerate(roles):
        for layer, entry in enumerate(meta[PROJECTION_CONFIGS[role]]):
            if entry["rank"] != 16 or not entry["diagonal"]:
                raise ValueError("Expected the verified rank-16 reference")
            old[layer, side, entry["keep"]] = False
    layers, size, heads = cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads
    width = size // heads
    cap = math.log(plan["allowed_fixed_rms_per_key_probability_ratio"]) / 2
    block_cap = cap * math.sqrt(width) / size
    conservative_gain = torch.maximum(gains.abs(), gains.to(torch.bfloat16).float().abs()).double()
    gplanes = plane_view(conservative_gain, layers, heads, width)
    oplanes = plane_view(old, layers, heads, width)
    chosen, bounds, counts = most_axes(gplanes, oplanes, block_cap)
    selected = axis_view(chosen, layers, size)
    added = (selected & ~old).sum((0, 2)).tolist()
    whole = torch.ones_like(oplanes)
    whole_eligible = plane_bound(gplanes, oplanes, whole) <= block_cap
    full_plane_ceiling = int((~oplanes & whole_eligible[..., None, None]).sum())
    if sum(added) != int(counts.sum()) or not all(added):
        raise ValueError("Unexpected static axis budget")
    print("STATIC", added, "full-plane ceiling", full_plane_ceiling, "direct bound", float(bounds.max())*size/math.sqrt(width), flush=True)
    torch.set_float32_matmul_precision("highest")
    fits, costs = [], []
    for i, layer in enumerate(names):
        for side, (role, prefix) in enumerate(zip(roles, layer, strict=True)):
            key = prefix + "_proj.weight"
            full = state[key].to(args.device).float()
            previous = full[old[i, side].to(args.device)]
            remove = selected[i, side].to(args.device)
            removed = full[remove]
            fixed_sketch = student[key][-16:-1].to(args.device).float()
            old_tail = float(covariance_tails(previous, fixed_sketch)[-1])
            total_trace = float(full.square().sum())
            rank_cap = min(plan["repair_max_rows_per_projection"], int(remove.sum()) - 1)
            with torch.random.fork_rng(devices=[full.device.index]):
                torch.manual_seed(plan["seed"] + i)
                _, singular, right = torch.pca_lowrank(removed, q=min(rank_cap + 7, *removed.shape), center=False, niter=3)
            sketch = singular[:rank_cap-1, None] * right[:, :rank_cap-1].T
            tails = covariance_tails(removed, sketch).cpu()
            denominator = max(old_tail, plan["repair_relative_tail_floor_of_full_trace"] * total_trace)
            costs.append((tails / denominator).tolist())
            fits.append((i, side, role, prefix, sketch.cpu(), removed.square().sum(0).cpu(), tails,
                         old_tail, total_trace, denominator))
            del full, previous, removed, sketch, fixed_sketch, right
    ranks = choose_ranks(costs, plan["repair_total_rows"])
    diagnostics = []
    for rank, fit in zip(ranks, fits, strict=True):
        i, side, role, prefix, sketch, row_energy, tails, old_tail, trace, scale = fit
        remove = selected[i, side]
        keep = (~remove).nonzero().flatten()
        coeff = sketch[:rank-1]
        compensation = (row_energy - coeff.square().sum(0)).clamp_min(0).sqrt()[None]
        key, norm = prefix + "_proj.weight", prefix + "_norm.weight"
        student[key] = torch.cat((state[key][keep], coeff.to(state[key].dtype), compensation.to(state[key].dtype)))
        student[norm] = state[norm].masked_fill(remove, 0)
        meta[PROJECTION_CONFIGS[role]][i] = {"keep": keep.tolist(), "rank": rank, "diagonal": True}
        diagnostics.append({"layer": i+1, "projection": role, "rank": rank, "additional_rows": int((remove & ~old[i, side]).sum()),
                            "base_tail_over_trace": old_tail / trace, "fixed_rank16_tail_over_trace": float(tails[15]) / trace,
                            "chosen_tail_over_trace": float(tails[rank-1]) / trace, "chosen_tail_over_base_or_floor": float(tails[rank-1]) / scale})
    parameters = sum(w.numel() for w in student.values())
    if parameters != plan["base_parameters"] - (sum(added) + plan["repair_total_rows"] - sum(ranks)) * size:
        raise ValueError("Unexpected physical parameter count")
    content = write_student(student, meta, teacher, output)
    dump(output / "mapping.json", {"mode": "bounded_axes_with_adaptive_rms", "teacher": str(teacher), "base": str(base),
         "parameters": parameters, "original_parameters": plan["teacher_parameters"], "model_sha256": content,
         "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0, "added_query_rows": added[0],
         "added_key_rows": added[1], "additional_planes": int((counts > 0).sum()), "full_plane_row_ceiling": full_plane_ceiling,
         "analytic_direct_logit_cap": cap, "actual_certified_bound": float(bounds.max()) * size / math.sqrt(width),
         "repair_total_rows": sum(ranks), "layers": diagnostics, "plan_sha256": sha256(args.plan),
         "exporter_sha256": sha256(__file__), "seconds": time.monotonic() - start})
    print("EXPORTED", parameters, content, "ranks", min(ranks), max(ranks), sum(ranks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo2_bounded_axes/plan.json"))
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args())
