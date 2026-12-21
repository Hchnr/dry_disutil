"""Describe output-tail geometry without opening any text or model activations."""

from contextlib import ExitStack

import torch
from safetensors import safe_open
from safetensors.torch import load_file

import olmo32b_rank256_risk as trial


def quantiles(values):
    return dict(zip(("p05", "median", "p95"), values.quantile(values.new_tensor((.05, .50, .95))).tolist(), strict=True))


@torch.inference_mode()
def run():
    index = trial.base.read(trial.PARENT / trial.first.INDEX)["weight_map"]
    teacher = trial.previous.body.SOURCE
    teacher_index = trial.base.read(teacher / trial.first.INDEX)["weight_map"]
    key = "lm_head.weight"
    layout = load_file(trial.PARENT / trial.first.LAYOUT)["output_logical_rows"].long()
    manifest = trial.base.read(trial.PARENT / trial.MANIFEST)
    count = manifest["vocab_size"]
    logical = layout[:count].argsort()
    parents = layout[count:].reshape(-1, 4)
    role_paths = {"rank528": trial.PARENT}
    role_paths.update({role: trial.OUT / role for role in trial.ROLES if (trial.OUT / role).exists()})
    with ExitStack() as files:
        dense = files.enter_context(safe_open(teacher / teacher_index[key], framework="pt", device="cpu")).get_tensor(key)
        heads = {role: files.enter_context(safe_open(path / index[key], framework="pt", device="cpu"))
                 for role, path in role_paths.items()}
        parent = heads["rank528"]
        exact = parent.get_tensor(key)
        gains = parent.get_tensor("lm_head.anchor_gains")
        factors = {role: (head.get_tensor("lm_head.coefficients"), head.get_tensor("lm_head.basis").float())
                   for role, head in heads.items()}
        tail = dense[logical[-trial.TAIL:]].float()
        exact_norm = exact.float().norm(dim=1)
        tail_norm = tail.norm(dim=1)
        anchor_error_sq = []
        ratios = {role: [] for role in heads}
        errors = {role: [] for role in heads}
        for start in range(0, trial.TAIL, 256):
            window = slice(start, start + 256)
            anchor = (exact[parents[window]].float() * gains[window].float().unsqueeze(-1)).sum(1)
            residual = tail[window] - anchor
            anchor_error_sq.append(residual.square().sum(1))
            for role, (coefficients, basis) in factors.items():
                approximation = coefficients[window].float() @ basis
                error_sq = (residual - approximation).square().sum(1)
                errors[role].append(error_sq)
                ratios[role].append((error_sq / residual.square().sum(1)).sqrt())
        anchor_error_sq = torch.cat(anchor_error_sq)
        sample = tail.abs()
        stats = {
            "logical_ids": count,
            "exact_rows": len(exact),
            "tail_rows": len(tail),
            "teacher_row_l2": {"exact": quantiles(exact_norm), "tail": quantiles(tail_norm)},
            "fraction_of_tail_rows_larger_than_exact_median_l2": float((tail_norm > exact_norm.median()).float().mean()),
            "tail_global_coordinate_abs_mean": float(sample.mean()),
            "tail_global_coordinate_rms": float(tail.square().mean().sqrt()),
            "tail_global_coordinate_excess_kurtosis": float(tail.square().square().mean() / tail.square().mean().square() - 3),
            "anchor_residual_l2_divided_by_true_tail_l2": quantiles(anchor_error_sq.sqrt() / tail_norm),
            "raw_euclidean_residual": {role: {"total_sse_fraction_of_anchored_residual":
                                             float(torch.cat(errors[role]).sum() / anchor_error_sq.sum()),
                                             "per_row_error_over_anchored_residual": quantiles(torch.cat(ratios[role]))}
                                       for role in heads},
        }
    trial.shared.save(trial.REPORT / "weight_geometry.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
