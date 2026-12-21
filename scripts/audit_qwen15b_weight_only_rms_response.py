"""Test an all-row, teacher-weight-only Qwen readout bound without natural evaluation IDs."""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from drydistill.eval_data import sha256
from drydistill.eval_run import save


PREVIOUS = Path("reports/query_compact/qwen15b_joint_tail_posterior")
REPORT = PREVIOUS.parent / "qwen15b_weight_only_rms_response"
INPUT_TRUST = .08


def read(path):
    import json
    return json.loads(path.read_text())


def quantiles(x):
    columns = ("min", "p10", "p25", "p50", "p75", "p90", "p99", "max")
    return dict(zip(columns, torch.quantile(x, x.new_tensor((0, .1, .25, .5, .75, .9, .99, 1))).tolist(), strict=True))


@torch.inference_mode()
def audit():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    parent = read(PREVIOUS / "construction.json")
    old_plan = read(PREVIOUS / "plan.json")
    checkpoint = Path(parent["path"])
    teacher = Path(old_plan["teacher"]) / "model.safetensors"
    weights_ref = parent["files"]["vocabulary.safetensors"]
    if sha256(checkpoint / "vocabulary.safetensors") != weights_ref:
        raise ValueError("The exact frozen compact basis/coefficients changed")
    plan = {"parent_sha256": sha256(PREVIOUS / "construction.json"), "input_bfloat16_basis_sha256": weights_ref,
            "teacher_checkpoint_sha256": old_plan["teacher_files"]["model.safetensors"], "physical_parameters": parent["parameters"],
            "source_code_sha256": sha256(__file__), "teacher_and_student_keep_original_final_RMSNorm": True,
            "no_corpus_no_scores": True, "input_trust_relative_l2": INPUT_TRUST,
            "objective": "The final pre-logit state is Gamma u, where norm(u) <= sqrt(hidden). For teacher row E_i and old "
                         "compact C_i B, sqrt(hidden)*norm((E_i-C_i B) Gamma) is an all-directions real-arithmetic "
                         "logit error bound on this final-state ellipsoid. Add the squared response error along the teacher "
                         "self-maximizing normalized state v_i=Gamma^2 E_i / norm(Gamma E_i), scaled by the same sqrt(hidden). "
                         "Solve the Gamma-weighted projection plus this one rank-one term analytically for every tail row, "
                         "retaining all 128 basis directions. Move toward that one solution with at most 8% relative input "
                         "reconstruction Euclidean norm; round BF16 and keep a row only if both objective components do not "
                         "increase and the input limit remains satisfied. No row chosen using text, IDs from tests, or frequency."}
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("RMS response audit changed after freeze")
    if not lock.exists():
        save(lock, plan)
    if sha256(teacher) != plan["teacher_checkpoint_sha256"]:
        raise ValueError("Teacher weight file no longer matches the pinned source")
    factors = load_file(checkpoint / "vocabulary.safetensors")
    old = factors["coefficients"]
    c, b = old.float(), factors["basis"].float()
    mapping = read(checkpoint / "mapping.json")
    all_rows = torch.tensor(mapping["tail_to_prototype"])
    boundary = mapping["physical_size"]
    logical = (all_rows >= boundary).nonzero()[:, 0]
    representatives = torch.full((len(c),), len(all_rows), dtype=torch.long)
    representatives.scatter_reduce_(0, all_rows[logical] - boundary, logical, reduce="amin")
    with safe_open(teacher, framework="pt") as dense, safe_open(checkpoint / "model.safetensors", framework="pt") as compact:
        gamma = dense.get_tensor("model.norm.weight").float()
        if not gamma.equal(compact.get_tensor("model.norm.weight").float()):
            raise ValueError("The original teacher and fixed student final RMSNorm differ")
        exact = dense.get_tensor("model.embed_tokens.weight").index_select(0, representatives).float()
    dimension, gamma2 = b.size(1), gamma.square()
    if b.size(0) != 128 or int(torch.linalg.matrix_rank(b)) != 128 or len(c) != 25170:
        raise ValueError("Unexpected frozen physical tail geometry")
    old_rows = c @ b
    norms = old_rows.norm(dim=-1).clamp_min(1e-20)
    gw = (b * gamma2) @ b.T
    gw = (gw + gw.T) * .5
    chol = torch.linalg.cholesky(gw)
    first = torch.cholesky_solve(((exact * gamma2) @ b.T).T, chol).T
    self_direction = exact * gamma2 / (exact * gamma).norm(dim=-1).clamp_min(1e-20)[:, None]
    projection = self_direction @ b.T
    inverse_projected = torch.cholesky_solve(projection.T, chol).T
    start = ((exact - first @ b) * self_direction).sum(-1)
    new = first + (start / (1 + (projection * inverse_projected).sum(-1)))[:, None] * inverse_projected
    movement = new - c
    proposal_size = (movement @ b).norm(dim=-1).clamp_min(1e-20)
    percent = (INPUT_TRUST * norms / proposal_size).clamp_max(1)
    proposed_storage = (c + percent[:, None] * movement).to(torch.bfloat16)
    def error(c_rows):
        residual = exact - c_rows
        bound = (residual * gamma).norm(dim=-1) * math.sqrt(dimension)
        own = (residual * self_direction).sum(-1).abs() * math.sqrt(dimension)
        return bound, own
    before, before_own = error(old_rows)
    proposal_rows = proposed_storage.float() @ b
    after, after_own = error(proposal_rows)
    relative_move = (proposal_rows - old_rows).norm(dim=-1) / norms
    both = (after <= before) & (after_own <= before_own) & (relative_move <= INPUT_TRUST)
    result = torch.where(both[:, None], proposed_storage, old)
    verified, verified_own = error(result.float() @ b)
    fallback, _ = error(first @ b)
    if not ((verified <= before + 2e-6) & (verified_own <= before_own + 2e-6)).all():
        raise ValueError("A BF16 accepted row exceeded a certified analytic component")
    changed = (result != old).any(dim=-1)
    summary = {"plan_sha256": sha256(lock), "tail_rows": len(c), "all_original_basis_directions": b.size(0),
               "physical_parameter_count": plan["physical_parameters"], "max_row_movement_audited_bfloat16": float(relative_move[both].max()),
               "prequantization_movement_capped_rows": int((percent < 1).sum()),
               "accepted_bfloat16_changed_rows": int(changed.sum()), "RMS_gamma_abs_quantiles": quantiles(gamma.abs()),
               "old_uniform_ellipsoid_bound_nats": quantiles(before), "confirmed_uniform_ellipsoid_bound_nats": quantiles(verified),
               "old_self_maximizing_response_error_nats": quantiles(before_own),
               "confirmed_self_maximizing_response_error_nats": quantiles(verified_own),
               "changed_rows_uniform_bound_reduction_nats_quantiles": quantiles((before-verified)[changed]),
               "changed_rows_self_response_error_reduction_nats_quantiles": quantiles((before_own-verified_own)[changed]),
               "all_rows_mean_squared_ellipsoid_bound_ratio": float(verified.square().mean() / before.square().mean()),
               "all_rows_mean_squared_self_response_ratio": float(verified_own.square().mean() / before_own.square().mean()),
               "unrestricted_RMS_projection_mean_squared_ellipsoid_oracle_ratio": float(fallback.square().mean() / before.square().mean()),
               "strict_execution_scope": "Reconstructed real weights from BF16 stored factors; distinct rounding at native two-matmul output is not bounded here.",
               "exported_model": False}
    save(REPORT / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    audit()
