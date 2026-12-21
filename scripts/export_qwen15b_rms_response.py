"""Export the single already-audited all-tail weight-only RMS response solution."""

import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from audit_qwen15b_weight_only_rms_response import INPUT_TRUST, PREVIOUS, REPORT, read
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import ASSETS, FILES

from drydistill.eval_data import sha256
from drydistill.eval_run import save


WORK = Path("/tmp/dry_disutil_20261218/qwen15b_weight_only_rms_response")
ARM = "rank128_rms_weight_only_response"
BASE = "rank128_joint_tail_posterior"


@torch.inference_mode()
def export():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    lock, static = read(REPORT / "plan.json"), read(REPORT / "summary.json")
    anchor, anchor_plan = read(PREVIOUS / "construction.json"), read(PREVIOUS / "plan.json")
    if (static["plan_sha256"] != sha256(REPORT / "plan.json") or lock["parent_sha256"] != sha256(PREVIOUS / "construction.json")
            or lock["input_trust_relative_l2"] != INPUT_TRUST or not lock["no_corpus_no_scores"]):
        raise ValueError("The audited mathematical construction changed")
    base = Path(anchor["path"])
    teacher = Path(anchor_plan["teacher"]) / "model.safetensors"
    check_files(base, anchor["files"])
    if sha256(teacher) != lock["teacher_checkpoint_sha256"]:
        raise ValueError("The original exact teacher changed")
    factors = load_file(base / "vocabulary.safetensors")
    old = factors["coefficients"]
    c, b = old.float(), factors["basis"].float()
    mapping = read(base / "mapping.json")
    aliases = torch.tensor(mapping["tail_to_prototype"])
    cutoff = mapping["physical_size"]
    ids = (aliases >= cutoff).nonzero()[:, 0]
    representative = torch.full((len(c),), len(aliases), dtype=torch.long)
    representative.scatter_reduce_(0, aliases[ids] - cutoff, ids, reduce="amin")
    with safe_open(teacher, framework="pt") as dense, safe_open(base / "model.safetensors", framework="pt") as body:
        gamma = dense.get_tensor("model.norm.weight").float()
        if not gamma.equal(body.get_tensor("model.norm.weight").float()):
            raise ValueError("Different final RMS normalization")
        target = dense.get_tensor("model.embed_tokens.weight").index_select(0, representative).float()
        count = sum(__import__("math").prod(body.get_slice(k).get_shape()) for k in body.keys())
    gamma2 = gamma.square()
    old_rows = c @ b
    norm = old_rows.norm(dim=-1).clamp_min(1e-20)
    gram = (b * gamma2) @ b.T
    chol = torch.linalg.cholesky((gram + gram.T) * .5)
    first = torch.cholesky_solve(((target * gamma2) @ b.T).T, chol).T
    self_direction = target * gamma2 / (target * gamma).norm(dim=-1).clamp_min(1e-20)[:, None]
    projection = self_direction @ b.T
    inverse_projection = torch.cholesky_solve(projection.T, chol).T
    adjustment = ((target - first @ b) * self_direction).sum(-1) / (1 + (projection * inverse_projection).sum(-1))
    motion = first + adjustment[:, None] * inverse_projection - c
    scale = (INPUT_TRUST * norm / (motion @ b).norm(dim=-1).clamp_min(1e-20)).clamp_max(1)
    proposed = (c + scale[:, None] * motion).to(torch.bfloat16)
    proposed_rows = proposed.float() @ b
    before, after = target - old_rows, target - proposed_rows
    trusted = ((after * gamma).norm(dim=-1) <= (before * gamma).norm(dim=-1)) & (
        (after * self_direction).sum(-1).abs() <= (before * self_direction).sum(-1).abs())
    trusted &= (proposed_rows - old_rows).norm(dim=-1) / norm <= INPUT_TRUST
    update = torch.where(trusted[:, None], proposed, old).contiguous()
    changed = int((update != old).any(-1).sum())
    actual = count + update.numel() + b.numel()
    if (changed != static["accepted_bfloat16_changed_rows"] or actual != static["physical_parameter_count"]
            or actual != anchor["parameters"] or b.size(0) != 128):
        raise ValueError("Export does not reproduce the static BF16 coverage and exact physical budget")
    path = WORK / ARM
    path.mkdir(parents=True, exist_ok=True)
    for name in (*ASSETS, "config.json"):
        shutil.copyfile(base / name, path / name)
    install_link(path / "model.safetensors", base / "model.safetensors")
    save_file({"basis": factors["basis"], "coefficients": update}, path / "vocabulary.safetensors", metadata={"format": "pt"})
    save(path / "mapping.json", {**mapping, "weight_only_rms_response_plan_sha256": static["plan_sha256"]})
    fingerprints = {name: sha256(path / name) for name in (*FILES, "vocabulary.safetensors")}
    assert fingerprints["model.safetensors"] == anchor["files"]["model.safetensors"]
    assert fingerprints["tokenizer.json"] == anchor["files"]["tokenizer.json"]
    stored = load_file(path / "vocabulary.safetensors")
    assert stored["basis"].view(torch.int16).equal(factors["basis"].view(torch.int16))
    assert stored["coefficients"].view(torch.int16).equal(update.view(torch.int16))
    record = {"path": str(path), "files": fingerprints, "exact_parameters": actual, "updated_physical_tail_rows": changed,
              "physical_rank": 128, "all_original_basis_bitwise": True, "all_original_exact_rows_and_FFN_bitwise": True,
              "source_anchor": anchor, "audit_plan_sha256": sha256(REPORT / "plan.json"),
              "audit_summary_sha256": sha256(REPORT / "summary.json"), "export_script_sha256": sha256(__file__)}
    save(REPORT / "construction.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    export()
