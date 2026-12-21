"""One zero-new-data Qwen rank-96 physical export nested in the qualified rank-128 model."""

import argparse
import gc
import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from audit_qwen15b_six_term_tail_residual import script
from audit_qwen15b_weight_parent_tail_residual import REPORT as ANCHOR, inverse, unit_rows
from prepare_qwen15b_weight_parent_runtime import RECEIPT as OLD_STATE_RECEIPT, STATE as OLD_STATE
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, model_for, read

from drydistill import qwen_weight_parent_tail_residual as runtime
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_eight_term_tail_residual import clear_columns, encode_eight, encoded_columns
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput, PARENT, parent_rows
from drydistill.qwen_packed_tail_residual import AMPLITUDE_DIVISOR, dictionary
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat
from drydistill.qwen_vocab_subspace import SubspaceInput


REPORT = ANCHOR.parent / "qwen15b_rank96_weight_parent"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_rank96_weight_parent")
ARM = "rank96_weight_parent_tail_residual"
RANK = 96
NATIVE = WORK / "runtime_head.safetensors"


def freeze():
    anchor = read(ANCHOR / "construction.json")
    teacher = read(ANCHOR / "plan.json")["teacher"]
    if not read(ANCHOR / "strict_prior_natural/decision.json")["strict_all_ten_pass"]:
        raise ValueError("The exact physical source must retain its earlier strict qualification")
    sources = (Path(__file__), ANCHOR / "construction.json", ANCHOR / "plan.json", ANCHOR / "strict_prior_natural/decision.json",
               OLD_STATE_RECEIPT, Path("src/drydistill/qwen_weight_parent_tail_residual.py"),
               Path("src/drydistill/qwen_packed_tail_residual.py"), Path("src/drydistill/qwen_eight_term_tail_residual.py"))
    path = Path(anchor["path"])
    mapping = read(path / "mapping.json")
    delta = (mapping["subspace_rank"] - RANK) * (mapping["subspace_rows"] + 1536)
    return {"anchor": anchor, "teacher": teacher, "source_sha256": {str(p): sha256(p) for p in sources},
            "new_training_tokens": 0, "fixed_rank": RANK, "parameters": anchor["parameters"] - delta, "additional_parameters_removed": delta,
            "method": "Keep every FFN/body tensor, exact vocabulary row and logical ID. Whiten old BF16 decoded C B, take its top-96 "
                      "right subspace and refit the old input matrix into the rounded basis. Clear the usual 64 two-bit carriers. Fit "
                      "eight existing 256-axis dictionary terms from exact teacher row residuals, retain all previously activated "
                      "lexical parent IDs with newly fitted coefficients, and use the same four same-script weight neighbors to replace "
                      "term eight only for a smaller row residual. No held-out row identities, source text or gradient computation.",
            "preservation": "Do not count carrier byte packing or runtime cache as physical parameter reduction. Keep all logical outputs and "
                            "new shared input/output factors. Compare the previous bank identities diagnostically after construction.",
            "scale_reduction_backend": "Identical F32 quadratic form and square-root formula, using NumPy F32 row reductions after the "
                                       "ordinary host PyTorch reduction repeatedly segfaulted. Verify exact coefficient input at initialization."}


def project(old_c, base):
    b = base.float()
    l = torch.linalg.cholesky(b @ b.T)
    white = torch.linalg.solve_triangular(l, b, upper=False)
    coords = old_c.float() @ l
    values, vectors = torch.linalg.eigh(coords.T @ coords)
    new_b = (vectors[:, -RANK:].flip(1).T @ white).contiguous().to(torch.bfloat16)
    fp = new_b.float()
    coeff = torch.linalg.solve(fp @ fp.T, (old_c.float() @ (b @ fp.T)).T).T.contiguous().to(torch.bfloat16)
    columns = encoded_columns(coeff, new_b)
    captured = float(values[-RANK:].sum() / values.sum())
    return new_b, clear_columns(coeff, columns), columns, captured


def scaler(coefficients, basis):
    c, b = coefficients.float(), basis.float()
    gram = b @ b.T
    product = c @ gram
    summed = (product * c).numpy().sum(axis=1, dtype=np.float32)
    scale = np.sqrt(np.maximum(summed, np.float32(1e-20))) / np.float32(AMPLITUDE_DIVISOR)
    return torch.from_numpy(scale)


@torch.inference_mode()
def construct(plan):
    prior = Path(plan["anchor"]["path"])
    teacher = Path(plan["teacher"]["path"])
    check_files(prior, plan["anchor"]["files"])
    check_files(teacher, plan["teacher"]["files"])
    if sha256(OLD_STATE) != read(OLD_STATE_RECEIPT)["state_sha256"]:
        raise ValueError("Prior actual decoded head receipt diverged")
    mapping = read(prior / "mapping.json")
    logical = torch.tensor(mapping["tail_to_prototype"], dtype=torch.long)
    count = mapping["physical_size"]
    tokenizer = Tokenizer.from_file(str(prior / "tokenizer.json"))
    arrays = load_file(prior / "vocabulary.safetensors")
    old_c, old_indices, old_amps, old_weight_parents = runtime.decode_weight_parent(arrays["coefficients"], arrays["basis"])
    lexical_mask = (old_amps[:, -1] == PARENT) & ~old_weight_parents
    new_b, c, carriers, captured = project(old_c, arrays["basis"])
    scale = scaler(c, new_b)
    indices_in_teacher = inverse(logical, count, len(c))
    persisted = load_file(OLD_STATE)
    if not persisted["coefficients"].view(torch.int16).equal(old_c.view(torch.int16)):
        raise ValueError("Prior staged factors are from a different source")
    exact = load_embedding(prior)
    with safe_open(teacher / "model.safetensors", framework="pt") as f:
        true = f.get_tensor(EMBED).index_select(0, indices_in_teacher).float()
    axes = dictionary(exact, new_b).to(torch.bfloat16)
    bank = runtime.weight_parent_rows(tokenizer, logical.tolist(), exact, new_b, c, ~lexical_mask)
    lex = parent_rows(tokenizer, logical.tolist(), count, len(c))
    q = axes.float()
    old_inputs = old_c.float() @ arrays["basis"].float()
    new_inputs = c.float() @ new_b.float()
    original_residual = true - old_inputs
    all_directions = torch.cat((persisted["directions"], exact), dim=0)
    for slot in range(8):
        original_residual -= all_directions[persisted["indices"][:, slot]].float() * persisted["correction"][:, slot, None]
    base_error = original_residual.square().sum(-1)
    del original_residual, all_directions
    residual = true - new_inputs
    projection = residual @ q.T
    idx = projection.abs().argsort(dim=1, descending=True, stable=True)[:, :8].contiguous()
    amp = (projection.gather(1, idx) / scale[:, None]).round().clamp(-127, 127).int()
    for j in range(7):
        residual -= q[idx[:, j]] * (scale * amp[:, j])[:, None]
    base_axis = q[idx[:, -1]] * (amp[:, -1] * scale)[:, None]
    errors = (residual - base_axis).square().sum(-1)
    lexical_slot = old_indices[lexical_mask, -1].bitwise_right_shift(6)
    lexical_parent = lex[lexical_mask, lexical_slot]
    if (lexical_parent < 0).any() or not lexical_parent.equal(persisted["indices"][lexical_mask, -1] - len(axes)):
        raise ValueError("The physical original lexical row identities changed")
    lex_unit = unit_rows(exact, lexical_parent)
    lexical_residual = residual[lexical_mask]
    lexical_step = 8 * scale[lexical_mask]
    lex_scalar = ((lexical_residual * lex_unit).sum(-1) / lexical_step).round().clamp(-31, 31).long()
    errors[lexical_mask] = (lexical_residual - lex_unit * (lex_scalar * lexical_step)[:, None]).square().sum(-1)
    idx[lexical_mask, -1] = (lexical_slot << 6) + lex_scalar + 32
    amp[lexical_mask, -1] = PARENT
    activated = torch.zeros_like(lexical_mask)
    desired = torch.zeros(len(c), dtype=torch.long)
    for slot in range(4):
        eligible = ~lexical_mask & (bank[:, slot] >= 0)
        directions = unit_rows(exact, bank[eligible, slot])
        e = residual[eligible]
        step = scale[eligible] * 8
        scalar = ((e * directions).sum(-1) / step).round().clamp(-31, 31).long()
        score = (e - directions * (scalar * step)[:, None]).square().sum(-1)
        improve = score < errors[eligible]
        indices = eligible.nonzero()[:, 0][improve]
        errors[indices] = score[improve]
        desired[indices] = (slot << 6) + scalar[improve] + 32
        activated[indices] = True
    packed0 = encode_eight(c, carriers, idx, amp)
    packed = runtime.encode_weight_parent(packed0, new_b, activated, desired)
    decoded, recovered, scalars, weight_mask = runtime.decode_weight_parent(packed, new_b)
    if not (decoded.view(torch.int16).equal(c.view(torch.int16)) and recovered[:, :7].equal(idx[:, :7])
            and scalars[:, :7].equal(amp[:, :7]) and weight_mask.equal(activated)
            and recovered[lexical_mask].equal(idx[lexical_mask])):
        raise ValueError("Rank-96 state failed exact input and dictionary-carrier decoding")
    weight_parent = bank[activated, recovered[activated, -1].bitwise_right_shift(6)]
    frame = torch.full((len(c),), -1, dtype=torch.long)
    frame[activated] = weight_parent
    same = old_weight_parents & activated & (frame == persisted["indices"][:, -1] - len(axes))
    names = [script(tokenizer.decode([int(i)], skip_special_tokens=False)) for i in indices_in_teacher]
    input_delta = (new_inputs - old_inputs).square().sum(-1)
    input_den = old_inputs.square().sum(-1)
    reference = true.square().sum(-1)
    by_script = {}
    for name in ("all", *sorted(set(names))):
        g = torch.tensor([name == "all" or label == name for label in names])
        squared_old, squared_new, norm = (float(x[g].sum()) for x in (base_error, errors, reference))
        by_script[name] = {"rows": int(g.sum()), "old_weight_parents": int((g & old_weight_parents).sum()),
                           "new_weight_parents": int((g & activated).sum()), "same_weight_parent": int((g & same).sum()),
                           "lexical_parents_preserved": int((g & lexical_mask).sum()),
                           "input_relative_rms_pct": 100 * math.sqrt(float(input_delta[g].sum() / input_den[g].sum())),
                           "output_rms_old_pct": 100 * math.sqrt(squared_old / norm),
                           "output_rms_new_pct": 100 * math.sqrt(squared_new / norm)}
    candidate = WORK / ARM
    candidate.mkdir(exist_ok=True)
    for k in (*ASSETS, "config.json"):
        shutil.copyfile(prior / k, candidate / k)
    install_link(candidate / "model.safetensors", prior / "model.safetensors")
    save_file({"basis": new_b, "coefficients": packed}, candidate / "vocabulary.safetensors", metadata={"format": "pt"})
    save(candidate / "mapping.json", {**mapping, "subspace_rank": RANK, "eight_term_export_plan_sha256": sha256(REPORT / "plan.json")})
    dictionary_sha = fingerprint_bfloat(axes)
    bank_sha = runtime.bank_fingerprint(bank)
    save_file({"scale": scale}, WORK / "early_scale.safetensors")
    proof = {"rank": RANK, "retained_rank128_shared_weight_energy_pct": captured * 100, "groups": by_script,
             "dictionary_sha256": dictionary_sha, "bank_sha256": bank_sha, "scale_file_sha256": sha256(WORK / "early_scale.safetensors"),
             "factor_file_sha256": sha256(candidate / "vocabulary.safetensors"), "old_state_sha256": sha256(OLD_STATE),
             "candidate": str(candidate), "plan_sha256": sha256(REPORT / "plan.json")}
    save(REPORT / "static_rank_transfer.json", proof)
    print("Physical rank96 factors written", proof, flush=True)


def load_embedding(path):
    with safe_open(path / "model.safetensors", framework="pt") as f:
        return f.get_tensor(EMBED)


@torch.inference_mode()
def stage_native():
    plan = read(REPORT / "plan.json")
    static = read(REPORT / "static_rank_transfer.json")
    out = Path(static["candidate"])
    scale_path = WORK / "early_scale.safetensors"
    if (static["factor_file_sha256"] != sha256(out / "vocabulary.safetensors")
            or static["scale_file_sha256"] != sha256(scale_path) or static["plan_sha256"] != sha256(REPORT / "plan.json")):
        raise ValueError("Static rank96 factors or exact scale changed before native staging")
    factors = load_file(out / "vocabulary.safetensors")
    decoded, *_ = runtime.decode_weight_parent(factors["coefficients"], factors["basis"])
    scale = load_file(scale_path)["scale"]

    def scaled(c, basis):
        if not c.view(torch.int16).equal(decoded.view(torch.int16)) or not basis.view(torch.int16).equal(factors["basis"].view(torch.int16)):
            raise ValueError("The ordinary native loader passed different rank96 factor bytes")
        return scale

    device = "cuda:7"
    raw = model_for(SimpleNamespace(work=WORK, device=device), ARM)
    tokenizer = Tokenizer.from_file(str(out / "tokenizer.json"))
    with patch.object(runtime, "coefficient_scale", scaled):
        model = runtime.restore_weight_parent_tail(raw, tokenizer, static["dictionary_sha256"], static["bank_sha256"])
    head, embed = model.lm_head, model.get_input_embeddings()
    params = sum(p.numel() for p in model.parameters())
    out_logits = model(input_ids=torch.tensor([[101, 102, 103, 104]], device=device), use_cache=True, logits_to_keep=1).logits
    if (params != plan["parameters"] or head.basis.size(0) != RANK or head.coefficients.size(1) != RANK
            or out_logits.shape != (1, 1, 151936) or out_logits.dtype != torch.bfloat16 or not out_logits.isfinite().all()
            or head.coefficients is not embed.coefficients or head.basis is not embed.basis):
        raise ValueError("The native binary did not reproduce the frozen rank96 BF16 shape and full logical outputs")
    state = {key: getattr(head, key).detach().cpu().contiguous() for key in ("coefficients", "directions", "indices", "correction")}
    save_file(state, NATIVE)
    receipt = {"path": str(out), "parameters": params, "physical_rank": RANK, "original_shared_logical_logits": out_logits.size(-1),
               "files": {k: sha256(out / k) for k in (*FILES, "vocabulary.safetensors")},
               "persistent_factor_size_bytes": (out / "vocabulary.safetensors").stat().st_size,
               "native_runtime_head_base_sha256": sha256(NATIVE), "bank_sha256": static["bank_sha256"],
               "dictionary_sha256": static["dictionary_sha256"], "static_rank_transfer_sha256": sha256(REPORT / "static_rank_transfer.json")}
    save(REPORT / "construction.json", receipt)
    print("Actual native rank96 checkpoint", receipt, flush=True)


@torch.inference_mode()
def load_native(device):
    receipt = read(REPORT / "construction.json")
    if sha256(NATIVE) != receipt["native_runtime_head_base_sha256"]:
        raise ValueError("Scoring staging is from a different rank96 artifact")
    model = model_for(SimpleNamespace(work=WORK, device=device), ARM)
    state = load_file(NATIVE, device=device)
    a, b = model.get_input_embeddings(), model.lm_head
    coeff = torch.nn.Parameter(state["coefficients"], requires_grad=False)
    model.set_input_embeddings(SubspaceInput(a.weight, a.basis, coeff, a.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(b.weight, b.basis, coeff, b.logical_rows, state["directions"],
                                                    state["indices"], state["correction"]))
    if sum(x.numel() for x in model.parameters()) != receipt["parameters"]:
        raise ValueError("The staged real rank96 checkpoint has the wrong physical count")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "stage"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan = freeze()
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Rank96 construction plan changed")
    if not lock.exists():
        save(lock, plan)
    if args.action == "construct":
        construct(plan)
    if args.action == "stage":
        gc.collect()
        stage_native()
