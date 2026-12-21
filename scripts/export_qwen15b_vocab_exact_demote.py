"""Physically demote a fixed set of easy exact rows while preserving every old tail row."""

import argparse
import gc
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

import score_qwen15b_ffn_input_complement as anchor
from prepare_qwen15b_weight_parent_runtime import RECEIPT, SCALE, STATE
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_eight_term_tail_residual import clear_columns, encode_eight, encoded_columns
from drydistill.qwen_input_complement import attach_input_complement
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput
from drydistill.qwen_vocab_subspace import SubspaceInput
from drydistill.qwen_weight_parent_tail_residual import decode_weight_parent

REPORT = anchor.REPORT.with_name("qwen15b_vocab_exact_demote")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_vocab_exact_demote")
ARM = "rank128_exact_demote1024"
DEVICE = "cuda:1"
WIDTH, RANK, DICT, MOVED, CUTOFF = 1536, 128, 256, 1024, 8192
SAVED = MOVED * (WIDTH - RANK) - DICT * WIDTH
NATIVE = WORK / "reconstructed_tail_state.safetensors"


def freeze():
    old = read(anchor.REPORT / "plan.json")
    model = read(anchor.REPORT / "construction.json")
    proof = read(anchor.REPORT / "qualification_receipt.json")
    if model["parameters"] != proof["parameters"] or proof["qualification"] != "pass":
        raise ValueError("The donor must be the quality-verified input-complement model")
    refs = (Path(__file__), anchor.REPORT / "plan.json", anchor.REPORT / "construction.json",
            anchor.REPORT / "qualification_receipt.json", RECEIPT, Path("src/drydistill/qwen_input_complement.py"),
            Path("src/drydistill/qwen_weight_parent_tail_residual.py"),
            Path("src/drydistill/qwen_eight_term_tail_residual.py"))
    return {"anchor": old["anchor"], "qualified_anchor": model, "teacher": old["teacher"],
            "teacher_parameters": old["teacher_parameters"], "parameters": model["parameters"] - SAVED,
            "additional_parameters_removed": old["additional_parameters_removed"] + SAVED,
            "incremental_parameters_saved": SAVED, "model_count_added_buffer_as_parameters": DICT * WIDTH,
            "extra_new_low_rows": MOVED, "five_training_sources_used": False, "new_calibration_tokens": 0,
            "source_sha256": {str(f): sha256(f) for f in refs},
            "candidate_rule": "Protect every old exact parent, all repeated logical aliases, IDs below 8192 and specials; "
                              "require the chosen exact token to round-trip via the same tokenizer. For every remaining "
                              "row, project original exact BF16 weight into the old 128 basis, apply existing carriers "
                              "and recover eight terms from the already-qualified 256 directions. Estimate both input "
                              "using the existing first-block metric complement and output teacher-row relative square "
                              "error. Move 1024 lowest maximum errors, stable physical ID ties. Freeze all 256 old "
                              "dictionary directions in the new file and charge them as physical BF16 parameters. "
                              "Keep exact decoding of all previous tail coefficients and gains, and remap old exact "
                              "parent identities with integer metadata. All main-trunk tensors, original logical IDs "
                              "and tokenizer are identical. No text, activation labels or held-out IDs enter construction.",
            "output_angles": "Top eight axes from absolute teacher residual inner product and original fixed signed "
                             "amplitude range. Use FP32 amplitudes and BF16 coefficient storage."}


def block_projection(state, b):
    gain = state["model.layers.0.input_layernorm.weight"].to(DEVICE).double()
    basis = b.double()
    t = basis.T.contiguous().clone()
    for k in ("q_proj", "k_proj", "v_proj"):
        weight = state[f"model.layers.0.self_attn.{k}.weight"].to(DEVICE).double() * gain
        t += (weight.T @ (weight @ basis.T)) * (WIDTH / (3 * weight.square().sum()))
    return torch.linalg.solve(basis @ t, t.T).T.float().contiguous()


def metric_row_scale(c, basis):
    b, coefficients = basis.double(), c.double()
    gram = b @ b.T
    return (((coefficients @ gram) * coefficients).sum(-1).clamp_min(1e-20).sqrt() / 256).float()


def approximate(w, basis, q, p):
    b = basis.float()
    coordinates = torch.linalg.solve(b @ b.T, (w @ b.T).T).T.bfloat16().contiguous()
    slots = encoded_columns(coordinates, basis)
    c = clear_columns(coordinates, slots)
    native = (c.float() @ b).bfloat16().float()
    residual = w - native
    projection = residual @ q.T
    indexes = projection.abs().argsort(descending=True, dim=-1, stable=True)[:, :8].contiguous()
    scale = metric_row_scale(c, basis)
    ampl = (projection.gather(1, indexes) / scale[:, None]).round().clamp(-127, 127).int()
    decoded = (q[indexes] * (ampl * scale[:, None])[:, :, None]).sum(1)
    orth = decoded - (decoded @ p) @ b
    cap = (.5 * native.norm(dim=1) / orth.norm(dim=1).clamp_min(1e-20)).clamp_max(1)
    emb = (native + orth * cap[:, None]).bfloat16().float()
    out = native + decoded
    norm = w.square().sum(1).clamp_min(1e-20)
    inp = (emb - w).square().sum(1) / norm
    ou = (out - w).square().sum(1) / norm
    return c, slots, indexes, ampl, inp, ou


@torch.inference_mode()
def select(state, basis, old, mapping, tokenizer):
    exact = state[EMBED]
    physical = exact.shape[0]
    logical = np.asarray(mapping["tail_to_prototype"])
    in_exact = logical < physical
    logical_ids = np.arange(len(logical))[in_exact]
    counts = np.bincount(logical[in_exact], minlength=physical)
    representatives = np.full(physical, len(logical), dtype=np.int64)
    np.minimum.at(representatives, logical[in_exact], logical_ids)
    good = (counts == 1) & (representatives >= CUTOFF) & (representatives < tokenizer.get_vocab_size())
    for special in tokenizer.get_added_tokens_decoder():
        physical_row = logical[int(special)]
        if physical_row < physical:
            good[physical_row] = False
    last = old["indices"][:, -1]
    legacy_parent = last[last >= DICT] - DICT
    good[legacy_parent.cpu().numpy()] = False
    allowed = np.flatnonzero(good)
    if len(allowed) < MOVED:
        raise ValueError("Too few non-parent and unique exact active rows")
    p = block_projection(state, basis)
    q = old["directions"].to(DEVICE).float()
    fields = []
    for ids in torch.from_numpy(allowed).split(2048):
        w = exact.index_select(0, ids).to(DEVICE).float()
        *_, inp, out = approximate(w, basis, q, p)
        fields.append(torch.stack((inp, out)).cpu())
    risk = torch.cat(fields, dim=1).numpy()
    order = np.argsort(risk.max(0), kind="stable")
    chosen, selected_risk = [], []
    for j in order:
        row = allowed[j]
        token = int(representatives[row])
        text = tokenizer.decode([token], skip_special_tokens=False)
        if text and tokenizer.encode(text, add_special_tokens=False).ids == [token]:
            chosen.append(int(row))
            selected_risk.append(risk[:, j].tolist())
        if len(chosen) == MOVED:
            break
    if len(chosen) != MOVED:
        raise ValueError("Too few genuine standalone-encodable exact rows at the fixed capacity")
    chosen = torch.tensor(sorted(chosen), dtype=torch.long)
    new = approximate(exact[chosen].to(DEVICE).float(), basis, q, p)
    c, slots, idx, amp, inp, out = new
    return chosen, [representatives[i] for i in chosen.tolist()], (c, slots, idx, amp), {
        "eligible_non_parent_low_frequency_exact_rows": len(allowed),
        "new_rows_input_relative_row_rms": percentile(inp), "new_rows_output_relative_row_rms": percentile(out)}


def percentile(relative_mse):
    norms = relative_mse.sqrt().float().cpu().numpy()
    return {str(k): float(np.percentile(norms, k)) for k in (0, 25, 50, 75, 90, 99, 100)}


@torch.inference_mode()
def construct(plan):
    source = Path(plan["qualified_anchor"]["path"])
    check_files(source, plan["qualified_anchor"]["files"])
    if sha256(STATE) != read(RECEIPT)["state_sha256"]:
        raise ValueError("The exact prior parent state differs from the fixed source")
    state = load_file(source / "model.safetensors")
    old = load_file(STATE)
    factors = load_file(source / "vocabulary.safetensors")
    mapping = read(source / "mapping.json")
    basis = factors["basis"].to(DEVICE)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    picked, representative, new, audit = select(state, basis, old, mapping, tokenizer)
    packed_near = encode_eight(*new).cpu()
    codes = torch.cat((factors["coefficients"], packed_near))
    cleared, idx, amp, parent = decode_weight_parent(codes, factors["basis"])
    old_rows = len(old["coefficients"])
    if not cleared[:old_rows].view(torch.int16).equal(old["coefficients"].view(torch.int16)):
        raise ValueError("Old tail coefficient bits changed")
    if parent[old_rows:].any() or (amp[old_rows:] == -128).any():
        raise ValueError("New rows unexpectedly used old parent metadata")
    old_exact = len(state[EMBED])
    keep = torch.ones(old_exact, dtype=torch.bool)
    keep[picked] = False
    to_new = (keep.cumsum(0) - 1).long()
    count = int(keep.sum())
    to_new[picked] = count + old_rows + torch.arange(MOVED)
    old_logical = torch.tensor(mapping["tail_to_prototype"])
    logical = torch.where(old_logical < old_exact, to_new[old_logical.clamp_max(old_exact - 1)],
                          old_logical - old_exact + count)
    state[EMBED] = state[EMBED][keep].contiguous()
    parent_ids = old["indices"][:, -1]
    active_parent = parent_ids >= DICT
    physical = parent_ids[active_parent] - DICT
    if not keep[physical].all():
        raise ValueError("A true legacy parent would have been removed")
    resolved = torch.full((old_rows,), -1, dtype=torch.int32)
    resolved[active_parent] = to_new[physical].to(torch.int32)
    merged_indices = torch.cat((old["indices"], idx[old_rows:]))
    merged_indices[:old_rows, -1][active_parent] = resolved[active_parent].long() + DICT
    new_scale = metric_row_scale(cleared[old_rows:].to(DEVICE), factors["basis"].to(DEVICE)).cpu()
    merged_gain = torch.cat((old["correction"], amp[old_rows:] * new_scale[:, None]))
    axes = old["directions"].contiguous()
    target = WORK / ARM
    target.mkdir(exist_ok=True, parents=True)
    for asset in ASSETS:
        shutil.copyfile(source / asset, target / asset)
    config = read(source / "config.json")
    save(target / "config.json", {**config, "vocab_size": count})
    save(target / "mapping.json", {**mapping, "tail_to_prototype": logical.tolist(),
                                  "physical_size": count, "subspace_rows": len(codes),
                                  "parameters": plan["parameters"], "vocabulary_dictionary_counted": DICT * WIDTH})
    tube = {"basis": factors["basis"], "coefficients": codes, "directions": axes, "resolved_legacy_parent": resolved}
    trial = target / "model.partial"
    save_file(state, trial, metadata={"format": "pt"})
    trial.replace(target / "model.safetensors")
    save_file(tube, target / "vocabulary.safetensors", metadata={"format": "pt"})
    actual = sum(t.numel() for t in state.values()) + sum(t.numel() for t in tube.values() if t.dtype == torch.bfloat16)
    if actual != plan["parameters"]:
        raise ValueError("The physical saving did not match the frozen charged word budget")
    with safe_open(target / "model.safetensors", framework="pt") as f:
        if not all(t.view(torch.int16).equal(f.get_tensor(k).view(torch.int16)) for k, t in state.items()):
            raise ValueError("The serialized main checkpoint changed BF16 bytes")
    save_file({"coefficients": cleared, "indices": merged_indices, "correction": merged_gain}, NATIVE)
    files = {k: sha256(target / k) for k in (*FILES, "vocabulary.safetensors")}
    old_file = source / "vocabulary.safetensors"
    net_bytes = (source / "model.safetensors").stat().st_size + old_file.stat().st_size - sum(
        (target / k).stat().st_size for k in ("model.safetensors", "vocabulary.safetensors"))
    factor_bytes = (target / "vocabulary.safetensors").stat().st_size
    save(REPORT / "construction.json", {"path": str(target), "files": files, "parameters": actual,
         "native_runtime_head_state_sha256": sha256(NATIVE), "plan_sha256": sha256(REPORT / "plan.json"),
         "subspace_rank": RANK, "exact_rows_removed": MOVED, "counted_added_BF16_directions": DICT * WIDTH,
         "parent_mapping_integer_elements_added": resolved.numel(), "net_saved_physical_tensor_file_bytes": net_bytes,
         "new_factor_file_bytes": factor_bytes, "newly_moved_physical_source_indices": picked.tolist(),
         "selected_representative_ids": [int(i) for i in representative], "old_approximate_rows": old_rows,
         "preserved_resolved_old_parent_rows": int(active_parent.sum()), "old_tail_coefficient_bits_equal": True,
         "persisted_body_tensors_reread_exact": len(state), **audit})
    print("Actual BF16 raised vocabulary compression", actual, net_bytes, audit, flush=True)


@torch.inference_mode()
def native(device):
    proof = read(REPORT / "construction.json")
    path = Path(proof["path"])
    check_files(path, proof["files"])
    if sha256(NATIVE) != proof["native_runtime_head_state_sha256"]:
        raise ValueError("The checked runtime decode of the physical vocabulary changed")
    state = load_file(NATIVE, device=device)
    base = model_for(SimpleNamespace(work=WORK, device=device), ARM)
    with safe_open(path / "vocabulary.safetensors", framework="pt", device=device) as data:
        axes = data.get_tensor("directions")
    old, head = base.get_input_embeddings(), base.get_output_embeddings()
    coeff = torch.nn.Parameter(state["coefficients"], requires_grad=False)
    base.set_input_embeddings(SubspaceInput(old.weight, old.basis, coeff, old.logical_rows))
    output = MorphologyTailOutput(head.weight, head.basis, coeff, head.logical_rows, axes, state["indices"], state["correction"])
    del output.directions
    output.register_parameter("directions", torch.nn.Parameter(axes, requires_grad=False))
    base.set_output_embeddings(output)
    attach_input_complement(base)
    if sum(p.numel() for p in base.parameters()) != proof["parameters"] or base.config.vocab_size != 151936:
        raise ValueError("Qwen loaded physical parameter or full output vocabulary proof failed")
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan = freeze()
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The one fixed vocabulary allocation changed")
    if not lock.exists():
        save(lock, plan)
    if action == "construct":
        if (REPORT / "construction.json").exists():
            raise ValueError("The only frozen physical student has already been exported")
        gc.collect()
        construct(plan)
