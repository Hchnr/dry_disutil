"""Materialize one byte-matched Qwen lexical-parent readout selected from weights only."""

import argparse
import gc
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from audit_qwen15b_six_term_tail_residual import script
from export_qwen15b_eight_term_tail_residual import REPORT as EIGHT
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_eight_term_tail_residual import decode_eight, encode_eight, encoded_columns
from drydistill.qwen_morphology_tail_residual import PARENT, parent_rows, restore_morphology_tail
from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat


REPORT = EIGHT.parent / "qwen15b_morphology_tail_residual"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_morphology_tail_residual")
ARM = "rank128_morphology_tail_residual"


def freeze():
    source = (Path(__file__), Path("src/drydistill/qwen_morphology_tail_residual.py"),
              Path("src/drydistill/qwen_eight_term_tail_residual.py"), Path("src/drydistill/qwen_packed_tail_residual.py"),
              EIGHT / "construction.json", EIGHT / "plan.json")
    return {"reference": read(EIGHT / "construction.json"), "teacher": read(EIGHT / "plan.json")["teacher"],
            "source_sha256": {str(p): sha256(p) for p in source}, "new_training_tokens": 0,
            "parent_rule": "Among existing physically exact token rows deduplicated on NFKC strip+casefold, use four fixed slots: "
                           "normalized same word, longest exact proper prefix, longest exact proper suffix, and best sibling "
                           "(longest shared prefix/suffix within adjacent sorted records, shorter length distance, then lower exact ID). "
                           "Require contiguous letters and minimum three shared characters (one for East Asian wide). "
                           "Fit a 6-bit signed coefficient of the L2 unit parent from true teacher row minus existing first seven "
                           "terms. Replace eighth only if this decreases F32 per-row squared residual relative to its actual packed eighth. "
                           "Reserved signed -128 plus 2-bit slot and 6-bit signed amplitude. Same shared matrices, input and exact softmax terms. "
                           "No observed natural-test or calibration target identities consulted.",
            "static_gate": "At least 128 changed rows across all scripts, strictly lower full reconstruction squared error; "
                           "Input coefficients, basis, checkpoint parameters and BF16 factor file bytes unchanged. No alternate model."}


@torch.inference_mode()
def build(plan):
    old = Path(plan["reference"]["path"])
    teacher = Path(plan["teacher"]["path"])
    check_files(old, plan["reference"]["files"])
    check_files(teacher, plan["teacher"]["files"])
    mapping = read(old / "mapping.json")
    logical = torch.tensor(mapping["tail_to_prototype"])
    exact_count = mapping["physical_size"]
    factors = load_file(old / "vocabulary.safetensors")
    basis, packed = factors["basis"], factors["coefficients"]
    c, indices, amp = decode_eight(packed, basis)
    tokenizer = Tokenizer.from_file(str(old / "tokenizer.json"))
    parents = parent_rows(tokenizer, logical.tolist(), exact_count, len(c))
    with safe_open(old / "model.safetensors", framework="pt") as source:
        weight = source.get_tensor(EMBED)
        count = sum(math.prod(source.get_slice(k).get_shape()) for k in source.keys())
    with safe_open(teacher / "model.safetensors", framework="pt") as source:
        inverse = torch.full((len(c),), len(logical), dtype=torch.long)
        tail = (logical >= exact_count).nonzero()[:, 0]
        inverse.scatter_reduce_(0, logical[tail] - exact_count, tail, reduce="amin")
        target = source.get_tensor(EMBED).index_select(0, inverse).float()
    axes = dictionary(weight, basis).to(torch.bfloat16)
    digest = fingerprint_bfloat(axes)
    if digest != plan["reference"]["cpu_dictionary_sha256"]:
        raise ValueError("Dictionary digest changed from exact eight-term reference")
    axes = axes.float()
    scale = coefficient_scale(c, basis)
    residual = target - c.float() @ basis.float()
    for term in range(7):
        residual -= axes[indices[:, term]] * (amp[:, term] * scale)[:, None]
    original = residual - axes[indices[:, -1]] * (amp[:, -1] * scale)[:, None]
    original_error = original.square().sum(-1)
    best = original_error.clone()
    candidate_indices, candidate_amp = indices.clone(), amp.clone()
    used = torch.full((len(c),), -1, dtype=torch.long)
    for slot, identities in enumerate(parents.T):
        valid = identities >= 0
        row_index = valid.nonzero()[:, 0]
        parent = torch.nn.functional.normalize(weight.index_select(0, identities[valid]).float(), dim=-1)
        step = scale[valid] * 8
        left = residual[valid]
        magnitude = ((left * parent).sum(-1) / step).round().clamp(-31, 31).int()
        new_error = (left - (step * magnitude)[:, None] * parent).square().sum(-1)
        improve = new_error < best[valid]
        rows = row_index[improve]
        best[rows] = new_error[improve]
        candidate_indices[rows, -1] = (slot << 6) + magnitude[improve].long() + 32
        candidate_amp[rows, -1] = PARENT
        used[rows] = slot
    groups = [script(tokenizer.decode([i], skip_special_tokens=False)) for i in inverse.tolist()]
    stats = {}
    target_energy = target.square().sum(-1)
    for name in ("all", *sorted(set(groups))):
        members = torch.tensor([name == "all" or val == name for val in groups])
        six, current, den = float(original_error[members].sum()), float(best[members].sum()), float(target_energy[members].sum())
        eligible = members & (parents >= 0).any(-1)
        stats[name] = {"rows": int(members.sum()), "eligible_rows": int(eligible.sum()),
                       "parent_rows": int(((used >= 0) & members).sum()), "eight_weight_RMS_pct": 100 * math.sqrt(six / den),
                       "morphology_weight_RMS_pct": 100 * math.sqrt(current / den), "relative_sq_error_change_pct": 100 * (current / six - 1)}
    static_gate = int((used >= 0).sum()) >= 128 and stats["all"]["relative_sq_error_change_pct"] < 0
    payload = {"plan_sha256": sha256(REPORT / "plan.json"), "static_gate": static_gate, "scripts": stats,
               "parent_choice_counts_in_fixed_order": [(used == i).sum().item() for i in range(4)], "decoded_input_drift_pct": 0.0}
    save(REPORT / "static_against_eight.json", payload)
    print(payload, flush=True)
    if not static_gate:
        return
    new_packed = encode_eight(c, encoded_columns(packed, basis), candidate_indices, candidate_amp)
    c_new, idx_new, amp_new = decode_eight(new_packed, basis)
    if not (c_new.view(torch.int16).equal(c.view(torch.int16)) and idx_new.equal(candidate_indices) and amp_new.equal(candidate_amp)):
        raise ValueError("The repacked morphology code changed the decoded common input or selected output recipe")
    output = WORK / ARM
    output.mkdir(exist_ok=True)
    for key in (*ASSETS, "config.json"):
        shutil.copyfile(old / key, output / key)
    install_link(output / "model.safetensors", old / "model.safetensors")
    save_file({"basis": basis, "coefficients": new_packed}, output / "vocabulary.safetensors", metadata={"format": "pt"})
    save(output / "mapping.json", {**mapping, "packed_tail_residual_format": 4,
                                  "eight_term_export_plan_sha256": payload["plan_sha256"]})
    if (output / "vocabulary.safetensors").stat().st_size != (old / "vocabulary.safetensors").stat().st_size:
        raise ValueError("Persistent factors no longer exactly byte-matched")
    if (output / "mapping.json").stat().st_size != (old / "mapping.json").stat().st_size:
        raise ValueError("Persistent logical metadata no longer exactly byte-matched")
    del target, weight, residual, axes, original, packed, new_packed, factors
    gc.collect()
    raw = model_for(SimpleNamespace(work=WORK, device="cuda:7"), ARM)
    net = restore_morphology_tail(raw, tokenizer, digest)
    head, embed = net.lm_head, net.get_input_embeddings()
    parameters = sum(p.numel() for p in net.parameters())
    sample = net(input_ids=torch.tensor([[101, 102, 103, 104]], device="cuda:7"), use_cache=True, logits_to_keep=1).logits
    selected = head.indices[:, -1].cpu() >= 256
    if (parameters != count + basis.numel() + c.numel() or parameters != plan["reference"]["parameters"]
            or sample.shape != (1, 1, len(logical)) or sample.dtype != torch.bfloat16 or not sample.isfinite().all()
            or not head.coefficients.cpu().view(torch.int16).equal(c.view(torch.int16)) or not selected.equal(used >= 0)
            or head.coefficients is not embed.coefficients or head.basis is not embed.basis):
        raise ValueError("Actual GPU7 model differs from the frozen tied BF16 morphology recipe")
    caches = {name: x.numel()*x.element_size() for name, x in head.named_buffers()
              if name in ("directions", "indices", "correction")}
    report = {"path": str(output), "files": {k: sha256(output / k) for k in (*FILES, "vocabulary.safetensors")},
              "parameters": parameters, "physical_directions": len(basis), "native_output_cache_bytes": sum(caches.values()),
              "cache_bytes_by_name": caches, "native_BF16_logical_logits": len(logical), "exact_dynamic_carrier_roundtrip": True,
              "same_persistent_factor_size_bytes": (output / "vocabulary.safetensors").stat().st_size,
              "same_persistent_mapping_size_bytes": (output / "mapping.json").stat().st_size,
              "cpu_dictionary_sha256": digest, "plan_sha256": payload["plan_sha256"],
              "static_evidence_sha256": sha256(REPORT / "static_against_eight.json")}
    save(REPORT / "construction.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export"))
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    plan = freeze()
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The single morphology export protocol changed")
    if not lock.exists():
        save(lock, plan)
    if parser.parse_args().action == "export":
        build(plan)
