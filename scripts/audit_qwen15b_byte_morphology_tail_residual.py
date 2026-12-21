"""One zero-text full-vocabulary scout for broader exact Qwen parent coverage."""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from audit_qwen15b_six_term_tail_residual import script
from export_qwen15b_morphology_tail_residual import REPORT as LEGACY
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import EMBED, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_byte_morphology_tail_residual import byte_parent_rows
from drydistill.qwen_eight_term_tail_residual import decode_eight, encode_eight, encoded_columns
from drydistill.qwen_morphology_tail_residual import PARENT, parent_rows
from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat


REPORT = LEGACY.parent / "qwen15b_byte_morphology_tail_residual"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_byte_morphology_tail_residual")


@torch.inference_mode()
def run():
    source = (Path(__file__), Path("src/drydistill/qwen_byte_morphology_tail_residual.py"),
              Path("src/drydistill/qwen_morphology_tail_residual.py"), LEGACY / "construction.json", LEGACY / "plan.json")
    prior = read(LEGACY / "construction.json")
    full = read(LEGACY / "plan.json")["teacher"]
    plan = {"previous_fixed_model": prior, "teacher": full, "source_sha256": {str(p): sha256(p) for p in source},
            "rule": "Fill only absent slots with exact rows sharing normalized four adjacent BPE bytes in the same visible script. "
                    "Lowest eight exact physical IDs retained per script/gram, order by shared grams, closest byte width, then physical ID. "
                    "Preserve every existing packed morphology parent; only evaluate added slots for rows still using eight-term global residual. "
                    "Use the same signed six-bit amplitude fit with the original seven terms fixed. No input IDs from any text or prior scores.",
            "static_gate": "Positive number of new adopted rows and strictly reduced script reconstruction RMS in both Cyrillic and CJK."}
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The single broadening rule changed")
    if not lock.exists():
        save(lock, plan)
    p = Path(prior["path"])
    teacher = Path(full["path"])
    check_files(p, prior["files"])
    check_files(teacher, full["files"])
    info = read(p / "mapping.json")
    logical = torch.tensor(info["tail_to_prototype"])
    size = info["physical_size"]
    vocab = load_file(p / "vocabulary.safetensors")
    basis, packed = vocab["basis"], vocab["coefficients"]
    c, idx, amp = decode_eight(packed, basis)
    tok = Tokenizer.from_file(str(p / "tokenizer.json"))
    older = parent_rows(tok, logical.tolist(), size, len(c))
    offered = byte_parent_rows(tok, logical.tolist(), size, len(c))
    if not offered[older >= 0].equal(older[older >= 0]):
        raise ValueError("Broader tokenizer rule moved an existing lexical parent")
    with safe_open(p / "model.safetensors", framework="pt") as source:
        exact = source.get_tensor(EMBED)
    with safe_open(teacher / "model.safetensors", framework="pt") as source:
        inverse = torch.full((len(c),), len(logical), dtype=torch.long)
        tail = (logical >= size).nonzero()[:, 0]
        inverse.scatter_reduce_(0, logical[tail] - size, tail, reduce="amin")
        true = source.get_tensor(EMBED).index_select(0, inverse).float()
    axes = dictionary(exact, basis).to(torch.bfloat16)
    if fingerprint_bfloat(axes) != prior["cpu_dictionary_sha256"]:
        raise ValueError("CPU dictionary changed from the original morphology anchor")
    axes = axes.float()
    scale = coefficient_scale(c, basis)
    residual = true - c.float() @ basis.float()
    for term in range(7):
        residual -= axes[idx[:, term]] * (scale * amp[:, term])[:, None]
    active = amp[:, -1] == PARENT
    prior_fit = axes[idx[:, -1]] * (scale * amp[:, -1])[:, None]
    active_code = idx[active, -1]
    current_parent = older[active, active_code.bitwise_right_shift(6)]
    if (current_parent < 0).any():
        raise ValueError("A packed previous parent is missing in the unchanged tokenizer map")
    current_axis = torch.nn.functional.normalize(exact.index_select(0, current_parent).float(), dim=-1)
    prior_fit[active] = current_axis * ((active_code.bitwise_and(63) - 32) * 8 * scale[active])[:, None]
    before = (residual - prior_fit).square().sum(-1)
    errors = before.clone()
    code = idx.clone()
    signed = amp.clone()
    for slot in range(4):
        available = (older[:, slot] < 0) & (offered[:, slot] >= 0) & ~active
        norm = torch.nn.functional.normalize(exact.index_select(0, offered[available, slot]).float(), dim=-1)
        step = scale[available] * 8
        e = residual[available]
        q = ((norm * e).sum(-1) / step).round().clamp(-31, 31).long()
        score = (e - (step * q)[:, None] * norm).square().sum(-1)
        improve = score < errors[available]
        row = available.nonzero()[:, 0][improve]
        errors[row] = score[improve]
        code[row, -1] = (slot << 6) + q[improve] + 32
        signed[row, -1] = PARENT
    changed = ~active & (signed[:, -1] == PARENT)
    labels = [script(tok.decode([i], skip_special_tokens=False)) for i in inverse.tolist()]
    norm = true.square().sum(-1)
    stat = {}
    for label in ("all", *sorted(set(labels))):
        mask = torch.tensor([label == "all" or s == label for s in labels])
        den = float(norm[mask].sum())
        b, a = float(before[mask].sum()), float(errors[mask].sum())
        stat[label] = {"rows": int(mask.sum()), "legacy_rows_with_parent": int((mask & active).sum()),
                       "broader_candidate_rows": int((mask & ~active & ((older < 0) & (offered >= 0)).any(-1)).sum()),
                       "new_parents": int((mask & changed).sum()), "prior_weight_RMS_pct": 100 * math.sqrt(b / den),
                       "new_weight_RMS_pct": 100 * math.sqrt(a / den), "relative_sq_error_change_pct": 100 * (a / b - 1)}
    confirmed = all(stat[k]["new_parents"] > 0 and stat[k]["relative_sq_error_change_pct"] < 0
                    for k in ("cyrillic", "cjk_kana_hangul"))
    out = {"plan_sha256": sha256(lock), "groups": stat, "candidate_gate": confirmed}
    save(REPORT / "full_vocab_weight_scout.json", out)
    if confirmed:
        updated = encode_eight(c, encoded_columns(packed, basis), code, signed)
        uc, uk, ua = decode_eight(updated, basis)
        if not (uc.view(torch.int16).equal(c.view(torch.int16)) and uk.equal(code) and ua.equal(signed)
                and uk[active].equal(idx[active]) and ua[active].equal(amp[active])):
            raise ValueError("Byte-parent extension changed an existing lexical parent or shared input")
        save_file({"basis": basis, "coefficients": updated}, WORK / "fixed_factors.safetensors", metadata={"format": "pt"})
        save(REPORT / "static_factor_receipt.json", {"sha256": sha256(WORK / "fixed_factors.safetensors"),
                                                    "new_parents": int(changed.sum()), "scope": "Static zero-text factors only"})
    print(out, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    run()
