"""Fit one weight-only parent bank correction, preserving the active morphology rows."""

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
from drydistill.qwen_eight_term_tail_residual import decode_eight
from drydistill.qwen_morphology_tail_residual import PARENT, parent_rows
from drydistill.qwen_packed_tail_residual import coefficient_scale, dictionary
from drydistill.qwen_six_term_tail_residual import fingerprint_bfloat
from drydistill.qwen_weight_parent_tail_residual import (bank_fingerprint, decode_weight_parent, encode_weight_parent,
                                                       weight_parent_rows)


REPORT = LEGACY.parent / "qwen15b_weight_parent_tail_residual"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_weight_parent_tail_residual")


@torch.inference_mode()
def run():
    prior = read(LEGACY / "construction.json")
    teacher = read(LEGACY / "plan.json")["teacher"]
    refs = (Path(__file__), LEGACY / "construction.json", LEGACY / "plan.json",
            Path("src/drydistill/qwen_weight_parent_tail_residual.py"), Path("src/drydistill/qwen_byte_morphology_tail_residual.py"),
            Path("src/drydistill/qwen_morphology_tail_residual.py"), Path("src/drydistill/qwen_packed_tail_residual.py"),
            Path("src/drydistill/qwen_eight_term_tail_residual.py"))
    plan = {"anchor": prior, "teacher": teacher, "source_sha256": {str(p): sha256(p) for p in refs}, "training_tokens": 0,
            "rule": "Preserve every active lexical parent. For other near rows, derive four exact neighbors in the same dominant "
                    "Unicode script (including no visible letters) from normalized retained weight coordinates. B B^T = L L^T; use "
                    "exact w B^T L^-T and query c L, rounded 20-bit cosine and exact-physical-ID tie break. Fit the same signed six-bit "
                    "parent coefficient to the true teacher row residual after seven fixed global components. Only accept per-row F32 "
                    "squared-error improvement over its unchanged eighth. Repack original seventh word and new eighth across two exposed words "
                    "using the previously unavailable signed -128 value at seventh to distinguish the weight-derived bank.",
            "static_gate": "At least 32 additional Cyrillic and 256 additional CJK/kana/hangul exact-parent rows; each group lowers "
                           "relative reconstruction squared error by at least 0.10%. Preserve old selected parents, exact input weights, "
                           "tokenizer, FFN, physical weights, factor bytes, mapping bytes and derived head storage.",
            "data_boundary": "No natural or previously tested token identities enter either selection procedure; full teacher appears in export only."}
    lock = REPORT / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The one preregistered retained-weight parent rule changed")
    if not lock.exists():
        save(lock, plan)
    path, teacher_path = Path(prior["path"]), Path(teacher["path"])
    check_files(path, prior["files"])
    check_files(teacher_path, teacher["files"])
    mapping = read(path / "mapping.json")
    logical = torch.tensor(mapping["tail_to_prototype"])
    exact_count = mapping["physical_size"]
    factors = load_file(path / "vocabulary.safetensors")
    basis, packed = factors["basis"], factors["coefficients"]
    coefficients, idx, amp = decode_eight(packed, basis)
    legacy = amp[:, -1] == PARENT
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    with safe_open(path / "model.safetensors", framework="pt") as source:
        exact = source.get_tensor(EMBED)
    orig = inverse(logical, exact_count, len(coefficients))
    with safe_open(teacher_path / "model.safetensors", framework="pt") as source:
        true = source.get_tensor(EMBED).index_select(0, orig).float()
    axes = dictionary(exact, basis).to(torch.bfloat16)
    if fingerprint_bfloat(axes) != prior["cpu_dictionary_sha256"]:
        raise ValueError("Failed to recover the old axis dictionary")
    bank = weight_parent_rows(tokenizer, logical.tolist(), exact, basis, coefficients, ~legacy)
    lexical = parent_rows(tokenizer, logical.tolist(), exact_count, len(coefficients))
    axes = axes.float()
    scale = coefficient_scale(coefficients, basis)
    residual = true - coefficients.float() @ basis.float()
    for j in range(7):
        residual -= axes[idx[:, j]] * (amp[:, j] * scale)[:, None]
    last = axes[idx[:, -1]] * (amp[:, -1] * scale)[:, None]
    codes = idx[legacy, -1]
    selected_parent = lexical[legacy, codes.bitwise_right_shift(6)]
    if (selected_parent < 0).any():
        raise ValueError("A previously frozen lexical parent no longer resolves")
    last[legacy] = unit_rows(exact, selected_parent) * ((codes.bitwise_and(63) - 32) * 8 * scale[legacy])[:, None]
    baseline = (residual - last).square().sum(-1)
    best = baseline.clone()
    desired = torch.zeros(len(coefficients), dtype=torch.long)
    activated = torch.zeros_like(legacy)
    for slot in range(bank.size(1)):
        eligible = ~legacy & (bank[:, slot] >= 0)
        parent = unit_rows(exact, bank[eligible, slot])
        e = residual[eligible]
        step = scale[eligible] * 8
        scalar = ((parent * e).sum(-1) / step).round().clamp(-31, 31).long()
        norm = (e - parent * (scalar * step)[:, None]).square().sum(-1)
        improve = norm < best[eligible]
        q = eligible.nonzero()[:, 0][improve]
        best[q] = norm[improve]
        desired[q] = (slot << 6) + scalar[improve] + 32
        activated[q] = True
    names = [script(tokenizer.decode([int(i)], skip_special_tokens=False)) for i in orig]
    group = tables(names, true.square().sum(-1), baseline, best, bank, legacy, activated)
    gate = all(group[k]["new_parent_rows"] >= limit and group[k]["relative_squared_error_change_pct"] <= -.1
               for k, limit in (("cyrillic", 32), ("cjk_kana_hangul", 256)))
    out = {"plan_sha256": sha256(lock), "groups": group, "static_gate": gate, "bank_sha256": bank_fingerprint(bank)}
    save(REPORT / "full_vocab_weight_scout.json", out)
    if gate:
        new = encode_weight_parent(packed, basis, activated, desired)
        uc, ui, ua, new_active = decode_weight_parent(new, basis)
        if not (uc.view(torch.int16).equal(coefficients.view(torch.int16)) and ui[:, :7].equal(idx[:, :7])
                and ua[:, :7].equal(amp[:, :7]) and new_active.equal(activated) and ui[~activated].equal(idx[~activated])
                and ua[~activated].equal(amp[~activated]) and ui[activated, -1].equal(desired[activated])):
            raise ValueError("Weight-parent packing changed the input, old parent path, or a common residual term")
        dest = WORK / "fixed_factors.safetensors"
        save_file({"basis": basis, "coefficients": new}, dest, metadata={"format": "pt"})
        save(REPORT / "static_factor_receipt.json", {"sha256": sha256(dest), "weight_parent_rows": int(activated.sum()),
                                                    "bank_sha256": out["bank_sha256"], "existing_morphology_rows": int(legacy.sum())})
    print(out, flush=True)


def inverse(logical, size, count):
    rows = torch.full((count,), len(logical), dtype=torch.long)
    tail = (logical >= size).nonzero()[:, 0]
    rows.scatter_reduce_(0, logical[tail] - size, tail, reduce="amin")
    return rows


def unit_rows(exact, ids):
    return torch.nn.functional.normalize(exact.index_select(0, ids).float(), dim=-1)


def tables(names, target_energy, initial, final, parents, old_active, new_active):
    result = {}
    for name in ("all", *sorted(set(names))):
        mask = torch.tensor([name == "all" or name == row for row in names])
        den = float(target_energy[mask].sum())
        before = float(initial[mask].sum())
        after = float(final[mask].sum())
        result[name] = {"rows": int(mask.sum()), "existing_morphology_rows": int((old_active & mask).sum()),
                        "candidate_rows": int(((parents >= 0).any(-1) & mask).sum()),
                        "new_parent_rows": int((new_active & mask).sum()), "prior_RMS_pct": 100 * math.sqrt(before / den),
                        "new_RMS_pct": 100 * math.sqrt(after / den), "relative_squared_error_change_pct": 100 * (after / before - 1)}
    return result


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    run()
