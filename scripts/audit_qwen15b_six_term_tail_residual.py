"""Static weight-only comparison of existing four terms and one adaptive six-term codec."""

import math
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_packed_tail_residual import BITS_PER_CARRIER, coefficient_scale, dictionary, unpack
from export_qwen15b_packed_tail_residual import REPORT as FOUR, read


REPORT = FOUR.parent / "qwen15b_six_term_tail_residual"
TERMS = 6
CARRIERS = 48
MIN_SCRIPT_ROWS = 128


def script(text):
    counts = Counter()
    for char in text:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        if any(tag in name for tag in ("CJK", "KATAKANA", "HIRAGANA", "HANGUL", "IDEOGRAPH")):
            counts["cjk_kana_hangul"] += 1
        else:
            tag = next((tag.lower() for tag in ("CYRILLIC", "ARABIC", "DEVANAGARI", "LATIN") if tag in name), "other_alphabetic")
            counts[tag] += 1
    return min(counts, key=lambda name: (-counts[name], name)) if counts else "non_alphabetic"


def carrier_positions(coefficients, basis):
    # The pre-encoding and post-encoding coarse magnitudes are identical by design.
    coarse = coefficients.view(torch.int16).bitwise_and(-4).view(torch.bfloat16)
    loss_proxy = coarse.float().abs() * basis.float().norm(dim=1)
    return loss_proxy.argsort(dim=1, stable=True)[:, :CARRIERS]


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    prior = read(FOUR / "plan.json")
    previous = read(FOUR / "construction.json")
    anchor = Path(prior["base"]["path"])
    four = Path(previous["path"])
    teacher = Path(prior["teacher"]["path"])
    lock = REPORT / "plan.json"
    recipe = {"code_sha256": sha256(__file__), "existing_four_term_construction_sha256": sha256(FOUR / "construction.json"),
              "known_weights": {"base": prior["base"]["files"], "four_term": previous["files"], "teacher": prior["teacher"]["files"]},
              "static_scope": "No documents, no tokens from model outputs or historical IDs, no deployment export.",
              "choice": "One new 6-term design with 48 row-adaptive 2-bit BF16 carriers. Choose each row's lowest "
                        "abs(clear_low_bits(C_ij))*norm(B_j) coordinates with stable physical index ties. "
                        "This ranking is invariant under its own 2-bit encoding. Preserve all 128 original basis directions. "
                        "Use the already-fixed 256-axis dictionary derived from exact rows; both candidates use the same CPU "
                        "dictionary for this comparison, with old four-term indices/amplitudes read from the actual packed artifact. "
                        "Six directions are the highest absolute exact-teacher row projections; same signed uint8 and row-norm/256 scale.",
              "success": {"max_individual_input_relative_l2_pct_le": 1, "worst_script_relative_teacher_row_RMS_improves_vs_four": True,
                          "minimum_script_rows_for_worst": MIN_SCRIPT_ROWS}}
    if lock.exists() and read(lock) != recipe:
        raise ValueError("This weight-only scout changed after freeze")
    if not lock.exists():
        save(lock, recipe)
    for path, expected in ((anchor / "vocabulary.safetensors", prior["base"]["files"]["vocabulary.safetensors"]),
                           (four / "vocabulary.safetensors", previous["files"]["vocabulary.safetensors"]),
                           (teacher / "model.safetensors", prior["teacher"]["files"]["model.safetensors"]),
                           (anchor / "model.safetensors", prior["base"]["files"]["model.safetensors"])):
        if sha256(path) != expected:
            raise ValueError(f"Frozen weight input differs {path}")
    old = load_file(anchor / "vocabulary.safetensors")
    packed = load_file(four / "vocabulary.safetensors")
    basis = old["basis"]
    if not basis.view(torch.int16).equal(packed["basis"].view(torch.int16)):
        raise ValueError("Original 128 basis vectors differ")
    old_c = old["coefficients"]
    b = basis.float()
    mapping = read(anchor / "mapping.json")
    prototype = torch.tensor(mapping["tail_to_prototype"])
    boundary = mapping["physical_size"]
    approximation = (prototype >= boundary).nonzero()[:, 0]
    representative = torch.full((len(old_c),), len(prototype), dtype=torch.long)
    representative.scatter_reduce_(0, prototype[approximation] - boundary, approximation, reduce="amin")
    embed_key = "model.embed_tokens.weight"
    with safe_open(teacher / "model.safetensors", framework="pt") as fd:
        exact_target = fd.get_tensor(embed_key).index_select(0, representative).float()
    with safe_open(anchor / "model.safetensors", framework="pt") as fd:
        axes = dictionary(fd.get_tensor(embed_key), basis).to(torch.bfloat16).float()
    c4, atom4, weights4 = unpack(packed["coefficients"], basis)
    original = old_c.float() @ b
    initial_norm = original.norm(dim=1).clamp_min(1e-20)
    c4_product = c4.float() @ b
    margin4 = coefficient_scale(c4, basis)[:, None] * weights4
    result4 = c4_product + (axes[atom4] * margin4[:, :, None]).sum(1)
    chosen = carrier_positions(old_c, basis)
    bits = old_c.view(torch.int16)
    decoded = bits.scatter(1, chosen, bits.gather(1, chosen).bitwise_and(-4)).view(torch.bfloat16)
    c6_product = decoded.float() @ b
    response = exact_target @ axes.T
    atom6 = response.abs().argsort(dim=1, descending=True, stable=True)[:, :TERMS]
    scale = coefficient_scale(decoded, basis)
    weights6 = (response.gather(1, atom6) / scale[:, None]).round().clamp(-127, 127).int()
    words = atom6.int().bitwise_or((weights6 + 128).bitwise_left_shift(8))
    shift = torch.arange(0, 16, BITS_PER_CARRIER)
    codes = words[:, :, None].bitwise_right_shift(shift).bitwise_and(3).reshape(-1, CARRIERS).to(torch.int16)
    data_bits = decoded.view(torch.int16)
    coded = data_bits.scatter(1, chosen, data_bits.gather(1, chosen).bitwise_or(codes))
    if not carrier_positions(coded.view(torch.bfloat16), basis).equal(chosen):
        raise ValueError("The new row-dependent carriers cannot be decoded exactly")
    recovered = coded.gather(1, chosen).int().bitwise_and(3).reshape(-1, TERMS, 16 // BITS_PER_CARRIER)
    decoded_words = recovered.bitwise_left_shift(shift).sum(-1)
    if not decoded_words.equal(words) or coded.numel() * coded.element_size() != packed["coefficients"].numel() * packed["coefficients"].element_size():
        raise ValueError("Physical same-byte six-term round trip failed")
    result6 = c6_product + (axes[atom6] * (scale[:, None] * weights6)[:, :, None]).sum(1)
    drift4 = 100 * (c4_product - original).norm(dim=-1) / initial_norm
    drift6 = 100 * (c6_product - original).norm(dim=-1) / initial_norm
    teacher_energy = exact_target.square().sum(-1)
    error = {"base": (exact_target-original).square().sum(-1), "four": (exact_target-result4).square().sum(-1),
             "six": (exact_target-result6).square().sum(-1)}
    tokenizer = Tokenizer.from_file(str(anchor / "tokenizer.json"))
    labels = [script(tokenizer.decode([i], skip_special_tokens=False)) for i in representative.tolist()]
    table = {}
    for group in ("all", *sorted(set(labels))):
        ids = torch.tensor([group == "all" or v == group for v in labels], dtype=torch.bool)
        sums = {k:float(v[ids].sum()) for k,v in error.items()}
        table[group] = {"rows": int(ids.sum()), "teacher_relative_residual_RMS_pct": {
            k: 100 * math.sqrt(v/float(teacher_energy[ids].sum())) for k,v in sums.items()},
            "six_vs_four_teacher_residual_energy_change_pct": 100 * (sums["six"] / sums["four"] - 1),
            "four_input_max_drift_pct": float(drift4[ids].max()), "six_input_max_drift_pct": float(drift6[ids].max())}
    worst = {mode: max((table[k]["teacher_relative_residual_RMS_pct"][mode], k) for k in table
                        if k != "all" and table[k]["rows"] >= MIN_SCRIPT_ROWS) for mode in ("four", "six")}
    before = table["all"]["four_input_max_drift_pct"]
    after = table["all"]["six_input_max_drift_pct"]
    summary = {"plan_sha256": sha256(lock), "all_tail_rows": len(old_c), "same_persistent_coefficient_bytes": coded.numel()*coded.element_size(),
               "per_script": table, "worst_script_RMS_pct_and_script": worst,
               "six_vs_four_max_single_row_input_drift_pct": [after,before], "rows_with_six_drift_above_one_pct": int((drift6>1).sum()),
               "admit_static": after <= 1 and worst["six"][0] < worst["four"][0],
               "reencoded_storage_written": False}
    save(REPORT / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
