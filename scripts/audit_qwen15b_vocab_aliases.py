"""Audit spellings and separate an exact row dictionary from BF16 GEMM shape effects."""

import argparse
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from safetensors import safe_open
from score_qwen15b_full_vocab_dedup import REPORT, WORK, row_map, token_bytes
from score_qwen15b_tied_tail import EMBED, candidate, read
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save


def inspect_spellings(plan, tokenizer):
    with safe_open(Path(plan["source"]) / "model.safetensors", framework="pt") as source:
        lookup, representatives = row_map(source.get_tensor(EMBED))
    alphabet = token_bytes()
    spelling, scripts = Counter(), Counter()
    examples = []
    base = tokenizer.get_vocab_size(with_added_tokens=False)
    for identifier, row in enumerate(lookup[:base]):
        representative = representatives[row]
        if representative == identifier:
            continue
        raw = bytes(alphabet[char] for char in tokenizer.id_to_token(identifier))
        canonical = bytes(alphabet[char] for char in tokenizer.id_to_token(representative))
        spelling["base_aliases"] += 1
        spelling["same_raw_bytes"] += raw == canonical
        spelling["same_single_token_decoding"] += tokenizer.decode([identifier]) == tokenizer.decode([representative])
        try:
            decoded = raw.decode("utf8")
        except UnicodeDecodeError:
            continue
        spelling["valid_utf8_base_aliases"] += 1
        letter_scripts = {unicodedata.name(char, "").partition(" ")[0] for char in decoded if char.isalpha()}
        scripts.update(letter_scripts - {""})
        if tokenizer.normalizer is not None:
            spelling["normalization_changes_the_string"] += tokenizer.normalizer.normalize_str(decoded) != decoded
        reencoded = tokenizer.encode(decoded, add_special_tokens=False).ids
        spelling["roundtrip_uses_representative"] += representative in reencoded
        if reencoded == [identifier]:
            examples.append({"id": identifier, "string": decoded, "representative_id": representative,
                             "representative_string": tokenizer.decode([representative])})
    return {"base_alias_statistics": dict(spelling), "unicode_letter_name_prefix_counts": dict(scripts.most_common()),
            "letter_name_counts_can_overlap": True, "aliases_that_roundtrip_as_their_original_id": examples}


@torch.inference_mode()
def replay_original_shape(plan, tokenizer, model_path, device):
    teacher = load_checkpoint(Path(plan["source"]), device)
    compact = candidate(model_path, device, "logical")
    replay = compact.lm_head.weight.index_select(0, compact.lm_head.logical_rows)
    if not replay.view(torch.int16).equal(teacher.lm_head.weight.view(torch.int16)):
        raise ValueError("The original LM head rows are not bitwise reconstructible")
    scores = []
    for i, prompt in enumerate(plan["natural_single_step_prompts"]):
        ids = torch.tensor(tokenizer.encode(prompt, add_special_tokens=False).ids, device=device)[None]
        hidden = compact.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1:]
        expected, expanded, physical = teacher.lm_head(hidden), linear(hidden, replay), compact.lm_head(hidden)
        scores.append({"prompt": i, "expanded_logits_bitwise": expanded.view(torch.int16).equal(expected.view(torch.int16)),
                       "expanded_max_absolute": float((expanded.float() - expected.float()).abs().max()),
                       "narrow_max_absolute": float((physical.float() - expected.float()).abs().max())})
    return {"original_full_weight_bitwise": True, "replay_uses_original_output_matrix_shape": True, "cases": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--model", type=Path, default=WORK / "model")
    parser.add_argument("--device", choices=("cuda:6",), default="cuda:6")
    args = parser.parse_args()
    plan_path = args.report / "plan.json"
    plan = read(plan_path)
    if read(args.model / "mapping.json")["plan_sha256"] != sha256(plan_path):
        raise ValueError("Unmatched exact row dictionary and frozen experiment")
    tokenizer = Tokenizer.from_file(str(Path(plan["source"]) / "tokenizer.json"))
    save(args.report / "alias_spelling_audit.json", inspect_spellings(plan, tokenizer))
    save(args.report / "dense_shape_replay.json", replay_original_shape(plan, tokenizer, args.model, args.device))
