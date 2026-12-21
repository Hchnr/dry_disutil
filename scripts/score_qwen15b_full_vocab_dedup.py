"""Deduplicate the complete Qwen tied vocabulary by exact BF16 row identity."""

import argparse
import json
import math
import shutil
import unicodedata
from collections import Counter
from hashlib import blake2b, sha256 as digest
from pathlib import Path

import numpy as np
import torch
from compression_nll import load_checkpoint
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_tied_tail import EMBED, candidate, hash_weight, read, score
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REFERENCE = Path("reports/query_compact/qwen15b_tied_tail/plan.json")
REPORT = Path("reports/query_compact/qwen15b_full_vocab_dedup")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_full_vocab_dedup")
PROMPTS = (
    "The library opens after the morning train arrives, so the first reader",
    "旧图书馆旁边有一条小路，春天会开满野花。管理员记录了每一种花的名字，",
    "図書館の窓から港が見える。雨が上がったので、司書は窓を開けて",
    "В библиотеке внимательно записали названия всех книг, которые",
    "تفتح المكتبة أبوابها في الصباح، ويأتي القراء للبحث عن كتب",
    "सुबह पुस्तकालय खुलने से पहले, कर्मचारी ने किताबों की सूची",
)


def row_map(weights):
    raw = weights.view(torch.int16).numpy()
    rows, representatives, known = [], [], {}
    for index, row in enumerate(raw):
        fingerprint = blake2b(row, digest_size=16).digest()
        previous = known.get(fingerprint)
        if previous is None:
            known[fingerprint] = len(representatives)
            rows.append(len(representatives))
            representatives.append(index)
        else:
            representative = representatives[previous]
            if not np.array_equal(raw[representative], row):
                raise ValueError("A vocabulary row fingerprint collided")
            rows.append(previous)
    return np.asarray(rows, dtype="<u4"), representatives


def token_bytes():
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapped = [*direct, *(item for item in range(256) if item not in direct)]
    codepoints = [*direct, *range(256, 256 + 256 - len(direct))]
    return dict(zip(map(chr, codepoints), mapped, strict=True))


def audit_aliases(tokenizer, indices, representatives, encoded):
    alphabet = token_bytes()
    base = tokenizer.get_vocab_size(with_added_tokens=False)
    spelling, isolated, byte_shapes, categories = Counter(), Counter(), Counter(), Counter()
    positions, partners, used_prototypes = Counter(), Counter(), Counter()
    by_prototype = np.bincount(indices[:encoded], minlength=len(representatives))
    for identifier, physical in enumerate(indices[:encoded]):
        original = representatives[physical]
        if original == identifier:
            continue
        positions[str(identifier // 10000 * 10000)] += 1
        used_prototypes[int(original)] += 1
        partners["base_to_base" if identifier < base else "added_to_base" if original < base else "added_to_added"] += 1
        if identifier >= base:
            continue
        token = tokenizer.id_to_token(identifier)
        raw = bytes(alphabet[unit] for unit in token)
        byte_shapes[len(raw)] += 1
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            spelling["incomplete_or_invalid_utf8_when_isolated"] += 1
            continue
        spelling["valid_utf8_when_isolated"] += 1
        exact = tokenizer.encode(text, add_special_tokens=False).ids == [identifier]
        isolated["roundtrip_as_self" if exact else "roundtrip_as_other_ids"] += 1
        nonspace = [char for char in text if not char.isspace()]
        if not nonspace:
            categories["only_whitespace"] += 1
        elif any("CJK UNIFIED IDEOGRAPH" in unicodedata.name(char, "") for char in nonspace):
            categories["contains_cjk_ideograph"] += 1
        elif all(ord(char) < 128 for char in text):
            categories["ascii"] += 1
        else:
            categories["other_unicode"] += 1
    largest = [{"representative_id": key, "encoded_alias_count": value}
               for key, value in used_prototypes.most_common(12)]
    tail = indices[encoded:]
    return {"encoded_duplicated_rows": sum(used_prototypes.values()), "encoded_alias_groups": len(used_prototypes),
            "encoded_duplicate_groups_by_size": dict(sorted(Counter(by_prototype[by_prototype > 1].tolist()).items())),
            "largest_encoded_alias_groups": largest, "duplicate_id_bins_starting_at": dict(sorted(positions.items())),
            "base_added_relationship": dict(partners), "base_alias_token_spelling": dict(spelling),
            "base_alias_byte_lengths": dict(sorted(byte_shapes.items())), "valid_utf8_base_alias_roundtrip": dict(isolated),
            "valid_utf8_base_alias_character_types": dict(categories),
            "reserved_rows_using_encoded_prototypes": int(sum(representatives[value] < encoded for value in tail)),
            "reserved_only_unique_prototypes": int(sum(key >= encoded for key in representatives))}


def freeze(args):
    baseline = read(REFERENCE)
    source = Path(baseline["source"])
    with safe_open(source / "model.safetensors", framework="pt") as saved:
        embedding = saved.get_tensor(EMBED)
        if embedding.dtype != torch.bfloat16 or embedding.shape[0] != baseline["logical_size"]:
            raise ValueError("Expected the original 151,936-row tied BF16 vocabulary")
        indices, representatives = row_map(embedding)
        width = embedding.size(1)
    saved = (len(indices) - len(representatives)) * width
    if saved <= 0:
        raise ValueError("No exact vocabulary redundancy")
    code = (f"scripts/{Path(__file__).name}", "scripts/score_qwen15b_tied_tail.py", "scripts/score_qwen15b_gqa_value.py",
            "scripts/compression_nll.py", "scripts/report_query_frontier.py", "src/drydistill/qwen_tied_tail.py",
            "src/drydistill/eval_data.py", "src/drydistill/eval_run.py", "src/drydistill/eval_report.py", "src/drydistill/eval_score.py")
    plan = {**{key: baseline[key] for key in ("source", "source_revision", "source_sha256", "encoded_size", "logical_size",
            "teacher_parameters", "development", "independent", "window", "bootstrap", "paired_ratio_upper")},
            "reference_plan_sha256": sha256(REFERENCE), "device": args.device, "work": str(args.work),
            "physical_size": len(representatives), "saved_parameters": saved,
            "parameters": baseline["teacher_parameters"] - saved, "arms": ["logical"],
            "row_map_uint32_le_sha256": digest(indices.tobytes()).hexdigest(), "calibration_tokens": 0,
            "teacher_forward_passes_for_construction": 0, "backward_steps": 0,
            "rule": "partition all original logical IDs by exact BF16 row bits; first ID gives the physical prototype",
            "natural_single_step_prompts": list(PROMPTS), "code_sha256": {name: sha256(name) for name in code}}
    return plan, indices, representatives


def export(plan, plan_path, target, indices, representatives):
    source = Path(plan["source"])
    state = load_file(source / "model.safetensors")
    original = state[EMBED]
    state[EMBED] = original[representatives]
    for start in range(0, len(indices), 4096):
        batch = torch.from_numpy(indices[start:start + 4096].astype(np.int64))
        end = start + len(batch)
        if not state[EMBED][batch].view(torch.int16).equal(original[start:end].view(torch.int16)):
            raise ValueError("Reconstructed source rows differ in BF16 bits")
    config = {**read(source / "config.json"), "vocab_size": plan["physical_size"]}
    target.mkdir(exist_ok=True)
    save(target / "config.json", config)
    for name in ("tokenizer.json", "generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        shutil.copyfile(source / name, target / name)
    path = target / "model.safetensors"
    temporary = path.with_suffix(".partial")
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path)
    with safe_open(path, framework="pt") as physical:
        if ("lm_head.weight" in physical.keys() or set(physical.keys()) != set(state)
                or sum(math.prod(physical.get_slice(name).get_shape()) for name in physical.keys()) != plan["parameters"]
                or any(not state[key].equal(physical.get_tensor(key)) for key in state)):
            raise ValueError("The exported physical tie, parameter count, or row weights changed")
    save(target / "mapping.json", {"plan_sha256": sha256(plan_path), "encoded_size": 0,
         "unchanged_prefix_size": 0, "tail_to_prototype": indices.tolist(), "logical_size": plan["logical_size"],
         "physical_size": plan["physical_size"], "parameters": plan["parameters"],
         "unchanged_non_vocabulary_tensors": len(state) - 1, "model_sha256": hash_weight(path)})
    print("Qwen whole tied vocabulary export", plan["parameters"], flush=True)


@torch.inference_mode()
def natural_probe(args, plan, target, tokenizer, indices, representatives):
    teacher = load_checkpoint(Path(plan["source"]), args.device)
    student = candidate(target, args.device, "logical")
    if student.get_input_embeddings().weight is not student.lm_head.weight or sum(p.numel() for p in student.parameters()) != plan["parameters"]:
        raise ValueError("Lost the physical tied vocabulary")
    encoded = [tokenizer.encode(text, add_special_tokens=False).ids for text in plan["natural_single_step_prompts"]]
    alias_set = {identifier for identifier, value in enumerate(indices[:plan["encoded_size"]])
                 if identifier != representatives[value]}
    examples = []
    for tokens in encoded:
        examples.append((tokens, "natural"))
    aliases = sorted(alias_set)
    examples.append((encoded[0][:-4] + [aliases[i] for i in (0, len(aliases) // 3, len(aliases) * 2 // 3, -1)], "encoded_alias_check"))
    rows = []
    for index, (tokens, category) in enumerate(examples):
        ids = torch.tensor(tokens, device=args.device)[None]
        h = teacher.model(input_ids=ids, use_cache=False).last_hidden_state
        g = student.model(input_ids=ids, use_cache=False).last_hidden_state
        x, y = teacher.lm_head(h[:, -1:]).float(), student.lm_head(g[:, -1:]).float()
        rows.append({"case": index, "category": category, "input_tokens": len(tokens),
                     "input_alias_tokens": sum(value in alias_set for value in tokens),
                     "hidden_identical": bool(h.equal(g)), "hidden_max_absolute": float((h.float() - g.float()).abs().max()),
                     "logits_count": x.size(-1), "logits_identical": bool(x.equal(y)),
                     "logits_max_absolute": float((x - y).abs().max()),
                     "logits_rel_l2": float((x - y).norm() / x.norm()), "argmax_equivalent": bool(x.argmax(-1).equal(y.argmax(-1)))})
    save(args.report / "natural_probe.json", {"cases": rows})
    print("Qwen whole tied vocabulary natural probe", max(r["logits_max_absolute"] for r in rows), flush=True)


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan, indices, representatives = freeze(args)
    path = args.report / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("The frozen complete tied vocabulary protocol changed")
    if not path.exists():
        save(path, plan)
    if args.freeze_only:
        return
    source = Path(plan["source"])
    if any(hash_weight(source / name) != checksum for name, checksum in plan["source_sha256"].items()):
        raise ValueError("Changed official Qwen source")
    target = args.work / "model"
    mapping_path = target / "mapping.json"
    if not mapping_path.exists():
        export(plan, path, target, indices, representatives)
    receipt = read(mapping_path)
    if (receipt["plan_sha256"] != sha256(path) or hash_weight(target / "model.safetensors") != receipt["model_sha256"]
            or not np.array_equal(indices, np.asarray(receipt["tail_to_prototype"], dtype="<u4"))):
        raise ValueError("Changed physically compact model or row index")
    save(args.report / "construction.json", {**{key: value for key, value in receipt.items() if key != "tail_to_prototype"},
         "mapping_sha256": sha256(mapping_path), "config_sha256": sha256(target / "config.json"),
         "tokenizer_sha256": sha256(target / "tokenizer.json"), "model_path": str(target)})
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    aliases = audit_aliases(tokenizer, indices, representatives, plan["encoded_size"])
    save(args.report / "vocabulary_audit.json", aliases)
    print("Qwen whole tied vocabulary encoded alias rows", aliases["encoded_duplicated_rows"], flush=True)
    natural_probe(args, plan, target, tokenizer, indices, representatives)
    passed = score(args, plan, "development", target, ("logical",))
    if passed:
        score(args, plan, "independent", target, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:6",), default="cuda:6")
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
