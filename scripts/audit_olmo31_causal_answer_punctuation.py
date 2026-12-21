"""Attribute archived punctuation effects to answer parsing or a new declaration."""

from pathlib import Path

from tokenizers import Tokenizer

from scripts import eval_olmo31_fusion_hard_math as math_scoring
from scripts import olmo31_causal_answer_punctuation as factorial


def as_text(answer):
    return str(answer) if answer is not None else None


def main():
    io, trial = factorial.io, factorial.trial
    protocol = factorial.freeze()
    scored_path = factorial.REPORT / "results.json"
    raw_path = factorial.WORK / "raw_factorial.json"
    scored = trial.read(scored_path)
    io.verify(factorial.LOCK, scored["protocol_sha256"])
    io.verify(raw_path, scored["raw_sha256"])
    raw = trial.read(raw_path)
    io.verify(factorial.LOCK, raw["protocol_sha256"])
    panel = factorial.new.freeze()
    gold = {case["id"]: str(case["gold"]) for case in panel["cases"]["math"]}
    receiver = factorial.probe.freeze()
    receipt = trial.read(Path(receiver["physical_receiver"]))
    tokenizer_path = Path(receipt["model"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = {}
    for key, record in raw["rows"].items():
        case, arm = key.rsplit("/", 1)
        position = protocol["source_held_math_decisions"][case]["index"]
        tokens = record["tokens"]
        if tokens[position] != protocol["actions"][arm]:
            raise ValueError(f"The saved replay does not contain its registered action: {key}")
        prefix_tokens, suffix_tokens = tokens[:position], tokens[position + 1:]
        prefix = tokenizer.decode(prefix_tokens, skip_special_tokens=False)
        suffix = tokenizer.decode(suffix_tokens, skip_special_tokens=False)
        variants = {}
        for alternate, action in protocol["actions"].items():
            text = tokenizer.decode(prefix_tokens + [action] + suffix_tokens, skip_special_tokens=False)
            variants[alternate] = as_text(math_scoring.final_rational(text))
        full = tokenizer.decode(tokens, skip_special_tokens=False)
        last_mark = list(math_scoring.DECLARATION.finditer(full))[-1]
        if variants[arm] != scored["outcomes"][case][arm]["answer"]:
            raise ValueError(f"Re-parsing changed the archived score: {key}")
        rows[key] = {
            "gold": gold[case], "true_finish": record["finish"], "tokens": len(tokens),
            "prefix_answer": as_text(math_scoring.final_rational(prefix)),
            "prefix_end": prefix[-96:], "actual_full_answer": variants[arm],
            "actual_last_declaration_before_intervention": last_mark.start() < len(prefix),
            "free_suffix_only_answer": as_text(math_scoring.final_rational(suffix)),
            "free_suffix_declarations": len(list(math_scoring.DECLARATION.finditer(suffix))),
            "free_suffix_start": suffix[:120], "free_suffix_end": suffix[-120:],
            "offline_reparse_with_fixed_suffix": variants,
        }
    source_paths = (Path(__file__), factorial.LOCK, scored_path, raw_path, tokenizer_path, Path(math_scoring.__file__))
    io.write_json(factorial.REPORT / "parse_audit.json", {
        "pins": {str(path): io.sha(path) for path in source_paths},
        "scope": "CPU text-only reparse of archived trajectories. Replacing punctuation offline cannot affect the saved continuation or finish.",
        "counts": {
            "total": len(rows),
            "already_correct_before_intervention": sum(v["prefix_answer"] == v["gold"] for v in rows.values()),
            "correct_full_selected_parser": sum(v["actual_full_answer"] == v["gold"] for v in rows.values()),
            "correct_free_suffix_selected_parser": sum(v["free_suffix_only_answer"] == v["gold"] for v in rows.values()),
            "correct_after_text_only_period_paragraph_swap": sum(
                v["offline_reparse_with_fixed_suffix"]["assert_paragraph"] == v["gold"] for v in rows.values()
            ),
            "true_eos": sum(v["true_finish"] == "eos" for v in rows.values()),
        },
        "rows": rows,
    })


if __name__ == "__main__":
    main()
