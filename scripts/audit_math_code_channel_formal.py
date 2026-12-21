"""Post-hoc mechanism audit on the closed official Math/Code channel evaluation."""

import json
from collections import Counter
from fractions import Fraction
from statistics import median

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation import load_rows, score
from scripts import math_code_channel_formal as protocol
from scripts.ifeval_run import REPORTS, sha, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import FINAL, TENTATIVE, events

OUT = REPORTS / "math_code_channel_formal_mechanism.json"


def claims(text):
    spans = {}
    for parser, label in ((TENTATIVE, "tentative"), (FINAL, "explicit")):
        for match in parser.finditer(text):
            raw = match.group("value") or match.groupdict().get("boxed")
            try:
                value = Fraction(raw.replace(",", ""))
            except ValueError:
                continue
            spans[(match.start(), match.end())] = (match.end(), value, label)
    return sorted(spans.values(), key=lambda event: event[0])


def findings(row, answer, tk):
    target = Fraction(answer.replace(",", ""))
    text = row["text"]
    recognized = events(text, answer)
    declarations = claims(text)
    first = recognized[0] if recognized else None
    explicit = [e for e in recognized if e["category"] == "explicit_final"]
    edit = None
    first_correct_claim = next((i for i, value, _ in declarations if value == target), None)
    if first_correct_claim is not None:
        edit = next(
            (label for i, value, label in declarations if i > first_correct_claim and value != target), None
        )
    first_width = len(tk.encode(text[: first["end"]], add_special_tokens=False).ids) if first else None
    edit_after_any = bool(
        first
        and any(
            i > first["end"] and value != target and label == "explicit" for i, value, label in declarations
        )
    )
    if explicit and not row["correct"]:
        segment = "explicit_correct_anywhere_but_scored_wrong"
    elif edit_after_any:
        segment = "correct_evidence_then_wrong_explicit_final"
    elif first:
        segment = "correct_evidence_without_final_then_" + ("cap" if row["finish"] == "length" else "stop")
    else:
        segment = "no_supported_correct_evidence_then_" + ("cap" if row["finish"] == "length" else "stop")
    return {
        "tokens": row["tokens"],
        "finish": row["finish"],
        "correct": bool(row["correct"]),
        "supported_correct_evidence": bool(first),
        "explicit_correct_final": bool(explicit),
        "first_supported_tokens": first_width,
        "first_supported_type": first["category"] if first else None,
        "wrong_claim_after_correct_claim": edit,
        "wrong_explicit_after_any_correct_evidence": edit_after_any,
        "failure_class": segment if not row["correct"] else None,
    }


def common_prefix(a, b):
    return next((i for i, args in enumerate(zip(a, b)) if args[0] != args[1]), min(len(a), len(b)))


def aggregate(pairs):
    fork = np.array([p["first_divergence_reencoded"] for p in pairs])
    loser = [p["loser"] for p in pairs]
    winner = [p["winner"] for p in pairs]
    equal_cap = [p for p in pairs if p["winner"]["finish"] == p["loser"]["finish"] == "length"]

    def counts(rows):
        return {
            "cap": sum(r["finish"] == "length" for r in rows),
            "supported_evidence": sum(r["supported_correct_evidence"] for r in rows),
            "explicit_correct_final": sum(r["explicit_correct_final"] for r in rows),
            "declared_answer_changed_to_wrong": sum(
                r["wrong_claim_after_correct_claim"] is not None for r in rows
            ),
            "wrong_explicit_after_any_correct_evidence": sum(
                r["wrong_explicit_after_any_correct_evidence"] for r in rows
            ),
            "tokens_median": median(r["tokens"] for r in rows),
        }

    return {
        "pairs": len(pairs),
        "winner": counts(winner),
        "loser": counts(loser),
        "both_at_cap": len(equal_cap),
        "both_at_cap_correct_evidence": {
            "both": sum(
                p["winner"]["supported_correct_evidence"] and p["loser"]["supported_correct_evidence"]
                for p in equal_cap
            ),
            "winner_only": sum(
                p["winner"]["supported_correct_evidence"] and not p["loser"]["supported_correct_evidence"]
                for p in equal_cap
            ),
            "loser_only": sum(
                p["loser"]["supported_correct_evidence"] and not p["winner"]["supported_correct_evidence"]
                for p in equal_cap
            ),
            "neither": sum(
                not p["winner"]["supported_correct_evidence"] and not p["loser"]["supported_correct_evidence"]
                for p in equal_cap
            ),
        },
        "loser_failure_classes": dict(Counter(r["failure_class"] for r in loser)),
        "natural_common_prefix_reencoded_q25_q50_q75": np.quantile(fork, [0.25, 0.5, 0.75]).tolist(),
        "natural_common_prefix_less_than": {str(k): int((fork < k).sum()) for k in (8, 16, 32, 64, 128, 256)},
        "different_first_token_estimate": int((fork == 0).sum()),
        "diverged_before_winner_first_correct_evidence": sum(
            r["first_supported_tokens"] is not None and int(f) < r["first_supported_tokens"]
            for f, r in zip(fork, winner, strict=True)
        ),
        "diverged_before_loser_first_correct_evidence": sum(
            r["first_supported_tokens"] is not None and int(f) < r["first_supported_tokens"]
            for f, r in zip(fork, loser, strict=True)
        ),
        "math_teacher_also_correct": sum(p["math_teacher"]["correct"] for p in pairs),
    }


def main():
    cfg = read_json(protocol.PLAN)
    locked = protocol.freeze(cfg)
    paths = protocol.OUTPUTS
    records, receipts = {}, {}
    for name in (*cfg["teacher_manifests_sha256"], cfg["candidate"]):
        rows, status = protocol.validate_rows(
            paths / name, cfg, name, locked["expected_ids"], locked["common_settings"]
        )
        records[name] = {row["id"]: row for row in rows if row["task"] == "gsm8k"}
        receipts[name] = status["sha256"]
    tk = Tokenizer.from_file(locked["common_settings"]["config"]["tokenizer"])
    pairs = {"loss_vs_code": [], "gain_vs_code": []}
    for row in load_rows("gsm8k"):
        key = row["id"]
        c, s, m = (records[name][key] for name in ("olmo-code", cfg["candidate"], "olmo-math31"))
        for response in (c, s, m):
            if score(row, response["text"])["correct"] != response["correct"]:
                raise ValueError(f"archived primary scoring changed: {key}")
        if c["correct"] == s["correct"]:
            continue
        winner, loser = (c, s) if c["correct"] else (s, c)
        code_tok = tk.encode(c["text"], add_special_tokens=False).ids
        student_tok = tk.encode(s["text"], add_special_tokens=False).ids
        fork = common_prefix(code_tok, student_tok)
        pairs["loss_vs_code" if c["correct"] else "gain_vs_code"].append(
            {
                "id": key,
                "first_divergence_reencoded": fork,
                "common_character_prefix": common_prefix(c["text"], s["text"]),
                "winner": findings(winner, row["answer"], tk),
                "loser": findings(loser, row["answer"], tk),
                "math_teacher": findings(m, row["answer"], tk),
            }
        )
    if tuple(map(len, pairs.values())) != (108, 67):
        raise ValueError("unexpected formal discordance counts")
    summary = {k: aggregate(v) for k, v in pairs.items()}
    write_json(
        OUT,
        {
            "official_lock_sha256": sha(protocol.LOCK),
            "raw_output_sha256": receipts,
            "posthoc_only": True,
            "first_fork_uses_reencoded_archived_text": True,
            "summary": summary,
            "paired_structured_audit": pairs,
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
