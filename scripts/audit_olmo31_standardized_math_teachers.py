"""Compare two stock teachers with a shared final-answer format on MATH train."""

import argparse
import re
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_rational_branch_scout as previous
from scripts import eval_olmo31_fusion_hard_math as hard
from scripts import eval_olmo31_fusion_independent_domains as independent
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.eval_math_delta_gsm1k import tokens_with_numbers_masked
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = independent.PARENT / "standardized_math_teachers"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_standardized_math_teachers")
LOCK, OUT = REPORT / "protocol.json", REPORT / "scores.json"
ROLES = ("code31", "math31")
TRAIN = {
    "intermediate_algebra": "0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6",
    "counting_and_probability": "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31",
    "precalculus": "28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e",
}
BATCH, CAP, QUOTA = 12, 1536, 6
LEVELS, PREFIXES = (4, 5), (512, 1024)
SALT = "drydistill/olmo31/standardized-math-teachers/train-only/20261219/v1"
SUFFIX = (
    "\n\nShow your reasoning. After you finish the reasoning, write one final line in the form "
    "Final answer: <number>. Use an integer or a reduced fraction p/q for <number>. "
    "Do not place units, a box, or explanatory text on the final answer line.\nSolution:\n"
)
FORMAT = re.compile(r"Final answer:\s*([+-]?\d+(?:/[1-9]\d*)?)", re.IGNORECASE)
MATH_STOPS = [100257, 100265]
read = independent.read


def checked():
    p = read(LOCK)
    for path, digest in p["sources"].items():
        verify(Path(path), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    if OUT.exists() or any((WORK / f"{role}.json").exists() for role in ROLES):
        raise ValueError("Existing outcomes predate this protocol")
    history, seen, shapes, grams = hard.history_keys()
    existing = read(previous.LOCK)["cases"]
    for subject, digest in hard.SOURCES.items():
        path = hard.DATA / f"{subject}.parquet"
        verify(path, digest)
        history[path] = pq.read_table(path, columns=["problem"])["problem"].to_pylist()
    history[previous.LOCK] = [c["question"] for c in existing]
    for path in (*[hard.DATA / f"{s}.parquet" for s in hard.SOURCES], previous.LOCK):
        for question in history[path]:
            words = diagnostic.words(question)
            seen.add(words)
            shapes.add(tokens_with_numbers_masked(words))
            grams.update(diagnostic.grams(words))
    historical_count = len(seen)

    all_models = independent.checkpoint_sources()
    models = {role: all_models[role] for role in ROLES}
    tokenizers = {
        role: Tokenizer.from_file(str(Path(m["path"]) / "tokenizer.json")) for role, m in models.items()
    }
    code, math = (tokenizers[role] for role in ROLES)
    aliases = [i for i in range(code.get_vocab_size()) if code.id_to_token(i) != math.id_to_token(i)]
    if (
        code.get_vocab_size() != 100_278
        or math.get_vocab_size() != 100_278
        or len(aliases) != 11
        or set(aliases).intersection(MATH_STOPS)
    ):
        raise ValueError("Tokenizer compatibility and terminal boundary changed")

    train, totals = [], {}
    for subject, digest in TRAIN.items():
        path = WORK / f"{subject}.parquet"
        verify(path, digest)
        rows = pq.read_table(path, columns=["problem", "solution", "level"]).to_pylist()
        totals[subject] = len(rows)
        train.extend((f"math-train-{subject}-{i:04d}", subject, row) for i, row in enumerate(rows))

    cases, counts, rejected = [], Counter(), Counter()
    for uid, subject, row in sorted(train, key=lambda item: sha256(f"{SALT}/{item[0]}".encode()).digest()):
        level = int(row["level"].split()[-1])
        group = f"{subject}/{level}"
        if level not in LEVELS or counts[group] == QUOTA:
            continue
        question = row["problem"]
        words = diagnostic.words(question)
        shape, parts = tokens_with_numbers_masked(words), diagnostic.grams(words)
        if words in seen or shape in shapes or parts & grams:
            rejected["normalized_or_template_overlap"] += 1
            continue
        gold = hard.gold(row["solution"])
        if gold is None:
            rejected["not_exact_rational"] += 1
            continue
        text = f"Problem: {question}" + SUFFIX
        ids = code.encode(text, add_special_tokens=False).ids
        if "[asy]" in question or len(words) < 8 or len(ids) > 256:
            rejected["non_text_or_length"] += 1
            continue
        if ids != math.encode(text, add_special_tokens=False).ids or set(aliases).intersection(ids):
            raise ValueError(f"Prompt is not natively equivalent for {uid}")
        cases.append(
            {
                "id": uid,
                "question": question,
                "subject": subject,
                "level": level,
                "gold": str(gold),
                "prompt": text,
                "input_ids": ids,
                "normalized_question_sha256": sha256(" ".join(words).encode()).hexdigest(),
            }
        )
        counts[group] += 1
        seen.add(words)
        shapes.add(shape)
        grams.update(parts)
    if counts != Counter({f"{s}/{level}": QUOTA for s in TRAIN for level in LEVELS}):
        raise ValueError(f"Insufficient clean balanced author-train examples: {counts}")
    needed = CAP + max(len(c["input_ids"]) for c in cases)
    paths = {
        *history,
        Path(__file__),
        Path(previous.__file__),
        Path(hard.__file__),
        Path(independent.__file__),
        Path(diagnostic.__file__),
        Path("scripts/eval_math_delta_gsm1k.py"),
        Path("scripts/compression_nll.py"),
        Path("scripts/math_rollout_transfer.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        *(WORK / f"{s}.parquet" for s in TRAIN),
        *(Path(m["receipt"]) for m in models.values()),
        *(Path(m["path"]) / f for m in models.values() for f in ("tokenizer.json", "config.json")),
    }
    p = {
        "dataset_split": "train",
        "dataset_revision": hard.REVISION,
        "salt": SALT,
        "models": models,
        "sources": {str(path): sha(path) for path in sorted(paths)},
        "cases": cases,
        "old_train_scout_case_ids": [c["id"] for c in existing],
        "historical_normalized_questions": historical_count,
        "train_inventory": totals,
        "counts": dict(counts),
        "rejected": dict(rejected),
        "batch": BATCH,
        "cap": CAP,
        "context": ((needed + 63) // 64) * 64,
        "stops": MATH_STOPS,
        "reserved_aliases": aliases,
        "prefix_checkpoints": list(PREFIXES),
        "device": previous.DEVICE,
        "primary": "Last explicit exact rational; natural termination separate. Standardized integer or reduced p/q terminal form "
        "scored separately rather than counted as an arithmetic success by format. Prefix readouts use same trajectories, "
        "no extra generation. Count prompt-matched union only descriptively. Audit every apparent exclusive score on both full "
        "rationales for equivalent answer, format, termination or a genuine difference in the computation. No fit or candidate choice.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print(
        "standardized author MATH lock",
        sha(LOCK),
        counts,
        "input tokens",
        sum(len(c["input_ids"]) for c in cases),
        flush=True,
    )
    return p


def mark(case, tok, ids, finish):
    text = tok.decode(ids, skip_special_tokens=False)
    gold = Fraction(case["gold"])
    answer = hard.final_rational(text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    final = FORMAT.fullmatch(lines[-1]) if lines else None
    formatted = (
        final is not None
        and str(Fraction(final[1])) == final[1]
        and sum(bool(FORMAT.fullmatch(line)) for line in lines) == 1
    )
    exact = answer == gold
    prefixes = {
        str(k): hard.final_rational(tok.decode(ids[:k], skip_special_tokens=False)) == gold for k in PREFIXES
    }
    return {
        "id": case["id"],
        "tokens": ids,
        "text": text,
        "finish": finish,
        "answer": str(answer) if answer is not None else None,
        "exact": exact,
        "strict": exact and finish == "eos",
        "standardized": formatted,
        "standardized_exact": formatted and Fraction(final[1]) == gold,
        "prefix_exact": prefixes,
    }


@torch.inference_mode()
def run(role):
    p = checked()
    path = WORK / f"{role}.json"
    if path.exists():
        verify(LOCK, read(path)["protocol_sha256"])
        return
    start = monotonic()
    model, tok = previous.model_for(p, role)
    witness = WitnessTokenizer(tok)
    inputs = [(case, case["input_ids"], p["cap"]) for case in p["cases"]]
    rows = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=p["batch"], context=p["context"])
        preflight = decoder.verify(inputs[0][1][:48])
        if not all(preflight["top1"]):
            raise ValueError(f"Native cache preflight failed for {role}")
        print(role, "ready", preflight, flush=True)
        for case, text, count, finish in decoder.generate(inputs, p["stops"], witness, lambda _c, _t: False):
            ids = list(witness.ids)
            if (
                count != len(ids)
                or text != tok.decode(ids, skip_special_tokens=False)
                or finish not in {"eos", "length"}
                or (finish == "length") != (len(ids) == p["cap"])
                or set(p["stops"]).intersection(ids)
            ):
                raise ValueError("Wrong native execution receipt")
            rows.append(mark(case, tok, ids, finish))
            if len(rows) % 6 == 0:
                print(role, len(rows), len(inputs), round(monotonic() - start, 2), flush=True)
    if Counter(r["id"] for r in rows) != Counter(case["id"] for case in p["cases"]):
        raise ValueError("Native evaluation has incomplete coverage")
    write_json(
        path,
        {
            "protocol_sha256": sha(LOCK),
            "role": role,
            "model": p["models"][role],
            "preflight": preflight,
            "rows": rows,
            "seconds_with_load": monotonic() - start,
        },
    )
    print(
        role,
        "sealed",
        sha(path),
        {k: sum(r[k] for r in rows) for k in ("exact", "strict", "standardized_exact")},
        flush=True,
    )


def compare(rows, cases, accessor):
    a, b = (np.array([accessor(rows[role][c["id"]]) for c in cases], dtype=np.int8) for role in ROLES)
    delta = b - a
    draws = np.random.default_rng(20261219).integers(len(cases), size=(10_000, len(cases)))
    return {
        "code31": int(a.sum()),
        "math31": int(b.sum()),
        "oracle": int(np.maximum(a, b).sum()),
        "code_only": int((delta < 0).sum()),
        "math_only": int((delta > 0).sum()),
        "math_minus_code_95_ci_pp": np.quantile(delta[draws].mean(axis=1) * 100, (0.025, 0.975)).tolist(),
    }


def report():
    p = checked()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    rows = {}
    coverage = {c["id"] for c in p["cases"]}
    for role in ROLES:
        raw = read(WORK / f"{role}.json")
        verify(LOCK, raw["protocol_sha256"])
        rows[role] = {r["id"]: r for r in raw["rows"]}
        if (
            rows[role].keys() != coverage
            or len(raw["rows"]) != len(coverage)
            or raw["model"] != p["models"][role]
        ):
            raise ValueError("Pairing inconsistent with the frozen cohort")
    tables = {
        key: compare(rows, p["cases"], lambda r, key=key: r[key])
        for key in ("exact", "strict", "standardized_exact")
    }
    tables.update(
        {f"prefix_{k}": compare(rows, p["cases"], lambda r, k=k: r["prefix_exact"][str(k)]) for k in PREFIXES}
    )
    details = []
    for c in p["cases"]:
        a, b = (rows[role][c["id"]] for role in ROLES)
        if all(a[key] == b[key] for key in ("exact", "strict", "standardized_exact")):
            continue
        first = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None)
        details.append(
            {
                "id": c["id"],
                "zero_based_first_difference": first,
                "gold": c["gold"],
                "scores": {
                    role: {
                        key: r[key]
                        for key in (
                            "answer",
                            "exact",
                            "strict",
                            "finish",
                            "standardized_exact",
                            "prefix_exact",
                        )
                    }
                    | {"generated_tokens": len(r["tokens"])}
                    for role, r in zip(ROLES, (a, b), strict=True)
                },
            }
        )
    counts = {
        role: {
            "finish": dict(Counter(r["finish"] for r in rows[role].values())),
            "formatted": sum(r["standardized"] for r in rows[role].values()),
            "prompts": sum(len(c["input_ids"]) for c in p["cases"]),
            "tokens": sum(len(r["tokens"]) for r in rows[role].values()),
            "alias_token_uses": sum(
                sum(t in p["reserved_aliases"] for t in r["tokens"]) for r in rows[role].values()
            ),
            "still_generating": {
                str(k): sum(len(r["tokens"]) > k for r in rows[role].values()) for k in PREFIXES
            },
            "exact_at_free_prefix_then_lost_final": {
                str(k): [r["id"] for r in rows[role].values() if r["prefix_exact"][str(k)] and not r["exact"]]
                for k in PREFIXES
            },
        }
        for role in ROLES
    }
    write_json(
        OUT,
        {
            "protocol_sha256": sha(LOCK),
            "raw_sha256": {role: sha(WORK / f"{role}.json") for role in ROLES},
            "scores": tables,
            "arm_counts": counts,
            "discordant_rows": details,
        },
    )
    print("pair sealed", sha(OUT), tables, counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--role", choices=ROLES)
    args = cli.parse_args()
    if args.stage == "run":
        if args.role is None:
            cli.error("run requires --role")
        run(args.role)
    else:
        (freeze if args.stage == "freeze" else report)()
