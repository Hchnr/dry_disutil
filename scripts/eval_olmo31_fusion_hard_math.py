"""Score the fixed OLMo 3.1 fusion on held-out level 4–5 rational-answer MATH."""

import argparse
import json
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
from transformers import AutoModelForCausalLM

from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fusion_independent_domains as independent
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.eval_math_delta_gsm1k import tokens_with_numbers_masked
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
DATA = Path("data/diagnostics/hendrycks_math_test_21a5633")
SOURCES = {
    "algebra": "0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5",
    "counting_and_probability": "c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966",
    "geometry": "98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a",
    "intermediate_algebra": "e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb",
    "number_theory": "ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9",
    "prealgebra": "301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc",
    "precalculus": "da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c",
}
REPORT = independent.PARENT / "hard_math_holdout"
LOCK = REPORT / "protocol.json"
RAW = Path("results/ifeval_fusion/olmo31_fixed_scalar_hard_math")
SALT = "drydistill/olmo31-hard-rational-20261219-v1"
LEVELS = (4, 5)
PER_LEVEL, CAP, BATCH = 64, 2048, 12
BOX = re.compile(r"\\boxed\s*\{")
DECLARATION = re.compile(
    r"\\boxed\s*\{|(?:^|\n)[ \t]*(?:\*\*)?(?:final[ \t]+answer(?:[ \t]+is)?|answer)\s*[:=][ \t]*(?:\*\*)?|"
    r"\bthe[ \t]+(?:final[ \t]+)?answer[ \t]+is\b[ \t]*|(?:^|\n)[ \t]*####[ \t]*",
    re.IGNORECASE,
)
INTEGER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
SCALAR = re.compile(rf"(?:{INTEGER}(?:\.[0-9]+)?|[+-]?\.[0-9]+)")
FRACTION = re.compile(rf"(?P<n>{INTEGER})\s*/\s*(?P<d>{INTEGER})")
TEX_FRACTION = re.compile(
    rf"(?P<s>[+-]?)\s*\\(?:dfrac|tfrac|frac)\s*(?P<n>\{{\s*{INTEGER}\s*\}}|[0-9])"
    rf"\s*(?P<d>\{{\s*{INTEGER}\s*\}}|[0-9])"
)
TRAILING_FORMAT = re.compile(r"(?:[ \t.*,$}]|\\[)\]]|\\end\{[a-zA-Z*]+\})*")


def box_content(text, start):
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index], index + 1
    return None, len(text)


def rational(text):
    text = text.replace("−", "-").replace(r"\,", "").replace(r"\!", "").strip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    text = text.strip("$*").strip()
    if (text.startswith(r"\(") and text.endswith(r"\)")) or (text.startswith(r"\[") and text.endswith(r"\]")):
        text = text[2:-2].strip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    if SCALAR.fullmatch(text):
        return Fraction(text.replace(",", ""))
    match = FRACTION.fullmatch(text) or TEX_FRACTION.fullmatch(text)
    if match is None:
        return None
    denominator = int(match["d"].strip("{}").replace(",", ""))
    if denominator == 0:
        return None
    sign = -1 if match.groupdict().get("s") == "-" else 1
    return Fraction(sign * int(match["n"].strip("{}").replace(",", "")), denominator)


def final_rational(text):
    declarations = list(DECLARATION.finditer(text))
    if not declarations:
        return None
    mark = declarations[-1]
    if mark[0].startswith(r"\boxed"):
        content, end = box_content(text, mark.end())
        if content is None or not TRAILING_FORMAT.fullmatch(text[end:].partition("\n")[0]):
            return None
        return rational(content)
    return rational(text[mark.end() :].strip().partition("\n")[0])


def gold(solution):
    boxes = list(BOX.finditer(solution))
    if not boxes:
        return None
    content, _ = box_content(solution, boxes[-1].end())
    return rational(content) if content is not None else None


def history_keys():
    history = independent.history()
    m500 = independent.math500.DATA
    verify(m500, independent.math500.DATA_SHA256)
    history[m500] = [row["problem"] for row in independent.jsonl(m500)]
    observed = {diagnostic.words(text) for questions in history.values() for text in questions if text}
    variants = {tokens_with_numbers_masked(seq) for seq in observed}
    grams = set().union(*(diagnostic.grams(seq) for seq in observed))
    return history, observed, variants, grams


def checked():
    plan = independent.read(LOCK)
    for path, digest in plan["source_hashes"].items():
        verify(Path(path), digest)
    return plan


def freeze():
    if LOCK.exists():
        return checked()
    previous = independent.checked()
    history, seen, variants, grams = history_keys()
    previous_count = len(seen)
    inventory = []
    source_hashes = {}
    for subject, digest in SOURCES.items():
        path = DATA / f"{subject}.parquet"
        verify(path, digest)
        source_hashes[str(path)] = digest
        rows = pq.read_table(path, columns=["problem", "level", "solution"]).to_pylist()
        inventory.extend((f"{subject}/{index:04d}", subject, row) for index, row in enumerate(rows))
    if len(inventory) != 5000 or len({key for key, _, _ in inventory}) != 5000:
        raise ValueError("Unexpected official MATH test inventory")
    model_spec = independent.checkpoint_sources()
    tokenizers = {
        role: Tokenizer.from_file(str(Path(arm["path"]) / "tokenizer.json"))
        for role, arm in model_spec.items()
    }
    canonical = tokenizers["code31"]
    aliases = set(previous["reserved_aliases"])
    settings = independent.read(diagnostic.LOCK)["archived_code_settings"]["config"]
    cases, rejected, questions_by_level = [], Counter(), Counter()
    for key, subject, item in sorted(
        inventory, key=lambda item: sha256(f"{SALT}/{item[0]}".encode()).digest()
    ):
        if item["level"] not in {f"Level {level}" for level in LEVELS}:
            rejected["other_difficulty"] += 1
            continue
        level = int(item["level"].split()[-1])
        if questions_by_level[level] == PER_LEVEL:
            rejected["quota_already_filled"] += 1
            continue
        question = item["problem"]
        seq = diagnostic.words(question)
        shape, pieces = tokens_with_numbers_masked(seq), diagnostic.grams(seq)
        if seq in seen or shape in variants or pieces & grams:
            rejected["historical_or_within_cohort_overlap"] += 1
            continue
        answer = gold(item["solution"])
        if answer is None:
            rejected["outside_rational_answer_scope"] += 1
            continue
        text = prompt({"task": "gsm_diag", "question": question}, settings)[0]
        ids = canonical.encode(text, add_special_tokens=False).ids
        if aliases.intersection(ids) or any(
            t.encode(text, add_special_tokens=False).ids != ids for t in tokenizers.values()
        ):
            raise ValueError(f"Mismatched prompt token IDs on {key}")
        cases.append(
            {
                "id": key,
                "question": question,
                "subject": subject,
                "level": level,
                "gold": str(answer),
                "prompt": text,
                "input_ids": ids,
            }
        )
        questions_by_level[level] += 1
        seen.add(seq)
        variants.add(shape)
        grams.update(pieces)
    if questions_by_level != Counter({level: PER_LEVEL for level in LEVELS}):
        raise ValueError(f"Insufficient frozen hard cases: {questions_by_level} and {rejected}")
    parts = {
        Path(__file__),
        Path(independent.__file__),
        independent.LOCK,
        diagnostic.LOCK,
        independent.REPORT / "scores.json",
        Path(diagnostic.__file__),
        *history,
        Path("scripts/eval_math_delta_gsm1k.py"),
        Path("scripts/math_rollout_transfer.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path("src/drydistill/generation_report.py"),
        *(Path(arm["receipt"]) for arm in model_spec.values()),
        *(
            Path(arm["path"]) / file
            for arm in model_spec.values()
            for file in ("config.json", "tokenizer.json")
        ),
    }
    source_hashes.update({str(path): sha(path) for path in sorted(parts)})
    needed = max(len(case["input_ids"]) for case in cases) + CAP
    plan = {
        "dataset_revision": REVISION,
        "salt": SALT,
        "historical_questions": previous_count,
        "rejections_and_unneeded_rows": rejected,
        "levels": questions_by_level,
        "models": model_spec,
        "tokenizer": previous["tokenizer"],
        "reserved_aliases": previous["reserved_aliases"],
        "stops": previous["stops"],
        "batch": BATCH,
        "context": (needed + 63) // 64 * 64,
        "max_new_tokens": CAP,
        "source_hashes": source_hashes,
        "cohort": cases,
        "primary": "Last explicitly declared exact rational answer and a generated terminal token within the cap",
        "secondary": "Same explicit answer without requiring EOS, and strict mathematical scores equally weighted with the fixed previous LBPP cohort",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print(sha(LOCK), questions_by_level, rejected, "context", plan["context"], flush=True)
    return plan


@torch.inference_mode()
def run(role, device):
    plan = checked()
    path = RAW / f"{role}.json"
    if path.exists():
        raise FileExistsError(path)
    arm = plan["models"][role]
    folder = Path(arm["path"])
    for shard, digest in arm["shards"].items():
        verify(folder / shard, digest)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    model, loading = AutoModelForCausalLM.from_pretrained(
        folder,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
        device_map={"": device},
        output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Native reload mismatch for {role}")
    if sum(param.numel() for param in model.parameters()) != independent.PARAMETERS:
        raise ValueError("Physical parameter mismatch")
    model.eval()
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    witness = WitnessTokenizer(tokenizer)
    cap = plan["max_new_tokens"]
    inputs = [(case, case["input_ids"], cap) for case in plan["cohort"]]
    rows = []
    started = monotonic()
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
        preflight = decoder.verify(inputs[0][1][:48])
        if not all(preflight["top1"]):
            raise ValueError(f"Decoder preflight failed for {role}")
        print(role, "ready", len(inputs), preflight, flush=True)
        for case, text, length, finish in decoder.generate(
            inputs, plan["stops"], witness, lambda _r, _t: False
        ):
            ids = list(witness.ids)
            if len(ids) != length or text != tokenizer.decode(ids, skip_special_tokens=False):
                raise ValueError("Generated IDs differ from decoded trajectory")
            rows.append({"id": case["id"], "generated": ids, "text": text, "finish": finish})
            if len(rows) % 16 == 0:
                print(role, len(rows), len(inputs), round(monotonic() - started, 1), flush=True)
    if Counter(row["id"] for row in rows) != Counter(case["id"] for case in plan["cohort"]):
        raise ValueError("Generated coverage differs from frozen plan")
    RAW.mkdir(parents=True, exist_ok=True)
    write_json(
        path,
        {
            "protocol_sha256": sha(LOCK),
            "model": arm,
            "role": role,
            "device": device,
            "preflight": preflight,
            "wall_seconds": monotonic() - started,
            "rows": rows,
        },
    )
    print(path, sha(path), flush=True)


def score_role(plan, role):
    path = RAW / f"{role}.json"
    raw = independent.read(path)
    verify(LOCK, raw["protocol_sha256"])
    if raw["role"] != role or raw["model"] != plan["models"][role] or not all(raw["preflight"]["top1"]):
        raise ValueError(f"Mismatched native run receipt for {role}")
    rows = {r["id"]: r for r in raw["rows"]}
    if len(rows) != len(raw["rows"]) or set(rows) != {case["id"] for case in plan["cohort"]}:
        raise ValueError("Incorrect set of frozen IDs")
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    stops, aliases = set(plan["stops"]), set(plan["reserved_aliases"])
    scores = []
    for case in plan["cohort"]:
        row = rows[case["id"]]
        ids, text, finish = row["generated"], row["text"], row["finish"]
        if (
            finish not in {"length", "eos"}
            or (len(ids) == plan["max_new_tokens"]) != (finish == "length")
            or len(ids) > plan["max_new_tokens"]
            or stops.intersection(ids)
            or tokenizer.decode(ids, skip_special_tokens=False) != text
        ):
            raise ValueError(f"Invalid generation record at {row['id']}")
        found = final_rational(text)
        correct = found == Fraction(case["gold"])
        scores.append(
            {
                "id": case["id"],
                "level": case["level"],
                "declared": str(found) if found is not None else None,
                "strict": int(correct and finish == "eos"),
                "explicit": int(correct),
                "finish": finish,
                "tokens": len(ids),
                "reserved_alias_uses": sum(i in aliases for i in ids),
            }
        )
    return scores, sha(path)


def report():
    plan = checked()
    roles = independent.ROLES
    results = {role: score_role(plan, role) for role in roles}
    rows = [results[role][0] for role in roles]
    strict = np.array([[row["strict"] for row in arm] for arm in rows], dtype=float)
    explicit = np.array([[row["explicit"] for row in arm] for arm in rows], dtype=float)
    previous = independent.read(independent.REPORT / "scores.json")
    old_code = np.array(
        [[row["primary"] for row in previous["per_item"][role]["code"]] for role in roles], dtype=float
    )
    tables = {
        "strict_math": independent.comparison({"math": strict})["math"],
        "explicit_math": independent.comparison({"math": explicit})["math"],
        "strict_math_with_previously_scored_lbpp": independent.comparison({"math": strict, "code": old_code})[
            "specialty"
        ],
        "strict_counts_by_level": {
            str(level): dict(
                zip(
                    roles,
                    strict[:, [r["level"] == level for r in rows[0]]].sum(1).astype(int).tolist(),
                    strict=True,
                )
            )
            for level in LEVELS
        },
    }
    write_json(
        REPORT / "scores.json",
        {
            "protocol_sha256": sha(LOCK),
            "raw_sha256": {role: results[role][1] for role in roles},
            "tables": tables,
            "per_item": {role: results[role][0] for role in roles},
        },
    )
    print(json.dumps(tables, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    parser.add_argument("--role", choices=independent.ROLES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        if args.role is None:
            parser.error("run requires --role")
        run(args.role, args.device)
    else:
        report()
