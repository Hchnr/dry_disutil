"""Measure Math3.1-exclusive behavior on new author MATH training examples."""

import argparse
import re
import runpy
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fusion_hard_math as hard
from scripts import eval_olmo31_fusion_independent_domains as independent
from scripts import eval_olmo31_guarded_code_readout as old_guard
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.compression_nll import load_checkpoint
from scripts.eval_math_delta_gsm1k import tokens_with_numbers_masked
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = independent.PARENT / "rational_branch_scout"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_rational_branch_scout")
LOCK, OUT = REPORT / "protocol.json", REPORT / "scores.json"
ROLES = ("math31", "fixed_masked")
AUTHOR_REVISION = "985bdc1696e88e8643f081a0ff4719da39f2ae2a"
AUTHOR_FILES = {
    WORK / "math_equivalence.py": "c4101b1f51a2bb65665194aecd9f761d668c0c248a0350f196c2950e87488527",
    WORK / "math_box_utils.py": "9183a9ea7bce3c126ac33f993d21bf85cffbdb7bab10088216d286699c9e084a",
}
LEVELS, QUOTA, CAP, BATCH = (3, 4, 5), 8, 1536, 12
SALT = "drydistill/olmo31/rational-branch-scout/train-only/20261219/v1"
LATE_MIN, LATE_LIMIT = 32, 8
MATH_ACTION = re.compile(r"[0-9=+*/^%<>−-]")
DEVICE = "cuda:0"
read = independent.read


@lru_cache
def author_functions():
    for path, digest in AUTHOR_FILES.items():
        verify(path, digest)
    return (
        runpy.run_path(str(WORK / "math_box_utils.py"))["last_boxed_only_string"],
        runpy.run_path(str(WORK / "math_equivalence.py"))["is_equiv"],
    )


def author_extract(text):
    last_boxed, _ = author_functions()
    box = last_boxed(text)
    # Literal braces match remove_boxed from the author evaluation script.
    return box[7:-1] if box is not None and box.startswith(chr(92) + "boxed{") and box.endswith("}") else None


def checked():
    p = read(LOCK)
    for filename, digest in p["sources"].items():
        verify(Path(filename), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    if OUT.exists() or any((WORK / f"{role}.json").exists() for role in ROLES):
        raise ValueError("Native outcomes exist before the fitting-only protocol")
    history, seen, shapes, grams = hard.history_keys()
    for subject, digest in hard.SOURCES.items():
        file = hard.DATA / f"{subject}.parquet"
        verify(file, digest)
        questions = pq.read_table(file, columns=["problem"])["problem"].to_pylist()
        history[file] = questions
        for question in questions:
            seq = diagnostic.words(question)
            seen.add(seq)
            shapes.add(tokens_with_numbers_masked(seq))
            grams.update(diagnostic.grams(seq))
    historical_count = len(seen)
    train = {}
    for subject, digest in old_guard.MATH_SHA.items():
        path = old_guard.MATH / f"{subject}.parquet"
        verify(path, digest)
        train[subject] = pq.read_table(path, columns=["problem", "solution", "level"]).to_pylist()
    blocked = {row["id"] for row in read(old_guard.LOCK)["cases"]["math"]}
    if len(blocked) != 24:
        raise ValueError("Wrong prior MATH training calibration inventory")
    all_models = independent.checkpoint_sources()
    models = {role: all_models[role] for role in ROLES}
    math, fusion = (Tokenizer.from_file(str(Path(models[role]["path"]) / "tokenizer.json")) for role in ROLES)
    vocab = fusion.get_vocab_size()
    aliases = {i for i in range(vocab) if fusion.id_to_token(i) != math.id_to_token(i)}
    if vocab != 100_278 or math.get_vocab_size() != vocab or len(aliases) != 11:
        raise ValueError("Unexpected tokenizer alias boundary")
    settings = read(diagnostic.LOCK)["archived_code_settings"]["config"]
    stops = settings["stops"]
    if (
        stops != [100257, 100265]
        or aliases.intersection(stops)
        or any(
            read(Path(model["path"]) / "config.json")["eos_token_id"] not in stops
            for model in models.values()
        )
    ):
        raise ValueError("Unexpected natural terminal IDs")
    inventory = [
        (f"math-train-{subject}-{i:04d}", subject, row)
        for subject, rows in train.items()
        for i, row in enumerate(rows)
    ]
    counts, rejected, cases = Counter(), Counter(), []
    for uid, subject, row in sorted(
        inventory, key=lambda item: sha256(f"{SALT}/{item[0]}".encode()).digest()
    ):
        level = int(row["level"].split()[-1])
        group = f"{subject}/{level}"
        if level not in LEVELS or counts[group] == QUOTA:
            continue
        question = row["problem"]
        seq = diagnostic.words(question)
        shape, pieces = tokens_with_numbers_masked(seq), diagnostic.grams(seq)
        if uid in blocked or seq in seen or shape in shapes or pieces & grams:
            rejected["normalized_id_template_or_8gram_overlap"] += 1
            continue
        author_gold = author_extract(row["solution"])
        gold = hard.gold(row["solution"])
        if gold is None or author_gold is None or hard.rational(author_gold) != gold:
            rejected["not_unambiguous_literal_rational"] += 1
            continue
        text = prompt({"task": "gsm_diag", "question": question}, settings)[0]
        ids = fusion.encode(text, add_special_tokens=False).ids
        if len(ids) > 256 or "[asy]" in question or len(seq) < 8:
            rejected["not_standalone_text_or_length"] += 1
            continue
        if math.encode(text, add_special_tokens=False).ids != ids or aliases.intersection(ids):
            raise ValueError(f"Prompt coordinates differ for {uid}")
        seen.add(seq)
        shapes.add(shape)
        grams.update(pieces)
        cases.append(
            {
                "id": uid,
                "question": question,
                "subject": subject,
                "level": level,
                "gold": str(gold),
                "author_gold": author_gold,
                "prompt": text,
                "input_ids": ids,
                "normalized_question_sha256": sha256(" ".join(seq).encode()).hexdigest(),
            }
        )
        counts[group] += 1
    if counts != Counter({f"{s}/{l}": QUOTA for s in train for l in LEVELS}):
        raise ValueError(f"Unexpected cohort counts {counts}")
    paths = {
        *history,
        *AUTHOR_FILES,
        Path(__file__),
        Path(hard.__file__),
        Path(independent.__file__),
        Path(old_guard.__file__),
        old_guard.LOCK,
        Path(diagnostic.__file__),
        diagnostic.LOCK,
        *(old_guard.MATH / f"{s}.parquet" for s in train),
        *(Path(m["receipt"]) for m in models.values()),
        *(Path(m["path"]) / name for m in models.values() for name in ("config.json", "tokenizer.json")),
        Path("scripts/compression_nll.py"),
        Path("scripts/math_rollout_transfer.py"),
        *(Path("src/drydistill") / name for name in ("generation.py", "olmo_decode.py", "olmo_rope.py")),
    }
    needed = CAP + max(len(r["input_ids"]) for r in cases)
    p = {
        "dataset_revision": hard.REVISION,
        "dataset_split": "train",
        "author_scorer_revision": AUTHOR_REVISION,
        "sources": {str(path): sha(path) for path in sorted(paths)},
        "salt": SALT,
        "counts": dict(counts),
        "full_train_inventory": {k: len(v) for k, v in train.items()},
        "historical_normalized_questions": historical_count,
        "earlier_math_train_case_ids": sorted(blocked),
        "rejected": dict(rejected),
        "cases": cases,
        "roles": list(ROLES),
        "models": models,
        "stops": stops,
        "reserved_aliases": sorted(aliases),
        "batch": BATCH,
        "cap": CAP,
        "context": ((needed + 63) // 64) * 64,
        "device": DEVICE,
        "scope": "Author train fitting-only. No weight update or candidate selection. Primary exact explicitly declared rational "
        "and natural terminal, with original author last-box is_equiv reported separately. A controlled late branch requires "
        "Math correct by both strict scores and fusion lacks exact answer. First difference at position >=32, before shared "
        "final declaration, at least one arithmetic-marked candidate token, alias-free prefix, maximum 8 in frozen order. "
        "Same fused weights and remaining budget; forced own must reproduce IDs and finish exactly.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print(
        "fitting-only MATH lock",
        sha(LOCK),
        len(cases),
        counts,
        "prompt tokens",
        sum(len(c["input_ids"]) for c in cases),
        flush=True,
    )
    return p


def model_for(p, role):
    spec = p["models"][role]
    path = Path(spec["path"])
    for name, h in spec["shards"].items():
        verify(path / name, h)
    torch.set_num_threads(4)
    torch.cuda.set_device(DEVICE)
    model = load_checkpoint(path, DEVICE)
    if sum(w.numel() for w in model.parameters()) != independent.PARAMETERS:
        raise ValueError("Incorrect same-size physical checkpoint")
    return model, Tokenizer.from_file(str(path / "tokenizer.json"))


def judge(case, tokenizer, ids, finish):
    text = tokenizer.decode(ids, skip_special_tokens=False)
    answer = hard.final_rational(text)
    recognized = author_extract(text)
    _, is_equiv = author_functions()
    exact = answer == Fraction(case["gold"])
    official = bool(recognized is not None and is_equiv(recognized, case["author_gold"]))
    return {
        "id": case["id"],
        "tokens": ids,
        "text": text,
        "finish": finish,
        "answer": str(answer) if answer is not None else None,
        "author_answer": recognized,
        "exact": exact,
        "strict": exact and finish == "eos",
        "author_exact": official,
        "author_strict": official and finish == "eos",
    }


@torch.inference_mode()
def run(role):
    p = checked()
    path = WORK / f"{role}.json"
    if path.exists():
        verify(LOCK, read(path)["protocol_sha256"])
        return
    start = monotonic()
    model, tok = model_for(p, role)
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
            rows.append(judge(case, tok, ids, finish))
            if len(rows) % 8 == 0:
                print(role, len(rows), len(inputs), round(monotonic() - start, 2), flush=True)
    if Counter(r["id"] for r in rows) != Counter(case["id"] for case in p["cases"]):
        raise ValueError("Native mathematical evaluation has incomplete coverage")
    write_json(
        path,
        {
            "protocol_sha256": sha(LOCK),
            "model": p["models"][role],
            "role": role,
            "preflight": preflight,
            "rows": rows,
            "seconds_with_load": monotonic() - start,
        },
    )
    print(
        role,
        "sealed",
        sha(path),
        {key: sum(r[key] for r in rows) for key in ("strict", "author_strict")},
        flush=True,
    )


def baselines(p):
    coverage = {c["id"] for c in p["cases"]}
    rows = {}
    for role in ROLES:
        raw = read(WORK / f"{role}.json")
        verify(LOCK, raw["protocol_sha256"])
        rows[role] = {row["id"]: row for row in raw["rows"]}
        if (
            raw["role"] != role
            or raw["model"] != p["models"][role]
            or len(raw["rows"]) != len(coverage)
            or rows[role].keys() != coverage
        ):
            raise ValueError("Raw baseline does not match this frozen receipt")
    return rows


def candidates(p, rows, tok):
    details, eligible = [], []
    for c in p["cases"]:
        a, b = (rows[role][c["id"]] for role in ROLES)
        if not a["strict"] or b["strict"]:
            continue
        src, dst = a["tokens"], b["tokens"]
        i = next((i for i, (x, y) in enumerate(zip(src, dst)) if x != y), None)
        clean = i is not None and not set(p["reserved_aliases"]).intersection(src[: i + 1] + dst[: i + 1])
        prefix = "" if i is None else tok.decode(src[:i], skip_special_tokens=False)
        alternatives = (
            [] if i is None else [tok.decode([s[i]], skip_special_tokens=False) for s in (src, dst)]
        )
        declaration = bool(hard.DECLARATION.search(prefix))
        ready = bool(
            i is not None
            and i >= LATE_MIN
            and clean
            and not declaration
            and a["author_strict"]
            and not b["exact"]
            and any(MATH_ACTION.search(text) for text in alternatives)
        )
        details.append(
            {
                "id": c["id"],
                "first_difference": i,
                "alternatives_math_fusion": alternatives,
                "shared_prefix_has_declaration": declaration,
                "clean_ids": clean,
                "math_author_strict": a["author_strict"],
                "fusion_exact_before_eos": b["exact"],
                "replay_eligible": ready,
            }
        )
        if ready and len(eligible) < LATE_LIMIT:
            eligible.append((c, src[: i + 1], dst[: i + 1], b))
    return details, eligible


def replay_arms(p, tok, eligible):
    if not eligible:
        return []
    model, _ = model_for(p, "fixed_masked")
    arms = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=p["batch"], context=p["context"])
        for j in (1, 2):
            witness = WitnessTokenizer(tok)
            prefixes = {row[0]["id"]: row[j] for row in eligible}
            inputs = [
                (c, c["input_ids"] + prefixes[c["id"]], p["cap"] - len(prefixes[c["id"]]))
                for c, *_ in eligible
            ]
            branch = {}
            for case, _text, count, finish in decoder.generate(
                inputs, p["stops"], witness, lambda _c, _t: False
            ):
                ids = list(witness.ids)
                if count != len(ids):
                    raise ValueError("Replay witness length mismatch")
                prefix = prefixes[case["id"]]
                branch[case["id"]] = judge(case, tok, prefix + ids, finish) | {
                    "forced_prefix_tokens": len(prefix),
                    "new_tokens": count,
                    "prefix_only_exact": judge(case, tok, prefix, "prefix")["exact"],
                }
            if branch.keys() != prefixes.keys():
                raise ValueError("Missing controlled replay row")
            arms.append(branch)
    causal = []
    for case, _target_prefix, _own_prefix, original in eligible:
        uid = case["id"]
        target, own = (arm[uid] for arm in arms)
        own_exact = (own["tokens"], own["finish"]) == (original["tokens"], original["finish"])
        causal.append(
            {
                "id": uid,
                "forced_own_exact": own_exact,
                "verified": own_exact
                and target["strict"]
                and target["author_strict"]
                and not target["prefix_only_exact"],
                "target": target,
                "own": own,
            }
        )
    return causal


@torch.inference_mode()
def report():
    p = checked()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    rows = baselines(p)
    path = Path(p["models"]["fixed_masked"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    details, eligible = candidates(p, rows, tok)
    summary = {}
    indices = np.random.default_rng(20261219).integers(len(p["cases"]), size=(10_000, len(p["cases"])))
    for flag in ("exact", "strict", "author_exact", "author_strict"):
        a, b = (np.array([rows[role][c["id"]][flag] for c in p["cases"]], dtype=np.int8) for role in ROLES)
        diff = a - b
        summary[flag] = {
            "math": int(a.sum()),
            "fusion": int(b.sum()),
            "oracle": int(np.maximum(a, b).sum()),
            "math_only": int((diff > 0).sum()),
            "fusion_only": int((diff < 0).sum()),
            "paired_math_minus_fusion_percentile_ci_pp": np.quantile(
                diff[indices].mean(1) * 100, (0.025, 0.975)
            ).tolist(),
        }
    print("native MATH pair", summary, "late branch count", len(eligible), flush=True)
    causal = replay_arms(p, tok, eligible)
    write_json(
        OUT,
        {
            "protocol_sha256": sha(LOCK),
            "raw_sha256": {role: sha(WORK / f"{role}.json") for role in ROLES},
            "scores": summary,
            "math_exclusive_divergences": details,
            "forced_branches": causal,
            "prompt_tokens_per_arm": sum(len(c["input_ids"]) for c in p["cases"]),
            "emitted_tokens": {
                role: sum(len(r["tokens"]) for r in arm.values()) for role, arm in rows.items()
            },
            "finishes": {
                role: dict(Counter(r["finish"] for r in arm.values())) for role, arm in rows.items()
            },
            "alias_uses": {
                role: sum(len(set(r["tokens"]) & set(p["reserved_aliases"])) for r in arm.values())
                for role, arm in rows.items()
            },
        },
    )
    print("scout sealed", sha(OUT), "verified late branches", sum(r["verified"] for r in causal), flush=True)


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
