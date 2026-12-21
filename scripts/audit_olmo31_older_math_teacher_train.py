"""Run the original OLMo Math teacher on a frozen GSM8K-author-train comparison."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt
from scripts import code31_intermediate_repair as seed
from scripts import eval_olmo31_fusion_hard_math as hard
from scripts import eval_olmo31_fusion_independent_domains as independent
from scripts import math_counterfactual_protocol as counter
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_natural_finalization import events

REPORT = independent.PARENT / "older_math_teacher_train"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_older_math_teacher_train")
LOCK, RAW, OUT = REPORT / "protocol.json", WORK / "old_math.json", REPORT / "scores.json"
CODE_RAW = seed.WORK / "discovery_olmo-code31.json"
NEW_MATH_RAW = seed.WORK / "discovery_olmo-math31.json"
MODEL_PATH = Path("data/models/olmo-math")
DEVICE = "cuda:0"
ROLES = ("code31", "old_math")
OLD_REV = "dee26a4074b88215cd1326472e1ab14d0259d892"
CODE_REV = "1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90"
CARDS = {
    WORK / "old_math_card.md": "fff803fcf3e130e3da8b8471cfd73c43d301e58fe4eddf71a101f9156cd0d091",
    WORK / "code31_card.md": "8a8755d3d82105b86d9c350941b5552e2db464aa0d409d148f803f36ba125a36",
}
read = independent.read


def checked():
    p = read(LOCK)
    for path, digest in p["sources"].items():
        verify(Path(path), digest)
    return p


def seed_cases():
    p = read(seed.LOCK)
    return p, p["cohort"]["pool"] + p["cohort"]["guard"]


def rows_with_source(path, role, ids):
    x = read(path)
    verify(seed.LOCK, x["lock_sha256"])
    verify(seed.receipt(role), x["checkpoint_sha256"])
    if (
        x["parameters"] != independent.PARAMETERS
        or not all(x["preflight"]["top1"])
        or Counter(r["id"] for r in x["rows"]) != Counter(ids)
    ):
        raise ValueError(f"Archived native provenance does not match for {role}")
    return x["rows"]


def freeze():
    if LOCK.exists():
        return checked()
    if RAW.exists() or OUT.exists():
        raise ValueError("Outcomes exist before the new comparison was frozen")
    p, cases = seed_cases()
    ids = [c["row"]["id"] for c in cases]
    pool, guard = p["cohort"]["pool"], p["cohort"]["guard"]
    if (
        len(pool) != 72
        or len(guard) != 8
        or p["settings"]["batch_size"] != 24
        or p["settings"]["cache_length"] != 896
    ):
        raise ValueError("Unexpected original discovery inventory")
    if any(c["limit"] != 512 or c["row"]["task"] != "gsm_diag" for c in pool):
        raise ValueError("Expected the 72 author GSM8K train problems")
    original = rows_with_source(CODE_RAW, seed.CODE, ids)
    code_by_id = {r["id"]: r for r in original}
    source = independent.jsonl(seed.TRAIN)
    verify(seed.TRAIN, seed.TRAIN_SHA)
    for case in pool:
        r = case["row"]
        i = int(r["id"].removeprefix("author-train-"))
        ref = source[i]
        if r["question"] != ref["question"] or Fraction(r["answer"].replace(",", "")) != Fraction(
            ref["answer"].rsplit("#### ", 1)[-1].strip().replace(",", "")
        ):
            raise ValueError(f"Row is not the registered original author-train item: {r['id']}")
    old = read(MODEL_PATH / "source.json")
    code_parent = seed.receipt(seed.CODE)
    code = read(code_parent)
    if old["revision"] != OLD_REV or code["revision"] != CODE_REV:
        raise ValueError("Unexpected locally available model identity")
    for card, digest in CARDS.items():
        verify(card, digest)
        if "base_model:\n- allenai/Olmo-3-1025-7B\n" not in card.read_text():
            raise ValueError("Missing official same-base evidence")
    shards = {
        r["path"]: r["lfs"]["oid"]
        for r in old["entries"]
        if r["path"].endswith(".safetensors") and r.get("lfs")
    }
    if len(shards) != 3:
        raise ValueError("Expected three official immutable shards")
    tokenizer = Path(p["settings"]["tokenizer"])
    old_tok = Tokenizer.from_file(str(tokenizer))
    code_tok = Tokenizer.from_file(str(code_parent.parent / "tokenizer.json"))
    n_vocab = old_tok.get_vocab_size()
    aliases = [i for i in range(n_vocab) if old_tok.id_to_token(i) != code_tok.id_to_token(i)]
    if (
        n_vocab != 100_278
        or code_tok.get_vocab_size() != n_vocab
        or aliases
        or set(aliases).intersection(p["settings"]["stops"])
    ):
        raise ValueError("Unexpected tokenizer alias or terminal IDs")
    for case in cases:
        r = case["row"]
        text = prompt(r, p["settings"])[0]
        ids = case["input"]
        continuation = code_by_id[r["id"]]
        if any(tok.encode(text, add_special_tokens=False).ids != ids for tok in (old_tok, code_tok)) or set(
            aliases
        ).intersection(ids):
            raise ValueError(f"Teacher native input does not match the frozen prompt: {r['id']}")
        if old_tok.decode(continuation["generated"], skip_special_tokens=False) != continuation["text"]:
            raise ValueError("Archived Code output did not decode with the original shared tokenizer")
        if (
            any(i in aliases for i in continuation["generated"])
            or code_tok.decode(continuation["generated"], skip_special_tokens=False) != continuation["text"]
        ):
            raise ValueError("Archived Code output has ambiguous native alias semantics")
    for path, digest in p["inputs"].items():
        if path.startswith("src/") or path in (
            str(Path(counter.__file__)),
            "scripts/math_counterfactual_protocol.py",
        ):
            verify(Path(path), digest)
    new_math_expected = [c["row"]["id"] for c in pool if not seed.whole(code_by_id[c["row"]["id"]])]
    rows_with_source(NEW_MATH_RAW, seed.MATH, new_math_expected)
    paths = {
        Path(__file__),
        seed.LOCK,
        CODE_RAW,
        NEW_MATH_RAW,
        seed.TRAIN,
        seed.receipt(seed.MATH),
        *CARDS,
        MODEL_PATH / "source.json",
        MODEL_PATH / "config.json",
        code_parent,
        code_parent.parent / "tokenizer.json",
        code_parent.parent / "config.json",
        tokenizer,
        Path(seed.__file__),
        Path(counter.__file__),
        Path(hard.__file__),
        Path("scripts/math_natural_finalization.py"),
        Path("scripts/ifeval_rollout_margin.py"),
        *(Path(path) for path in p["inputs"] if path.startswith("src/")),
    }
    locked = {
        "sources": {str(path): sha(path) for path in sorted(paths)},
        "pool_ids": [c["row"]["id"] for c in pool],
        "scheduled_ids": [c["row"]["id"] for c in cases],
        "math31_archive_ids": new_math_expected,
        "teacher": {"repo": old["repo"], "revision": OLD_REV, "path": str(MODEL_PATH), "shards": shards},
        "prior_code": {"repo": code["repo"], "revision": CODE_REV, "archive": str(CODE_RAW)},
        "common_base": "allenai/Olmo-3-1025-7B",
        "author_data_revision": p["discovery_train_source_revision"],
        "reserved_aliases": aliases,
        "settings": p["settings"],
        "scope": "Entire prior 72-case GSM8K official author-train calibration pool with no outcome-based subset. "
        "Keep all 80 original prompts in native dynamic scheduling; score mathematical 72 only. "
        "Use same 512 cap, BF16 decode, registered terminal IDs and original text handler as frozen Code archive. "
        "Report explicit exact rational, exact with real EOS, bounded length, and archival scorer. "
        "Report Math3.1 only in its archived Code-failure subset and preserve different coverage. "
        "Audit every old-Math-only exact or true EOS success for actual content. No weight edit or new candidate.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, locked)
    print("older math discovery lock", sha(LOCK), len(pool), len(cases), flush=True)
    return locked


@torch.inference_mode()
def run():
    p = checked()
    if RAW.exists():
        verify(LOCK, read(RAW)["protocol_sha256"])
        return
    for name, digest in p["teacher"]["shards"].items():
        verify(MODEL_PATH / name, digest)
    _, cases = seed_cases()
    torch.cuda.set_device(DEVICE)
    torch.manual_seed(p["settings"]["seed"])
    torch.set_num_threads(4)
    start = monotonic()
    print("running old Math in original discovery schedule", len(cases), flush=True)
    model = load_model(MODEL_PATH, DEVICE)
    if sum(w.numel() for w in model.parameters()) != independent.PARAMETERS:
        raise ValueError("Old Math model is not the registered full-size teacher")
    rows, preflight = counter.generate(
        model, cases, Tokenizer.from_file(p["settings"]["tokenizer"]), p["settings"]
    )
    if not all(preflight["top1"]) or Counter(r["id"] for r in rows) != Counter(p["scheduled_ids"]):
        raise ValueError("Native run failed coverage or cache parity")
    write_json(
        RAW,
        {
            "protocol_sha256": sha(LOCK),
            "teacher": p["teacher"],
            "rows": rows,
            "preflight": preflight,
            "seconds_with_load": monotonic() - start,
        },
    )
    print("old Math native archive sealed", sha(RAW), len(rows), flush=True)


def score(row, case):
    predicted = hard.final_rational(row["text"])
    gold = case["answer"]
    exact = predicted == Fraction(gold.replace(",", ""))
    return {
        "answer": str(predicted) if predicted is not None else None,
        "exact": exact,
        "strict": exact and row["finish"] == "eos",
        "archived_number": bool(row["correct"]),
        "original_marker_correct": bool(row["correct"] and row["has_marker"]),
        "finish": row["finish"],
        "tokens": len(row["generated"]),
        "verified_gold_events": events(row["text"], gold),
    }


def compare(a, b, key):
    a, b = np.array([r[key] for r in a], dtype=np.int8), np.array([r[key] for r in b], dtype=np.int8)
    d = b - a
    indices = np.random.default_rng(20261219).integers(len(d), size=(10000, len(d)))
    return {
        "code31": int(a.sum()),
        "old_math": int(b.sum()),
        "either": int(np.maximum(a, b).sum()),
        "code_only": int((d < 0).sum()),
        "old_math_only": int((d > 0).sum()),
        "old_math_minus_code_pp_ci": np.quantile(d[indices].mean(1) * 100, [0.025, 0.975]).tolist(),
    }


def report():
    p = checked()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    old = read(RAW)
    verify(LOCK, old["protocol_sha256"])
    if old["teacher"] != p["teacher"] or set(p["scheduled_ids"]) != {r["id"] for r in old["rows"]}:
        raise ValueError("Old teacher raw receipt changed")
    code = rows_with_source(CODE_RAW, seed.CODE, p["scheduled_ids"])
    new_math = rows_with_source(NEW_MATH_RAW, seed.MATH, p["math31_archive_ids"])
    _, cases = seed_cases()
    cases = {c["row"]["id"]: c["row"] for c in cases if c["row"]["id"] in p["pool_ids"]}
    raw = {
        role: {r["id"]: r for r in records}
        for role, records in zip((*ROLES, "math31_archive"), (code, old["rows"], new_math), strict=True)
    }
    scored = {m: {uid: score(r[uid], c) for uid, c in cases.items() if uid in r} for m, r in raw.items()}
    tables = {
        key: compare(*(list(scored[m].values()) for m in ROLES), key)
        for key in ("exact", "strict", "archived_number", "original_marker_correct")
    }
    subset = p["math31_archive_ids"]
    diagnostics = {
        m: {k: sum(r[uid][k] for uid in subset) for k in ("strict", "exact", "archived_number")}
        for m, r in scored.items()
    }
    complement = []
    for uid in p["pool_ids"]:
        a, b = (scored[m][uid] for m in ROLES)
        if any(b[k] and not a[k] for k in ("exact", "strict")):
            own, other = (raw[m][uid]["generated"] for m in ROLES)
            first = next((i for i, (x, y) in enumerate(zip(own, other)) if x != y), None)
            complement.append({"id": uid, "zero_based_first_difference": first, "code31": a, "old_math": b})
    arm_counts = {
        m: {
            "finish": dict(Counter(r["finish"] for r in d.values())),
            "generated_tokens": sum(r["tokens"] for r in d.values()),
            "scored_rows": len(d),
        }
        for m, d in scored.items()
    }
    write_json(
        OUT,
        {
            "protocol_sha256": sha(LOCK),
            "raw_sha256": {r: sha(f) for r, f in zip(scored, (CODE_RAW, RAW, NEW_MATH_RAW), strict=True)},
            "tables": tables,
            "comparative_math31_code_fail_subset_size": len(subset),
            "subset_scores": diagnostics,
            "arm_counts": arm_counts,
            "old_math_only_items": complement,
            "prompt_tokens_72": sum(len(c["input"]) for c in seed_cases()[0]["cohort"]["pool"]),
            "prompt_tokens_80": sum(len(c["input"]) for c in seed_cases()[1]),
            "per_item": scored,
        },
    )
    print("older Math scout sealed", sha(OUT), tables, arm_counts, diagnostics, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    args = cli.parse_args()
    {"freeze": freeze, "run": run, "report": report}[args.stage]()
