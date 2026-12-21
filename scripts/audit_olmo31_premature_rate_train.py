"""Audit independent premature arithmetic answers and terminal-only counterfactuals."""

import argparse
import operator
import re
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_older_math_teacher_train as older
from scripts import audit_olmo31_rational_branch_scout as previous
from scripts import eval_olmo31_fusion_hard_math as hard
from scripts import eval_olmo31_fusion_independent_domains as independent
from scripts import math_code_revision_diagnostic as diag
from scripts.eval_math_delta_gsm1k import tokens_with_numbers_masked
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_natural_finalization import events
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = independent.PARENT / "premature_rate_train"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_premature_rate_train")
LOCK, OUT = REPORT / "protocol.json", REPORT / "scores.json"
ROLES = ("code31", "math31")
BATCH, CAP, EARLY, COUNT = 12, 1024, 32, 36
SALT = "drydistill/olmo31/premature-rate/train-only/20261219/v1"
MARKS = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
BIN = re.compile(r"\s*(\d+)\s*([+*/-])\s*(\d+)\s*")
ID = re.compile(r'(?:"(?:gsm8k-author-train-|author-train-|gsm-train-))(\d+)"')
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
read = independent.read


def equations(solution):
    result = []
    for lhs, rhs in MARKS.findall(solution):
        a = BIN.fullmatch(lhs.replace(",", ""))
        b = rhs.replace(",", "").strip()
        if a is None or not b.isdecimal():
            continue
        x, op, y, z = int(a[1]), a[2], int(a[3]), int(b)
        if min(x, y, z) < 1 or OPS[op](Fraction(x), Fraction(y)) != z:
            continue
        result.append((x, op, y, z))
    return result


def structure(eqs, gold):
    # Positive net amount used as a factor in the multiplication yielding the gold answer.
    # Prefer two connected deductions, then one deduction with a connected predecessor.
    if len(eqs) < 3:
        return None
    patterns = []
    for i, (x, op, y, z) in enumerate(eqs):
        if op != "*" or z != gold:
            continue
        for j, (u, sign, v, net) in enumerate(eqs[:i]):
            if sign != "-" or net not in (x, y):
                continue
            tier = 2
            for a, earlier, b, output in eqs[:j]:
                if output in (u, v):
                    tier = min(tier, 0 if earlier == "-" else 1)
            patterns.append((tier, j, i))
    return min(patterns) if patterns else None


def checked():
    p = read(LOCK)
    for filename, digest in p["sources"].items():
        verify(Path(filename), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    if OUT.exists() or WORK.exists():
        raise ValueError("New output appeared before the fitting-only task design was frozen")
    p, _ = older.seed_cases()
    verify(older.seed.TRAIN, older.seed.TRAIN_SHA)
    source = independent.jsonl(older.seed.TRAIN)
    known = independent.history()
    known.pop(older.seed.TRAIN, None)
    mirror = Path("data/diagnostics/math.parquet")
    stored_questions = pq.read_table(mirror, columns=["question"])["question"].to_pylist()
    if stored_questions != [r["question"] for r in source]:
        raise ValueError("The local full train mirror did not match the official author train inventory")
    known.pop(mirror, None)
    verify(independent.math500.DATA, independent.math500.DATA_SHA256)
    known[independent.math500.DATA] = [r["problem"] for r in independent.jsonl(independent.math500.DATA)]
    frozen_ids = {3649, *(int(c["row"]["id"].removeprefix("author-train-")) for c in p["cohort"]["pool"])}
    for file in sorted(independent.REPORTS.rglob("*.json")):
        if file in known or not any(t in file.stem for t in ("lock", "protocol", "plan", "selection")):
            continue
        ids = {int(m) for m in ID.findall(file.read_text())}
        if ids:
            known[file] = []
            frozen_ids.update(ids)
    for file in known:
        if file.suffix == ".json" and file.is_file():
            frozen_ids.update(int(m) for m in ID.findall(file.read_text()))
    seen = {diag.words(question) for text in known.values() for question in text if question}
    shapes = {tokens_with_numbers_masked(w) for w in seen}
    grams = set().union(*(diag.grams(w) for w in seen))
    historical = len(seen)
    model_specs = independent.checkpoint_sources()
    models = {role: model_specs[role] for role in ROLES}
    code, math = (Tokenizer.from_file(str(Path(models[r]["path"]) / "tokenizer.json")) for r in ROLES)
    vocab = code.get_vocab_size()
    aliases = [i for i in range(vocab) if code.id_to_token(i) != math.id_to_token(i)]
    if (
        vocab != 100_278
        or math.get_vocab_size() != vocab
        or len(aliases) != 11
        or set(aliases).intersection(p["settings"]["stops"])
    ):
        raise ValueError("Unexpected native special-token compatibility")
    raw, counts, by_tier = [], Counter(), Counter()
    for i, row in enumerate(source):
        if i in frozen_ids:
            continue
        raw_gold = row["answer"].rsplit("#### ", 1)[-1].strip().replace(",", "")
        if not raw_gold.isdecimal():
            continue
        eqs = equations(row["answer"])
        key = structure(eqs, int(raw_gold))
        if key is not None:
            raw.append((i, row, raw_gold, eqs, key))
            by_tier[key[0]] += 1
    cases = []
    for i, row, gold, eqs, (tier, net, final) in sorted(
        raw, key=lambda entry: (entry[4][0], sha256(f"{SALT}/{entry[0]}".encode()).digest())
    ):
        words = diag.words(row["question"])
        form, pieces = tokens_with_numbers_masked(words), diag.grams(words)
        if words in seen or form in shapes or pieces & grams:
            counts["duplicate"] += 1
            continue
        item = {"id": f"author-train-{i}", "question": row["question"], "answer": gold, "task": "gsm_diag"}
        text = prompt(item, p["settings"])[0]
        ids = code.encode(text, add_special_tokens=False).ids
        if len(ids) > 192:
            counts["length"] += 1
            continue
        if ids != math.encode(text, add_special_tokens=False).ids or set(ids).intersection(aliases):
            raise ValueError(f"Prompt maps differently for {i}")
        cases.append(
            item
            | {
                "input_ids": ids,
                "prompt": text,
                "gold": gold,
                "tier": tier,
                "normalized_question_sha256": sha256(" ".join(words).encode()).hexdigest(),
                "reference_equations": eqs,
                "reference_net_index": net,
                "reference_final_index": final,
            }
        )
        seen.add(words)
        shapes.add(form)
        grams.update(pieces)
        if len(cases) == COUNT:
            break
    if len(cases) != COUNT:
        raise ValueError(f"Only {len(cases)} matched fresh cases: {by_tier} and {counts}")
    max_context = max(len(c["input_ids"]) for c in cases) + CAP
    paths = {
        *known,
        Path(__file__),
        older.seed.TRAIN,
        mirror,
        older.seed.LOCK,
        Path(hard.__file__),
        Path(diag.__file__),
        Path(independent.__file__),
        Path(previous.__file__),
        Path(native.__file__),
        Path("scripts/math_natural_finalization.py"),
        Path("scripts/math_rollout_transfer.py"),
        Path("scripts/compression_nll.py"),
        Path("scripts/eval_math_delta_gsm1k.py"),
        *(Path("src/drydistill") / f for f in ("generation.py", "olmo_decode.py", "olmo_rope.py")),
        *(Path(m["receipt"]) for m in models.values()),
        *(Path(m["path"]) / f for m in models.values() for f in ("tokenizer.json", "config.json")),
    }
    lock = {
        "sources": {str(f): sha(f) for f in sorted(paths)},
        "cases": cases,
        "models": models,
        "batch": BATCH,
        "cap": CAP,
        "context": ((max_context + 63) // 64) * 64,
        "stops": p["settings"]["stops"],
        "device": previous.DEVICE,
        "reserved_aliases": aliases,
        "early_cutoff": EARLY,
        "prior_question_count": historical,
        "identical_full_train_mirror_not_used_as_historical_evaluation": str(mirror),
        "excluded_author_train_ids": sorted(frozen_ids),
        "pre_dedup_by_tier": dict(by_tier),
        "selected_by_tier": dict(Counter(c["tier"] for c in cases)),
        "rejected": dict(counts),
        "salt": SALT,
        "author_train_revision": p["discovery_train_source_revision"],
        "scope": "Author-train only. Diagnose separately exact content, real EOS, and wrong explicit premature EOS. "
        "For all Code answers that naturally EOS with a wrong explicit value at fewer than 32 emitted tokens, "
        "rerun the same full native schedule and only replace a selected row's terminal argmax before 32 with the highest nonterminal. "
        "First forced position and full original generated prefix must match archived native Code, otherwise exclude from attribution. "
        "32 emitted minimum applies to these diagnostic rows only, with shared 1024 cap. No training or model writeback. 3649 excluded.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    print(
        "premature author-train lock",
        sha(LOCK),
        len(cases),
        lock["selected_by_tier"],
        "prompt tokens",
        sum(len(c["input_ids"]) for c in cases),
        flush=True,
    )
    return lock


def score(case, tok, generated, finish):
    text = tok.decode(generated, skip_special_tokens=False)
    value = hard.final_rational(text)
    exact = value == Fraction(case["gold"])
    return {
        "id": case["id"],
        "tokens": generated,
        "text": text,
        "finish": finish,
        "answer": str(value) if value is not None else None,
        "exact": exact,
        "strict": exact and finish == "eos",
        "premature_wrong": value is not None and not exact and finish == "eos" and len(generated) < EARLY,
        "gold_events": events(text, case["gold"]),
    }


def iterate(p, dec, tok):
    inputs = [(c, c["input_ids"], p["cap"]) for c in p["cases"]]
    witness = WitnessTokenizer(tok)
    outputs = []
    for case, text, count, finish in dec.generate(inputs, p["stops"], witness, lambda _r, _t: False):
        generated = list(witness.ids)
        if (
            len(generated) != count
            or tok.decode(generated, skip_special_tokens=False) != text
            or finish not in {"eos", "length"}
            or (count == p["cap"]) != (finish == "length")
        ):
            raise ValueError("Invalid native generation record")
        outputs.append(score(case, tok, generated, finish))
        if len(outputs) % 8 == 0:
            print("native coverage", len(outputs), len(inputs), flush=True)
    if Counter(r["id"] for r in outputs) != Counter(c["id"] for c in p["cases"]):
        raise ValueError("Incomplete or divergent paired question coverage")
    return outputs


@torch.inference_mode()
def run(role):
    p = checked()
    path = WORK / f"{role}.json"
    if path.exists():
        verify(LOCK, read(path)["protocol_sha256"])
        return
    model, tok = previous.model_for(p, role)
    start = monotonic()
    with decoder_layer_rope():
        dec = Decoder(model, batch=p["batch"], context=p["context"])
        preflight = dec.verify(p["cases"][0]["input_ids"][:48])
        if not all(preflight["top1"]):
            raise ValueError("Native decode parity check failed")
        print("native ready", role, preflight, flush=True)
        rows = iterate(p, dec, tok)
    write_json(
        path,
        {
            "protocol_sha256": sha(LOCK),
            "role": role,
            "model": p["models"][role],
            "preflight": preflight,
            "rows": rows,
            "seconds_decode_with_setup": monotonic() - start,
        },
    )
    print("native archive", role, sha(path), flush=True)


def delay_terminals(p, dec, tape, tok, eligible):
    indexed = {tuple(c["input_ids"]): c["id"] for c in p["cases"]}
    slots = {}
    changes = {uid: [] for uid in eligible}
    orig_prefill, orig_step = dec.prefill, dec.step

    def suppress(values, uid, position, before):
        if uid not in eligible or position >= p["early_cutoff"] or before not in p["stops"]:
            return before
        if int(values.argmax()) != before:
            raise ValueError("Suppression did not operate on the original native top token")
        remaining = values.clone()
        remaining[p["stops"]] = -torch.inf
        after = int(remaining.argmax())
        changes[uid].append(
            {
                "position": position,
                "eos_token": before,
                "alternative": after,
                "eos_minus_alternative": float(values[before].float() - values[after].float()),
            }
        )
        return after

    def prefill(sequences, assigned):
        logits = orig_prefill(sequences, assigned)
        for r, (seq, slot) in enumerate(zip(sequences, assigned, strict=True)):
            uid = indexed[tuple(seq)]
            slots[slot] = (uid, len(seq))
            if uid in eligible:
                before = int(logits[r].argmax())
                if suppress(logits[r], uid, 0, before) != before:
                    logits[r, p["stops"]] = -torch.inf
        return logits

    def step(tokens, lengths):
        chosen = orig_step(tokens, lengths)
        for slot, (uid, start) in slots.items():
            if lengths[slot] >= start and chosen[slot] in p["stops"]:
                chosen[slot] = suppress(tape["logits"][slot], uid, lengths[slot] - start + 1, chosen[slot])
        return chosen

    with patch.object(dec, "prefill", prefill), patch.object(dec, "step", step):
        rows = iterate(p, dec, tok)
    return {r["id"]: r for r in rows if r["id"] in eligible}, changes


def comparisons(p, raw):
    data = {m: {r["id"]: r for r in x["rows"]} for m, x in raw.items()}
    expected = {c["id"] for c in p["cases"]}
    if any(arm.keys() != expected or len(raw[m]["rows"]) != len(expected) for m, arm in data.items()):
        raise ValueError("Result IDs do not align with the full frozen cohort")
    comparisons = {}
    take = np.random.default_rng(20261219).integers(len(expected), size=(10000, len(expected)))
    for key in ("exact", "strict", "premature_wrong"):
        a, b = (np.array([data[m][c["id"]][key] for c in p["cases"]], dtype=np.int8) for m in ROLES)
        delta = b - a
        comparisons[key] = {
            "code31": int(a.sum()),
            "math31": int(b.sum()),
            "either": int(np.maximum(a, b).sum()),
            "code_only": int((delta < 0).sum()),
            "math_only": int((delta > 0).sum()),
            "math_minus_code_95_ci_pp": np.quantile(delta[take].mean(1) * 100, (0.025, 0.975)).tolist(),
        }
    return data, comparisons


@torch.inference_mode()
def report():
    p = checked()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    raw = {role: read(WORK / f"{role}.json") for role in ROLES}
    for role, r in raw.items():
        verify(LOCK, r["protocol_sha256"])
        if r["role"] != role or r["model"] != p["models"][role] or not all(r["preflight"]["top1"]):
            raise ValueError("Native model receipt changed")
    rows, tables = comparisons(p, raw)
    code, math = (rows[role] for role in ROLES)
    eligible = {uid for uid, r in code.items() if r["premature_wrong"]}
    print("paired baselines", tables, "code premature wrong", sorted(eligible), flush=True)
    effect = []
    if eligible:
        model, tok = previous.model_for(p, "code31")
        with decoder_layer_rope():
            decoder, tape = native.graph_decoder(model, p)
            replay, changes = delay_terminals(p, decoder, tape, tok, eligible)
        for c in p["cases"]:
            uid = c["id"]
            if uid not in eligible:
                continue
            before, after = code[uid], replay[uid]
            attempts = changes[uid]
            valid = bool(
                attempts
                and attempts[0]["position"] == len(before["tokens"])
                and before["tokens"] == after["tokens"][: len(before["tokens"])]
            )
            effect.append(
                {
                    "id": uid,
                    "prefix_exact_until_original_eos": valid,
                    "original": before,
                    "delayed_only": after,
                    "math": math[uid],
                    "suppressed_eos": attempts,
                }
            )
    math_only = []
    for c in p["cases"]:
        uid = c["id"]
        a, b = code[uid], math[uid]
        if not (b["exact"] and not a["exact"] or b["strict"] and not a["strict"]):
            continue
        i = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None)
        math_only.append(
            {
                "id": uid,
                "code31_premature_wrong": a["premature_wrong"],
                "first_difference": i,
                "code31_gold_events": a["gold_events"],
                "math31_gold_events": b["gold_events"],
                "math31_strict": b["strict"],
                "code31_answer": a["answer"],
                "math31_answer": b["answer"],
            }
        )
    amp = {
        m: {
            "finishes": dict(Counter(r["finish"] for r in arm.values())),
            "generated_tokens": sum(len(r["tokens"]) for r in arm.values()),
        }
        for m, arm in rows.items()
    }
    write_json(
        OUT,
        {
            "protocol_sha256": sha(LOCK),
            "raw_sha256": {m: sha(WORK / f"{m}.json") for m in ROLES},
            "scores": tables,
            "arm_counts": amp,
            "math_exclusive_items": math_only,
            "terminal_only_results": effect,
            "prompt_tokens_per_arm": sum(len(c["input_ids"]) for c in p["cases"]),
            "eligible_premature_cases": len(eligible),
            "independent_prefix_valid": sum(r["prefix_exact_until_original_eos"] for r in effect),
            "valid_correct_terminal_interventions": sum(
                r["prefix_exact_until_original_eos"] and r["delayed_only"]["strict"] for r in effect
            ),
        },
    )
    print(
        "premature rate scout sealed",
        sha(OUT),
        "valid correct delays",
        sum(r["prefix_exact_until_original_eos"] and r["delayed_only"]["strict"] for r in effect),
        flush=True,
    )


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
