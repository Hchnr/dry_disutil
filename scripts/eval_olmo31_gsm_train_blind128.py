"""Freeze and run a new GSM8K author-train evaluation to compare fixed physical checkpoints."""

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

from drydistill.generation import prompt
from drydistill.generation import score as archived_score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_premature_rate_train as rate
from scripts import eval_olmo31_fusion_independent_domains as independent
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_natural_finalization import arithmetic
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = rate.REPORT / "blind128"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_gsm_train_blind128")
LOCK, MODELS, OUT = REPORT / "protocol.json", REPORT / "checkpoints.json", REPORT / "scores.json"
DATA = rate.older.seed.TRAIN
REQUIRED_BASELINES = ("code31", "math31", "fixed_masked")
CAP, BATCH = 1024, 24
QUOTAS = {"3": 64, "4_or_more": 64}
TAGS = ("plan", "protocol", "lock", "selection", "manifest", "cohort", "split")
SALT = "drydistill/olmo31/gsm-author-independent-blind128/20261219/v1"
ID = re.compile(r'"(?:gsm(?:8k)?-(?:(?:author|public)-)?train-|author-train-)(\d+)"')
MARKS = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
KNOWN_NUMBERS = frozenset(
    [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
        "million",
        "billion",
    ]
)
read = independent.read


def template(words):
    shape = []
    for word in words:
        if word.isdecimal() or word in KNOWN_NUMBERS:
            if not shape or shape[-1] != "<number>":
                shape.append("<number>")
        else:
            shape.append(word)
    return tuple(shape)


def questions(value):
    if isinstance(value, list):
        for row in value:
            yield from questions(row)
    elif isinstance(value, dict):
        for k, v in value.items():
            if k in ("question", "problem", "prompt", "instruction") and isinstance(v, str):
                yield v
            elif isinstance(v, (dict, list)):
                yield from questions(v)


def author_train():
    verify(DATA, rate.older.seed.TRAIN_SHA)
    return independent.jsonl(DATA)


def history(source):
    known = independent.history()
    mirror = Path("data/diagnostics/math.parquet")
    actual = pq.read_table(mirror, columns=["question"])["question"].to_pylist()
    if actual != [r["question"] for r in source]:
        raise ValueError("The local full train parquet is not the exact author-train mirror")
    # Exclude previous uses, not the full train inventory available for this evaluation.
    known.pop(DATA, None)
    known.pop(mirror, None)
    files = {*known, mirror, DATA}
    ids = {3649, 1767, 1115, 7421}
    for root in (Path("configs"), independent.REPORTS):
        for path in sorted(root.rglob("*.json")):
            if REPORT in path.parents or not any(tag in path.stem for tag in TAGS):
                continue
            text = path.read_text()
            subjects = sorted({int(x) for x in ID.findall(text)})
            if subjects:
                ids.update(subjects)
                files.add(path)
            if path not in known:
                q = list(questions(json.loads(text)))
                if q:
                    known[path] = q
                    files.add(path)
    if any(i >= len(source) for i in ids):
        raise ValueError("Prior author-train ID outside upstream inventory")
    texts = [q for qs in known.values() for q in qs if q]
    texts.extend(source[i]["question"] for i in ids)
    canonical = {rate.diag.words(q) for q in texts}
    normalized = {template(words) for words in canonical}
    grams = set().union(*(rate.diag.grams(w) for w in canonical))
    template_grams = set().union(*(rate.diag.grams(w) for w in normalized))
    return files, ids, canonical, normalized, grams, template_grams


def verified_steps(solution):
    equations = {}
    for lhs, rhs in MARKS.findall(solution):
        expr = "".join(lhs.split()).translate(str.maketrans({"×": "*", "÷": "/", "−": "-", ",": ""}))
        answer = rhs.strip().replace(",", "").lstrip("$")
        try:
            target = Fraction(answer)
        except (ValueError, ZeroDivisionError):
            continue
        if any(op in expr for op in ("+", "-", "*", "/")) and arithmetic(expr) == target:
            equations[expr] = str(target)
    return equations


def checked():
    p = read(LOCK)
    for path, digest in p["sources"].items():
        verify(Path(path), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    if MODELS.exists() or WORK.exists() or OUT.exists():
        raise ValueError("The evaluation lock must precede checkpoint registration and inference")
    source = author_train()
    files, blocked, seen, shapes, grams, masked = history(source)
    old = rate.older.seed_cases()[0]
    settings = old["settings"]
    tokenizer_path = Path(settings["tokenizer"])
    tok = Tokenizer.from_file(str(tokenizer_path))
    metadata = {"blocked_ids": len(blocked), "known_normalized_questions": len(seen)}
    cases, counts, rejected = [], Counter(), Counter()
    rankings = sorted(range(len(source)), key=lambda i: sha256(f"{SALT}/{i}".encode()).digest())
    for i in rankings:
        if i in blocked:
            rejected["previous_author_id"] += 1
            continue
        raw = source[i]
        reference, mark, gold = raw["answer"].rpartition("####")
        gold = gold.strip().replace(",", "").lstrip("$")
        try:
            value = Fraction(gold)
        except (ValueError, ZeroDivisionError):
            rejected["final_answer_syntax"] += 1
            continue
        steps = verified_steps(reference)
        if not mark or len(steps) < 3:
            rejected["fewer_than_three_verified_steps"] += 1
            continue
        tier = "3" if len(steps) == 3 else "4_or_more"
        if counts[tier] >= QUOTAS[tier]:
            continue
        question = raw["question"]
        w = rate.diag.words(question)
        shape = template(w)
        chunks, masked_chunks = rate.diag.grams(w), rate.diag.grams(shape)
        if w in seen or shape in shapes or chunks & grams or masked_chunks & masked:
            rejected["historical_or_within_set_template"] += 1
            continue
        row = {
            "id": f"gsm8k-author-train-{i}",
            "author_row_index": i,
            "question": question,
            "answer": gold,
            "task": "gsm_diag",
        }
        text = prompt(row, settings)[0]
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) > 192 or set(ids).intersection(settings["stops"]):
            rejected["prompt_length_or_reserved_token"] += 1
            continue
        cases.append(
            row
            | {
                "gold": str(value),
                "prompt": text,
                "input_ids": ids,
                "tier": tier,
                "reference_arithmetic": steps,
                "normalized_question_sha256": sha256(" ".join(w).encode()).hexdigest(),
                "number_template_sha256": sha256(" ".join(shape).encode()).hexdigest(),
            }
        )
        counts[tier] += 1
        seen.add(w)
        shapes.add(shape)
        grams.update(chunks)
        masked.update(masked_chunks)
        if counts == QUOTAS:
            break
    if counts != QUOTAS:
        raise ValueError(f"Only {counts} cases under the fixed deduplication rules")
    built_in_specs = independent.checkpoint_sources()
    for key in REQUIRED_BASELINES:
        if key not in built_in_specs:
            raise ValueError(f"Missing pre-existing reference {key}")
        files.add(Path(built_in_specs[key]["receipt"]))
    files.update(
        (
            Path(__file__),
            rate.older.seed.LOCK,
            rate.LOCK,
            Path(rate.__file__),
            Path(rate.diag.__file__),
            Path(independent.__file__),
            tokenizer_path,
            Path("scripts/eval_math_delta_gsm1k.py"),
            Path("scripts/ifeval_rollout_margin.py"),
            Path("scripts/math_natural_finalization.py"),
            Path("scripts/math_rollout_transfer.py"),
            *(Path("src/drydistill") / src for src in ("generation.py", "olmo_decode.py", "olmo_rope.py")),
        )
    )
    context = ((max(len(c["input_ids"]) for c in cases) + CAP + 63) // 64) * 64
    p = {
        "dataset": "OpenAI GSM8K author train",
        "dataset_revision": old["discovery_train_source_revision"],
        "sources": {str(f): sha(f) for f in sorted(files)},
        "dataset_sha256": sha(DATA),
        "scope": "Project-held-out evaluation only; original public author TRAIN, no project fit/evaluation overlap by known "
        "author index, normalized text, number template, and raw/masked eight-word fragments. Teacher pretraining "
        "exposure to public data unknown. Fixed cohort and prompts before checkpoint registry, all model outputs in separate receipts.",
        "selection_salt": SALT,
        "counts": dict(counts),
        "excluded_registered_author_indices": sorted(blocked),
        "historical_inventory": metadata,
        "rejections": dict(rejected),
        "cases": cases,
        "prompt_template": settings["math"],
        "canonical_tokenizer": str(tokenizer_path),
        "batch": BATCH,
        "cap": CAP,
        "context": context,
        "stops": settings["stops"],
        "decode_policy": "BF16 native batched greedy OLMo3, correct per-layer RoPE, real registered EOS and length only.",
        "primary": "Exact final rational and real EOS; report exact without EOS, original scorer, and wrong/correct early EOS.",
        "default_reference_roles": list(REQUIRED_BASELINES),
        "reference_sources": {role: built_in_specs[role] for role in REQUIRED_BASELINES},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print(
        "evaluation-only 128 lock",
        sha(LOCK),
        counts,
        metadata,
        "prompt",
        sum(len(c["input_ids"]) for c in cases),
        flush=True,
    )
    return p


def specification(role, receipt, existing=None):
    obj = read(receipt)
    if existing is None:
        path = Path(obj["path"])
        shards = obj.get("shards") or {"model.safetensors": obj["weights_sha256"]}
        if obj["parameters"] != independent.PARAMETERS:
            raise ValueError(f"{role} is not an exact-parameter physical candidate")
    else:
        path = Path(existing["path"])
        shards = existing["shards"]
    if not shards or any(
        Path(name).name != name or not re.fullmatch(r"[0-9a-f]{64}", digest)
        for name, digest in shards.items()
    ):
        raise ValueError(f"Malformed shard receipt for {role}")
    return {
        "path": str(path),
        "shards": shards,
        "receipt": str(receipt),
        "receipt_sha256": sha(receipt),
        "config_sha256": sha(path / "config.json"),
        "tokenizer_sha256": sha(path / "tokenizer.json"),
    }


def registry():
    p = checked()
    locked = read(MODELS)
    verify(LOCK, locked["protocol_sha256"])
    for role, m in locked["models"].items():
        verify(Path(m["receipt"]), m["receipt_sha256"])
        verify(Path(m["path"]) / "config.json", m["config_sha256"])
        verify(Path(m["path"]) / "tokenizer.json", m["tokenizer_sha256"])
        if role in REQUIRED_BASELINES and m["shards"] != p["reference_sources"][role]["shards"]:
            raise ValueError(f"Frozen official reference changed: {role}")
    return p, locked


def register(roles):
    p = checked()
    models = {
        role: specification(role, Path(source["receipt"]), source)
        for role, source in p["reference_sources"].items()
    }
    for item in roles:
        role, separator, receipt = item.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", role) or role in models:
            raise ValueError(
                "A custom model must use a distinct role with role=/path/to/physical_receipt.json"
            )
        models[role] = specification(role, Path(receipt))
    if set(models) == set(REQUIRED_BASELINES):
        raise ValueError("Register at least one already locked physical candidate before the evaluation")
    expected = {
        "protocol_sha256": sha(LOCK),
        "models": models,
        "scope": "Fixed physical checkpoints registered before any evaluation inference; no new roles afterward.",
    }
    for role, m in models.items():
        tok = Tokenizer.from_file(str(Path(m["path"]) / "tokenizer.json"))
        if any(tok.encode(c["prompt"], add_special_tokens=False).ids != c["input_ids"] for c in p["cases"]):
            raise ValueError(f"Native tokenizer changed exact prompts for {role}")
    if MODELS.exists():
        if read(MODELS) != expected:
            raise ValueError("Cannot alter the existing checkpoint registry")
        return
    if WORK.exists() or OUT.exists():
        raise ValueError("Checkpoint registration must precede all model outputs")
    write_json(MODELS, expected)
    print("pre-inference checkpoint lock", sha(MODELS), list(models), flush=True)


@torch.inference_mode()
def run(role, device):
    p, locked = registry()
    if role not in locked["models"]:
        raise ValueError("Model role is not pre-registered")
    model = locked["models"][role]
    folder = Path(model["path"])
    for name, digest in model["shards"].items():
        verify(folder / name, digest)
    out = WORK / f"{role}.json"
    if out.exists():
        raw = read(out)
        verify(LOCK, raw["protocol_sha256"])
        verify(MODELS, raw["model_registry_sha256"])
        return
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    net = load_model(folder, device)
    if sum(w.numel() for w in net.parameters()) != independent.PARAMETERS:
        raise ValueError("Physical full-size count differs from the protocol")
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if any(tok.encode(c["prompt"], add_special_tokens=False).ids != c["input_ids"] for c in p["cases"]):
        raise ValueError("Prompt parity was not reproduced")
    begin = monotonic()
    with decoder_layer_rope():
        d = Decoder(net, batch=p["batch"], context=p["context"])
        preflight = d.verify(p["cases"][0]["input_ids"][:48])
        if not all(preflight["top1"]):
            raise ValueError(f"Verified stock cache disagrees with native decode for {role}")
        print("native 128 ready", role, preflight, flush=True)
        witness = WitnessTokenizer(tok)
        rows = []
        jobs = [(c, c["input_ids"], p["cap"]) for c in p["cases"]]
        for c, text, n, finish in d.generate(jobs, p["stops"], witness, lambda *_: False):
            ids = list(witness.ids)
            if (
                len(ids) != n
                or tok.decode(ids, skip_special_tokens=False) != text
                or (finish == "length") != (n == p["cap"])
            ):
                raise ValueError("The raw native word trace or terminal position did not round-trip")
            r = rate.score(c, tok, ids, finish)
            r["original_score"] = archived_score(c, text)
            rows.append(r)
            if len(rows) % 16 == 0:
                print(role, len(rows), len(jobs), flush=True)
    if Counter(r["id"] for r in rows) != Counter(c["id"] for c in p["cases"]):
        raise ValueError("Ran the wrong frozen examples")
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(
        out,
        {
            "protocol_sha256": sha(LOCK),
            "model_registry_sha256": sha(MODELS),
            "model": model,
            "role": role,
            "device": device,
            "rows": rows,
            "preflight": preflight,
            "seconds": monotonic() - begin,
        },
    )
    print("native 128 complete", role, sha(out), flush=True)


def summarize():
    p, reg = registry()
    ids = [c["id"] for c in p["cases"]]
    roles = list(reg["models"])
    raw = {}
    for role in roles:
        path = WORK / f"{role}.json"
        a = read(path)
        verify(LOCK, a["protocol_sha256"])
        verify(MODELS, a["model_registry_sha256"])
        if (
            a["model"] != reg["models"][role]
            or a["role"] != role
            or Counter(r["id"] for r in a["rows"]) != Counter(ids)
        ):
            raise ValueError("Candidate or registered examples changed")
        raw[role] = {r["id"]: r for r in a["rows"]}
    metric = {
        "exact": lambda r: r["exact"],
        "strict": lambda r: r["strict"],
        "original": lambda r: r["original_score"]["correct"],
        "early_wrong": lambda r: r["premature_wrong"],
        "early_correct": lambda r: r["strict"] and len(r["tokens"]) < rate.EARLY,
    }
    take = np.random.default_rng(20261219).integers(len(ids), size=(10000, len(ids)))
    result = {}
    for name, func in metric.items():
        data = {role: np.array([func(raw[role][i]) for i in ids], dtype=np.int8) for role in roles}
        comparisons = {}
        for role, a in data.items():
            for base in REQUIRED_BASELINES:
                delta = a - data[base]
                comparisons[f"{role} minus {base}"] = {
                    "pp": float(delta.mean() * 100),
                    "paired95": np.quantile(delta[take].mean(1) * 100, (0.025, 0.975)).tolist(),
                }
        result[name] = {
            "n": len(ids),
            "counts": {r: int(a.sum()) for r, a in data.items()},
            "paired": comparisons,
        }
    write_json(
        OUT,
        {
            "protocol_sha256": sha(LOCK),
            "model_registry_sha256": sha(MODELS),
            "raw_sha256": {r: sha(WORK / f"{r}.json") for r in roles},
            "metrics": result,
        },
    )
    print("evaluation-only 128 sealed", sha(OUT), {k: r["counts"] for k, r in result.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    attach = sub.add_parser("register")
    attach.add_argument("--candidate", action="append", default=[])
    job = sub.add_parser("run")
    job.add_argument("--role", required=True)
    job.add_argument("--device", required=True)
    sub.add_parser("report")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "register":
        register(args.candidate)
    elif args.stage == "run":
        run(args.role, args.device)
    else:
        summarize()
