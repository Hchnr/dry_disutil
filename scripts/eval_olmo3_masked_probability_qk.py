"""Cold real-task evaluation for the native attention probability fit."""

import argparse
import hashlib
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from scripts import eval_olmo3_guarded_coupled_ov_fresh as prior
from scripts import olmo3_masked_probability_qk as fit
from scripts import olmo3_masked_probability_qk_tasks as author
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = fit.REPORT / "cold", fit.WORK / "cold"
LOCK, CASES, REVIEW = REPORT / "protocol.json", WORK / "cases.json", REPORT / "scope_review.json"
ROLES = ("mixed", "geometric", "native", "reverse")
BASE = prior.BASE
SEED = 202612207911
MATH_SUBJECTS = ("algebra", "counting_and_probability", "intermediate_algebra", "prealgebra")


def order(text):
    return hashlib.sha256(f"native-probability-holdout-v1/{text}".encode()).digest()


def fresh_math(tok, seen, shapes, grams, excluded):
    math, sources = [], {}
    for subject in MATH_SUBJECTS:
        file = BASE.scoring.DATA / f"{subject}.parquet"
        sources[str(file)] = BASE.scoring.SOURCES[subject]
        verify(file, sources[str(file)])
        raw = pq.read_table(file, columns=["problem", "solution", "level"]).to_pylist()
        order_ids = sorted(enumerate(raw), key=lambda a: order(f"{subject}/{a[0]:04d}"))
        for level in (3, 4):
            group = []
            for i, row in order_ids:
                question = row["problem"]
                label = f"{subject}/{i:04d}"
                if label in excluded or row["level"] != f"Level {level}" or prior.outside_scope(question):
                    continue
                if "[asy]" in question or re.search(r"\b(?:figure|diagram|pictured|shown)\b", question, re.IGNORECASE):
                    continue
                if len(tok.encode(question, add_special_tokens=False).ids) > 180 or BASE.overlaps(question, seen, shapes, grams, 1):
                    continue
                answer = BASE.scoring.gold(row["solution"])
                if answer is None:
                    continue
                prompt = ("Solve the following math problem step by step. Give the exact final value on a separate "
                          "line headed Answer:.\n\n" + question + "\n")
                group.append({"id": label, "level": level, "subject": subject, "source": str(file),
                              "prompt": prompt, "question": question, "gold": str(answer)})
                BASE.remember(question, seen, shapes, grams)
                if len(group) == 5:
                    break
            if len(group) != 5:
                raise ValueError(f"Only {len(group)} new safe questions in {subject}/Level {level}")
            math.extend(group)
    return math, sources


def freeze():
    if LOCK.exists():
        return fit.read(LOCK)
    recipe = fit.freeze()
    seen, shadows, grams, _, math_ids, metadata, hard = prior.old_questions()
    other = fit.read(prior.CASES)
    verify(prior.CASES, fit.read(prior.LOCK)["case_sha256"])
    for cases in other.values():
        for q in cases:
            BASE.remember(q["question"], seen, shadows, grams)
            math_ids.add(q["id"])
    for rows in recipe["rows"].values():
        for q in rows:
            BASE.remember(q["prompt"], seen, shadows, grams)
    root = Path(recipe["models"]["mixed"]["path"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    math, sources = fresh_math(tok, seen, shadows, grams, math_ids)
    code = author.fixtures()
    with ThreadPoolExecutor(6) as pool:
        checks = list(pool.map(lambda q: BASE.program_score(q, q["reference"]), code))
    for q, (passes, reason) in zip(code, checks, strict=True):
        text = q["question"]
        if not passes or len(q["tests"]) != 10:
            raise ValueError(f"Reference fixture failed: {q['id']}, {reason}")
        if prior.outside_scope(text) or BASE.overlaps(text, seen, shadows, grams, 2):
            raise ValueError(f"Question scope or overlap: {q['id']}")
        q["prompt"] = ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
                       "the complete function and no discussion.\n\n" + text + "\n\nRequired function signature: `"
                       + q["heading"] + "`\n\nWrite the complete implementation now.\n")
        del q["reference"]
        BASE.remember(text, seen, shadows, grams)
    cases = {"math": math, "code": code}
    reserved_ids = set(fit.read(prior.historical.PARENT)["exact_anchor_alias_rows"])
    for domain, rows in cases.items():
        rows.sort(key=lambda q: order(domain + "/" + q["id"]))
        for q in rows:
            q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
            if reserved_ids.intersection(q["input_ids"]):
                raise ValueError("Reserved alias in holdout")
    prior_ids = {tuple(q["input_ids"]) for population in (other, recipe["rows"]) for r in population.values() for q in r}
    actual_ids = {tuple(q["input_ids"]) for r in cases.values() for q in r}
    if len(actual_ids) != 64 or actual_ids & prior_ids:
        raise ValueError("Holdout overlaps explicit older cohorts or is incomplete")
    WORK.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    prior.reserved.write_private(CASES, cases)
    paths = (Path(__file__), Path(author.__file__), Path(prior.__file__), fit.LOCK, prior.LOCK, Path(BASE.__file__),
             Path(BASE.scoring.__file__), Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), root / "config.json", root / "tokenizer.json")
    result = {"pins": {str(f): sha(f) for f in paths}, "case_sha256": sha(CASES), "case_path": str(CASES),
              "sources": sources, "hard_exclusions": {str(prior.CASES): sha(prior.CASES)} | hard,
              "metadata_sha256": prior.APPS.serial_hash(metadata), "metadata_size": len(metadata),
              "math_strata": dict(Counter(f"{q['subject']}:L{q['level']}" for q in math)), "closed_tests": 240,
              "sizes": {d: len(r) for d, r in cases.items()}, "caps": {"math": 2048, "code": 1536},
              "batch": BASE.BATCH, "stops": BASE.STOPS, "models": {r: recipe["models"][r] for r in ("mixed", "geometric")},
              "seed": SEED, "draws": 20000, "primary": "Strict exact math or isolated execution with natural EOS. "
              "Compare native probability fit to the unchanged mixed, prior geometric, and reversed physical artifact. "
              "Equal-weight domains with stratified paired 95% intervals. No cold scores select a direction or dose."}
    write_json(LOCK, result)
    return result


def get_panel():
    p = fit.read(LOCK)
    for f, digest in p["pins"].items():
        verify(f, digest)
    verify(CASES, p["case_sha256"])
    review = fit.read(REVIEW)
    verify(LOCK, review["protocol_sha256"])
    verify(CASES, review["case_sha256"])
    return p


def run(role, device, supplied=None, only=None):
    p = get_panel()
    spec = supplied or p["models"].get(role) or fit.read(fit.REPORT / f"{role}.json")["model"]
    root = Path(spec["path"])
    canonical = Path(p["models"]["mixed"]["path"])
    for f in ("config.json", "tokenizer.json"):
        verify(root / f, sha(canonical / f))
    for shard, checksum in spec["shards"].items():
        verify(root / shard, checksum)
    model = BASE.common.load_model(root, device)
    if sum(t.numel() for t in model.parameters()) != BASE.PARAMETERS:
        raise ValueError("Incorrect parameter count on cold load")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = fit.read(CASES)
    for domain in (only,) if only else ("code", "math"):
        target = WORK / f"{role}_{domain}.json"
        receipt = REPORT / f"{role}_{domain}_completion.json"
        if receipt.exists():
            confirmed = fit.read(receipt)
            verify(LOCK, confirmed["protocol_sha256"])
            verify(target, confirmed["raw_sha256"])
            if confirmed["model"] != spec:
                raise ValueError("Checkpoint changed after initial generation")
            continue
        print("start held native generation", role, domain, len(rows[domain]), flush=True)
        outputs = BASE.generate(model, tokenizer, p | {"rows": rows}, role, domain, "shared")
        if sorted(g["id"] for g in outputs) != sorted(q["id"] for q in rows[domain]):
            raise ValueError("Generated cases do not match the locked panel")
        prior.reserved.write_private(target, {"rows": outputs})
        write_json(receipt, {"protocol_sha256": sha(LOCK), "raw_path": str(target), "raw_sha256": sha(target),
                             "model": spec, "n": len(outputs)})
        print("complete held native generation", role, domain, len(outputs), flush=True)


def stats():
    p = get_panel()
    rng = np.random.default_rng(p["seed"])
    domain_stats, raw, macros, samples = {}, {}, {}, {}
    for domain, cases in fit.read(CASES).items():
        ids = [q["id"] for q in cases]
        n = len(ids)
        indices = rng.integers(0, n, (p["draws"], n))
        out, scores = {}, {}
        for role in ROLES:
            receipt = fit.read(REPORT / f"{role}_{domain}_completion.json")
            verify(LOCK, receipt["protocol_sha256"])
            verify(receipt["raw_path"], receipt["raw_sha256"])
            raw[f"{role}/{domain}"] = receipt
            rows = {r["id"]: r for r in fit.read(Path(receipt["raw_path"]))["rows"]}
            if set(rows) != set(ids):
                raise ValueError("No complete pairing")
            scores[role] = np.array([rows[i]["strict"] for i in ids], dtype=int)
            out[role] = {"strict": int(scores[role].sum()), "correct": sum(q["correct"] for q in rows.values()),
                         "eos": sum(q["finish"] == "eos" for q in rows.values())}
            macros[role] = macros.get(role, 0) + scores[role].mean() / 2
            samples[role] = samples.get(role, 0) + scores[role][indices].mean(axis=1) / 2
        pairs = {}
        for ref in ("mixed", "geometric", "reverse"):
            delta = scores["native"] - scores[ref]
            pairs[ref] = {"wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
                          "point_pp": 100 * delta.mean(),
                          "interval_pp": (100 * np.quantile(delta[indices].mean(axis=1), [.025, .975])).tolist()}
        domain_stats[domain] = {"scores": out, "native_vs_reference": pairs}
    contrast = {r: {"point_pp": 100 * (macros["native"] - macros[r]),
                    "interval_pp": (100 * np.quantile(samples["native"] - samples[r], [.025, .975])).tolist()}
                for r in ("mixed", "geometric", "reverse")}
    report = {"protocol_sha256": sha(LOCK), "raw": raw, "domains": domain_stats, "macro": macros,
              "native_vs_reference": contrast}
    write_json(REPORT / "results.json", report)
    print(domain_stats, macros, contrast, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "stats", "external", *ROLES))
    parser.add_argument("--label")
    parser.add_argument("--model-receipt", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--domain", choices=("math", "code"))
    args = parser.parse_args()
    if args.action == "freeze":
        print(freeze()["sizes"], sha(LOCK))
    elif args.action == "stats":
        stats()
    elif args.action == "external":
        if not args.label or not args.label.isidentifier() or args.label in ROLES or args.model_receipt is None:
            parser.error("External role requires a new --label and --model-receipt")
        stored = fit.read(args.model_receipt)
        run(args.label, args.device, stored.get("model", stored), args.domain)
    else:
        run(args.action, args.device, only=args.domain)
