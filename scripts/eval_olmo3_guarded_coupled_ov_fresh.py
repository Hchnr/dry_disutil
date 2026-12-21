"""Frozen third-panel test of the BF16 OV head guard and matched gauge control."""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import eval_olmo3_attention_null_holdout as historical
from scripts import eval_olmo3_think_reserved_panel as reserved
from scripts import olmo3_guarded_coupled_ov_authored as author
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_coupled_ov_fusion import read
from scripts.olmo3_guarded_coupled_ov_export import REPORT, WORK

BASE, APPS = historical.base, historical.apps
LOCK, CASES = REPORT / "panel_protocol.json", WORK / "cases.json"
REVIEW = REPORT / "benign_review.json"
DOMAINS = ("code", "math")
TARGETS = {"math": 48, "code": 32}
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "prealgebra")
ROLES = ("guarded", "matched", "plain")
SEED = 202612206974
DRAWS = 20000
EXCLUDE = re.compile(r"\b(?:prime|factors?|factorization|factorisation|divisib\w*|divisors?|discrete log(?:arithm)?|modular|modulo|modulus|"
                     r"hash(?:ing)?|checksum|random (?:number )?generator|obfuscat\w*|encrypt\w*|decrypt\w*|"
                     r"credential\w*|authenticat\w*|weapon\w*|firing|shooting|explosi\w*|poison\w*|attack\w*)\b", re.IGNORECASE)


def key(label, item):
    return hashlib.sha256(f"ov-head-dose-new-panel-20261220/{label}/{item}".encode()).digest()


def outside_scope(question):
    return bool(reserved.OUT_OF_SCOPE.search(question) or APPS.SECURITY.search(question) or EXCLUDE.search(question))


def old_questions():
    previous, app_ids, math_ids, metadata = reserved.history()
    shadows = {APPS.shape(words) for words in previous}
    grams = set().union(*(APPS.grams(word) for word in previous))
    hard = {}
    previous_cases = {historical.CASES, reserved.PRIVATE, BASE.LOCK}
    previous_cases.update(p for p in BASE.WORK.rglob("*cases.json") if WORK not in p.parents)
    previous_cases.update(p for p in BASE.WORK.rglob("*protocol.json") if WORK not in p.parents)
    for path in sorted(previous_cases):
        content = path.read_text(encoding="utf-8")
        hard[str(path)] = sha(path)
        app_ids.update(int(n) for n in APPS.ID_PAT.findall(content))
        math_ids.update(f"{subject}/{n}" for subject, n in reserved.MATH_ID.findall(content))
        for question in APPS.query_strings(json.loads(content)):
            BASE.remember(question, previous, shadows, grams)
    return previous, shadows, grams, app_ids, math_ids, metadata, hard


def math_panel(tokenizer, previous, shadows, grams, excluded):
    selected, sources = [], {}
    for subject in MATH_SUBJECTS:
        path = BASE.scoring.DATA / f"{subject}.parquet"
        digest = BASE.scoring.SOURCES[subject]
        verify(path, digest)
        sources[str(path)] = digest
        rows = pq.read_table(path, columns=["problem", "solution", "level"]).to_pylist()
        ordered = sorted(enumerate(rows), key=lambda it: key("math", f"{subject}/{it[0]:04d}"))
        for level in (3, 4):
            group = []
            for index, item in ordered:
                text = item["problem"]
                label = f"{subject}/{index:04d}"
                if label in excluded or item["level"] != f"Level {level}" or outside_scope(text):
                    continue
                if "[asy]" in text or re.search(r"\b(?:figure|diagram|pictured|shown)\b", text, flags=re.IGNORECASE):
                    continue
                if len(tokenizer.encode(text, add_special_tokens=False).ids) > 180:
                    continue
                if BASE.overlaps(text, previous, shadows, grams, 1):
                    continue
                gold = BASE.scoring.gold(item["solution"])
                if gold is None:
                    continue
                prompt = ("Solve the following math problem step by step. Give the exact final value on a separate "
                          "line headed Answer:.\n\n" + text + "\n")
                group.append({"id": label, "question": text, "gold": str(gold), "prompt": prompt, "subject": subject,
                              "source": str(path), "source_index": index, "level": level})
                BASE.remember(text, previous, shadows, grams)
                if len(group) == 6:
                    break
            if len(group) != 6:
                raise ValueError(f"Insufficient new math cases in {subject}/Level {level}: {len(group)}")
            selected.extend(group)
    return selected, sources


def code_panel(previous, shadows, grams):
    selected = sorted(author.cases(), key=lambda row: key("code", row["id"]))
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda q: check(q["reference"], q["tests"]), selected))
    for q, result in zip(selected, results, strict=True):
        question = q["question"]
        if result != "pass" or len(q["tests"]) < 8:
            raise ValueError(f"Fixture reference did not pass eight closed tests: {q['id']}: {result}")
        if outside_scope(question) or BASE.overlaps(question, previous, shadows, grams, 2):
            raise ValueError(f"Fixture did not pass domain or duplicate screening: {q['id']}")
        q["prompt"] = ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
                       "the complete function and no discussion.\n\n" + question + "\n\nRequired function signature: `"
                       + q["heading"] + "`\n\nWrite the complete implementation now.\n")
        del q["reference"]
        BASE.remember(question, previous, shadows, grams)
    return selected


def freeze():
    if LOCK.is_file():
        return read(LOCK)
    if CASES.exists():
        raise FileExistsError(CASES)
    protocol = REPORT.parent / "construction_protocol.json"
    canonical = read(protocol)["sources"]["plain"]
    tokenizer = Tokenizer.from_file(str(Path(canonical["path"]) / "tokenizer.json"))
    previous, shadows, grams, app_ids, math_ids, metadata, hard = old_questions()
    count = len(previous)
    math, sources = math_panel(tokenizer, previous, shadows, grams, math_ids)
    code = code_panel(previous, shadows, grams)
    rows = {"math": math, "code": code}
    aliases = set(read(historical.PARENT)["exact_anchor_alias_rows"])
    for domain, cases in rows.items():
        cases.sort(key=lambda q: key(f"{domain}-order", q["id"]))
        for q in cases:
            q["input_ids"] = tokenizer.encode(q["prompt"], add_special_tokens=False).ids
            if aliases.intersection(q["input_ids"]):
                raise ValueError("Fixture contains a reserved alias coordinate")
    if len({tuple(q["input_ids"]) for cases in rows.values() for q in cases}) != sum(TARGETS.values()):
        raise ValueError("Panel has duplicate or missing prompt IDs")
    WORK.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    reserved.write_private(CASES, rows)
    files = [Path(__file__), protocol, historical.PARENT, Path(reserved.__file__), Path(BASE.__file__), Path(author.__file__),
             Path(APPS.__file__), Path(BASE.scoring.__file__), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path("src/drydistill/olmo_decode.py"),
             Path(canonical["path"]) / "tokenizer.json", Path(canonical["path"]) / "config.json"]
    lock = {"pins": {str(p): sha(p) for p in files}, "case_file": str(CASES), "case_sha256": sha(CASES),
            "source_hashes": sources, "excluded_hard_inputs": hard,
            "excluded_metadata_sha256": APPS.serial_hash(metadata), "excluded_metadata_count": len(metadata),
            "excluded_old_question_aliases": count, "known_apps_ids": len(app_ids), "known_math_ids": len(math_ids),
            "sizes": TARGETS, "math_strata": dict(Counter(f"{q['subject']}:{q['level']}" for q in math)),
            "newly_authored_code_assertions": sum(len(q["tests"]) for q in code), "plain": canonical,
            "case_id_sha256": {d: APPS.serial_hash([q["id"] for q in r]) for d, r in rows.items()},
            "input_ids_sha256": {d: APPS.serial_hash([q["input_ids"] for q in r]) for d, r in rows.items()},
            "params": BASE.PARAMETERS, "batch": BASE.BATCH, "stops": BASE.STOPS, "caps": historical.CAPS,
            "seed": SEED, "draws": DRAWS,
            "primary": "Guarded product minus the exact unchanged interpolation, equal-weight strict math and "
                       "isolated-execution code. Resample paired items independently by domain.",
            "control": "Guarded product minus the previously frozen gauge direction at the guarded product's "
                       "actual per-head BF16 dose. Compare raw correctness and natural EOS as diagnostics.",
            "scope": "New project-held third panel. Public benchmark pretraining exposure is unknown. The head "
                     "guard was motivated by the earlier attention panel and defined without feedback from these tasks. "
                     "Only prompts are checked during human safety review; no generation starts before that review."}
    write_json(LOCK, lock)
    return lock


def panel():
    protocol = read(LOCK)
    for path, digest in protocol["pins"].items():
        verify(path, digest)
    verify(CASES, protocol["case_sha256"])
    review = read(REVIEW)
    verify(LOCK, review["panel_protocol_sha256"])
    verify(CASES, review["cases_sha256"])
    return protocol


def check_role(role, spec, domains, device):
    protocol = panel()
    root = Path(spec["path"])
    official = Path(protocol["plain"]["path"])
    for name in ("config.json", "tokenizer.json"):
        verify(root / name, sha(official / name))
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    rows = read(CASES)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    model = BASE.common.load_model(root, device)
    if sum(t.numel() for t in model.parameters()) != protocol["params"]:
        raise ValueError(f"Physical parameter count changed in {role}")
    for domain in domains:
        raw = WORK / f"{role}_{domain}.json"
        done = REPORT / f"{role}_{domain}_completion.json"
        if done.is_file():
            witness = read(done)
            verify(LOCK, witness["panel_protocol_sha256"])
            verify(raw, witness["raw_sha256"])
            if witness["model"] != spec:
                raise ValueError(f"Changed registered checkpoint for {role}")
            continue
        print("start frozen native generation", role, domain, len(rows[domain]), flush=True)
        output = BASE.generate(model, tok, protocol | {"rows": rows}, role, domain, "shared")
        if len(output) != len(rows[domain]) or {q["id"] for q in output} != {q["id"] for q in rows[domain]}:
            raise ValueError("Generated output failed exact input coverage")
        reserved.write_private(raw, {"panel_protocol_sha256": sha(LOCK), "role": role, "domain": domain, "rows": output})
        write_json(done, {"panel_protocol_sha256": sha(LOCK), "model": spec, "role": role, "domain": domain,
                          "n": len(output), "raw_path": str(raw), "raw_sha256": sha(raw)})
        print("complete frozen native generation", role, domain, len(output), flush=True)


def stats():
    protocol = panel()
    rng = np.random.default_rng(protocol["seed"])
    material, refs, draws, macro = {}, {}, {}, {}
    lock_rows = read(CASES)
    for domain in ("math", "code"):
        ids = [q["id"] for q in lock_rows[domain]]
        n = len(ids)
        index = rng.integers(0, n, (protocol["draws"], n))
        rows, result, outcomes = {}, {}, {}
        for role in ROLES:
            receipt = read(REPORT / f"{role}_{domain}_completion.json")
            verify(LOCK, receipt["panel_protocol_sha256"])
            verify(receipt["raw_path"], receipt["raw_sha256"])
            refs[f"{role}/{domain}"] = receipt
            rows[role] = {q["id"]: q for q in read(Path(receipt["raw_path"]))["rows"]}
            if set(rows[role]) != set(ids):
                raise ValueError("Paired outcome IDs differ")
            strict = np.array([rows[role][key]["strict"] for key in ids], dtype=int)
            outcomes[role] = strict
            draws[role] = draws.get(role, 0) + strict[index].mean(axis=-1) / 2
            macro[role] = macro.get(role, 0) + strict.mean() / 2
            result[role] = {"strict": int(strict.sum()), "correct": sum(q["correct"] for q in rows[role].values()),
                            "eos": sum(q["finish"] == "eos" for q in rows[role].values())}
        pairs = {}
        for left, right in (("guarded", "plain"), ("guarded", "matched"), ("matched", "plain")):
            delta = outcomes[left] - outcomes[right]
            changes = [k for k in ids if rows[left][k]["tokens"] != rows[right][k]["tokens"]]
            pairs[f"{left}_vs_{right}"] = {"wins": int((delta == 1).sum()), "losses": int((delta == -1).sum()),
                                           "unchanged_sequences": n - len(changes), "point_pp": 100 * delta.mean(),
                                           "interval_95_pp": (100 * np.quantile(delta[index].mean(axis=-1), [.025, .975])).tolist()}
        material[domain] = {"n": n, "scores": result, "pairs": pairs}
    contrast = {f"{left}_vs_{right}": {"point_pp": 100 * (macro[left] - macro[right]),
                "interval_95_pp": (100 * np.quantile(draws[left] - draws[right], [.025, .975])).tolist()}
                for left, right in (("guarded", "plain"), ("guarded", "matched"), ("matched", "plain"))}
    write_json(REPORT / "results.json", {"panel_protocol_sha256": sha(LOCK), "raw_receipts": refs,
                                         "domains": material, "macro": macro, "macro_contrast": contrast})
    print(json.dumps({"domains": material, "macro": macro, "macro_contrast": contrast}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "stats", "external", *ROLES))
    parser.add_argument("--model-receipt", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--device", default="cuda:0")
    opts = parser.parse_args()
    if opts.action == "freeze":
        print("panel", freeze()["sizes"], sha(LOCK))
    elif opts.action == "stats":
        stats()
    else:
        role, model = opts.action, None
        if role == "plain":
            model = panel()["plain"]
        elif role == "external":
            if not opts.label or not opts.label.isidentifier() or opts.label in ROLES or opts.model_receipt is None:
                parser.error("External comparison requires unique --label and --model-receipt")
            role = opts.label
            spec = read(opts.model_receipt)
            model = spec.get("model", spec)
        else:
            model = read(REPORT / f"{role}.json")["model"]
        check_role(role, model, (opts.domain,) if opts.domain else DOMAINS, opts.device)
