"""Frozen B8 same-token holdout for the guarded trajectory checkpoint."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import audit_olmo3_trajectory_nullspace as audit
from scripts import eval_olmo3_causal_late_margin as prior
from scripts import eval_olmo3_masked_probability_qk as older
from scripts import olmo3_trajectory_guarded_covariance as fit
from scripts import olmo3_trajectory_orchard_cases as author
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = audit.probe, audit.probe.BASE
REPORT, WORK = fit.REPORT / "cold", fit.WORK / "cold"
LOCK, REVIEW, CASES = REPORT / "protocol.json", REPORT / "scope_review.json", WORK / "cases.json"
ROLES = ("fitted", "mixed", "reverse", "anchor", "think")


def order(domain, item):
    return hashlib.sha256(f"trajectory-held-v1/{domain}/{item}".encode()).digest()


def freeze():
    if LOCK.exists():
        p = probe.fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(CASES, p["case_sha256"])
        return p
    seen, shadows, grams, _, ids, meta, checked = probe.safety.old_questions()
    previous = (prior.CASES, older.CASES, probe.safety.CASES)
    tokens = set()
    for f in previous:
        for rows in probe.fit_read(f).values():
            for q in rows:
                ids.add(q["id"])
                tokens.add(tuple(q["input_ids"]))
                BASE.remember(q["question"], seen, shadows, grams)
    setup = probe.freeze()
    assets = Path(setup["model"]["path"])
    tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
    math, sources = older.fresh_math(tok, seen, shadows, grams, ids)
    code = author.fixtures()
    with ThreadPoolExecutor(6) as pool:
        grades = list(pool.map(lambda q: BASE.program_score(q, q["reference"]), code))
    for q, (valid, reason) in zip(code, grades, strict=True):
        question = q["question"]
        if not valid or len(q["tests"]) != 10:
            raise ValueError(f"Invalid standalone reference {q['id']}: {reason}")
        if probe.safety.outside_scope(question) or BASE.overlaps(question, seen, shadows, grams, 2):
            raise ValueError(f"Out-of-scope or previously seen code task {q['id']}")
        del q["reference"]
        q["prompt"] = ("Implement the Python function below. Respond with exactly one fenced Python code block "
                       f"containing the complete function and no discussion.\n\n{question}\n\n"
                       f"Required function signature: `{q['heading']}`\n\nWrite the complete implementation now.\n")
        BASE.remember(question, seen, shadows, grams)
    alias = set(probe.fit_read(probe.safety.historical.PARENT)["exact_anchor_alias_rows"])
    selected = {"math": math, "code": code}
    for domain, rows in selected.items():
        rows.sort(key=lambda q, d=domain: order(d, q["id"]))
        for row in rows:
            row["input_ids"] = tok.encode(row["prompt"], add_special_tokens=False).ids
            if (tuple(row["input_ids"]) in tokens or row["id"] in ids
                    or alias.intersection(row["input_ids"])):
                raise ValueError("Reused task or tokenizer coordinate alias")
            tokens.add(tuple(row["input_ids"]))
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, selected)
    pins = (Path(__file__), Path(author.__file__), Path(audit.__file__), fit.LOCK, Path(BASE.__file__),
            Path(older.__file__), assets / "tokenizer.json", Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"))
    p = {"pins": {str(f): sha(f) for f in pins}, "case_sha256": sha(CASES), "sources": sources,
         "scanned_exclusions": checked | {str(f): sha(f) for f in previous},
         "exclusion_metadata_sha256": probe.safety.APPS.serial_hash(meta),
         "sizes": {"math": 40, "code": len(code)}, "caps": {"math": 3072, "code": 1536},
         "stops": BASE.STOPS, "batch": BASE.BATCH, "draws": 20000, "seed": 202612211811, "roles": ROLES,
         "criterion": "New math and isolated Python under same-token native B8. Require answer/program and EOS. "
                      "Domain macro paired fitted versus mixed and reverse, plus max actual teacher per bootstrap."}
    write_json(LOCK, p)
    return p


def ready():
    p = freeze()
    review = probe.fit_read(REVIEW)
    verify(LOCK, review["protocol_sha256"])
    verify(CASES, review["case_sha256"])
    audit.verify_gate()
    return p


def run(role, device):
    p = ready()
    initial = probe.freeze()
    roles = audit.construction()["models"] | {"mixed": initial["model"], "anchor": initial["teachers"]["anchor"],
                                             "think": initial["teachers"]["think"]}
    spec = roles[role]
    path = Path(spec["path"])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    net = audit.prior.load(spec, device)
    if sum(w.numel() for w in net.parameters()) != BASE.PARAMETERS:
        raise ValueError("Held arm changed the native parameter class")
    prompts = probe.fit_read(CASES)
    for domain in ("code", "math"):
        output = WORK / f"{role}_{domain}.json"
        receipt = REPORT / f"{role}_{domain}_completion.json"
        if receipt.exists():
            old = probe.fit_read(receipt)
            verify(LOCK, old["protocol_sha256"])
            verify(output, old["sha256"])
            continue
        expected = {r["id"] for r in prompts[domain]}
        for q in prompts[domain]:
            if q["input_ids"] != tokenizer.encode(q["prompt"], add_special_tokens=False).ids:
                raise ValueError("One held input changed token coordinates")
        print("held start", role, domain, len(expected), flush=True)
        score = BASE.generate(net, tokenizer, p | {"rows": prompts}, role, domain, "shared")
        if expected != {r["id"] for r in score} or len(score) != len(expected):
            raise ValueError("Held arm case mismatch")
        probe.safety.reserved.write_private(output, {"rows": score})
        write_json(receipt, {"protocol_sha256": sha(LOCK), "model": spec, "path": str(output), "sha256": sha(output),
                             "n": len(score)})
        print("held finish", role, domain, sum(q["strict"] for q in score), flush=True)


def stats():
    p = ready()
    rng = np.random.default_rng(p["seed"])
    points, draws, totals, sources = {}, {}, {}, {}
    for domain, rows in probe.fit_read(CASES).items():
        ids = [q["id"] for q in rows]
        indices = rng.integers(0, len(ids), (p["draws"], len(ids)))
        totals[domain] = {}
        for role in ROLES:
            witness = probe.fit_read(REPORT / f"{role}_{domain}_completion.json")
            verify(LOCK, witness["protocol_sha256"])
            verify(witness["path"], witness["sha256"])
            actual = {q["id"]: q for q in probe.fit_read(witness["path"])["rows"]}
            strict = np.array([actual[k]["strict"] for k in ids], dtype=int)
            points[role] = points.get(role, 0.) + strict.mean() / 2
            draws[role] = draws.get(role, 0.) + strict[indices].mean(axis=1) / 2
            totals[domain][role] = {"strict": int(strict.sum()), "correct": sum(x["correct"] for x in actual.values()),
                                    "eos": sum(x["finish"] == "eos" for x in actual.values())}
            sources[f"{role}/{domain}"] = witness
    teacher = max(points["anchor"], points["think"])
    teacher_draws = np.maximum(draws["anchor"], draws["think"])
    intervals = {}
    for a, b in (("fitted", "mixed"), ("fitted", "reverse"), ("fitted", "teacher"), ("mixed", "teacher")):
        delta = draws[a] - (teacher_draws if b == "teacher" else draws[b])
        intervals[f"{a}/{b}"] = {"pp": (points[a] - (teacher if b == "teacher" else points[b])) * 100,
                                 "95_percent_pp": (np.quantile(delta, (.025, .975)) * 100).tolist()}
    result = {"protocol_sha256": sha(LOCK), "domains": totals, "strict_macro": points, "paired": intervals,
              "generation_receipts": sources}
    write_json(REPORT / "results.json", result)
    print(totals, points, intervals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "stats", *ROLES))
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "stats":
        stats()
    else:
        run(args.action, args.device)
