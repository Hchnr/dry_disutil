"""Cold held arithmetic and Python generation for causal late-body edits."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo3_masked_probability_qk as previous
from scripts import olmo3_causal_late_margin_probe as probe
from scripts import olmo3_causal_late_margin_tasks as author
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = probe.REPORT / "cold", probe.WORK / "cold"
LOCK, CASES, REVIEW = REPORT / "protocol.json", WORK / "cases.json", REPORT / "scope_review.json"
BASE = probe.BASE
ROLES = ("mixed", "fitted", "reverse")
SEED = 202612208319


def key(text):
    return hashlib.sha256(f"late-causal-holdout-v1/{text}".encode()).digest()


def freeze():
    if LOCK.exists():
        return probe.fit_read(LOCK)
    setup = probe.freeze()
    verify(probe.CASES, setup["cases_sha256"])
    seen, shadows, grams, _, math_ids, metadata, hard = probe.safety.old_questions()
    dev = probe.fit_read(probe.CASES)
    for domain_rows in dev.values():
        for rows in domain_rows.values():
            for row in rows:
                q = row["case"]
                BASE.remember(q["question"], seen, shadows, grams)
                math_ids.add(q["id"])
    protected_paths = (previous.CASES, probe.safety.CASES)
    for file in protected_paths:
        for c in probe.fit_read(file).values():
            for q in c:
                BASE.remember(q["question"], seen, shadows, grams)
                math_ids.add(q["id"])
    root = Path(setup["model"]["path"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    math, sources = previous.fresh_math(tok, seen, shadows, grams, math_ids)
    code = author.cases()
    with ThreadPoolExecutor(6) as threads:
        checks = list(threads.map(lambda q: BASE.program_score(q, q["reference"]), code))
    for (passed, why), q in zip(checks, code, strict=True):
        question = q["question"]
        if not passed or len(q["tests"]) != 10:
            raise ValueError(f"Reference verifier problem: {q['id']} with {why}")
        if probe.safety.outside_scope(question) or BASE.overlaps(question, seen, shadows, grams, 2):
            raise ValueError(f"Scope or prior overlap for {q['id']}")
        q["prompt"] = ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
                       "the complete function and no discussion.\n\n" + question + "\n\nRequired function signature: `"
                       + q["heading"] + "`\n\nWrite the complete implementation now.\n")
        del q["reference"]
        BASE.remember(question, seen, shadows, grams)
    cases = {"math": math, "code": code}
    alias_ids = set(probe.fit_read(probe.safety.historical.PARENT)["exact_anchor_alias_rows"])
    for d, rows in cases.items():
        rows.sort(key=lambda q: key(d + "-" + q["id"]))
        for row in rows:
            row["input_ids"] = tok.encode(row["prompt"], add_special_tokens=False).ids
            if alias_ids.intersection(row["input_ids"]):
                raise ValueError("Held prompt uses a reserved alias token")
    new = {tuple(q["input_ids"]) for rows in cases.values() for q in rows}
    historic = {tuple(q["input_ids"]) for path in protected_paths for rows in probe.fit_read(path).values() for q in rows}
    historic.update(tuple(r["case"]["input_ids"]) for portion in dev.values() for rows in portion.values() for r in rows)
    if new & historic or len(new) != 60:
        raise ValueError("Unsealed panel is incomplete or overlaps the protected panels")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, cases)
    files = (Path(__file__), Path(author.__file__), Path(probe.__file__), probe.LOCK, probe.REVIEW, Path(BASE.__file__),
             Path(previous.__file__), Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path(BASE.scoring.__file__), root / "config.json", root / "tokenizer.json")
    p = {"pins": {str(f): sha(f) for f in files}, "cases_sha256": sha(CASES), "case_path": str(CASES),
         "sources": sources, "excluded_case_hashes": {str(f): sha(f) for f in protected_paths} | hard,
         "metadata_sha256": probe.safety.APPS.serial_hash(metadata), "metadata_files": len(metadata),
         "math_groups": dict(Counter(f"{q['subject']}:L{q['level']}" for q in math)), "code_tests": 200,
         "sizes": {"math": len(math), "code": len(code)}, "roles": list(ROLES), "mixed": setup["model"],
         "caps": probe.CANDIDATE_CAP, "stops": BASE.STOPS, "batch": BASE.BATCH, "seed": SEED, "draws": 20000,
         "primary": "Cold standard BF16 strict math and executable Python, both with real EOS; domain-macro paired "
                    "against exact parent and equal-physical-dose reverse. Development and the recently reopened "
                    "panels do not overlap these tasks. No held result selects any checkpoint or coefficient."}
    write_json(LOCK, p)
    return p


def get_panel():
    p = probe.fit_read(LOCK)
    for f, value in p["pins"].items():
        verify(f, value)
    verify(CASES, p["cases_sha256"])
    review = probe.fit_read(REVIEW)
    verify(LOCK, review["protocol_sha256"])
    verify(CASES, review["case_sha256"])
    return p


def run(role, device):
    p = get_panel()
    record = probe.fit_read(probe.REPORT / "construction.json")
    if not record["artifact_ready"]:
        raise ValueError("No artifact passed the frozen development gate")
    model = p["mixed"] if role == "mixed" else probe.fit_read(probe.REPORT / f"{role}.json")["model"]
    path = Path(model["path"])
    for f, value in model["shards"].items():
        verify(path / f, value)
    parent = Path(p["mixed"]["path"])
    for f in ("config.json", "tokenizer.json"):
        verify(path / f, sha(parent / f))
    net = BASE.common.load_model(path, device)
    if sum(t.numel() for t in net.parameters()) != BASE.PARAMETERS:
        raise ValueError("Cold artifact changed native parameter count")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = probe.fit_read(CASES)
    for d in ("code", "math"):
        private = WORK / f"{role}_{d}.json"
        proof = REPORT / f"{role}_{d}_completion.json"
        if proof.exists():
            receipt = probe.fit_read(proof)
            verify(LOCK, receipt["protocol_sha256"])
            verify(private, receipt["raw_sha256"])
            continue
        print("start cold", role, d, len(rows[d]), flush=True)
        output = BASE.generate(net, tokenizer, p | {"rows": rows}, role, d, "shared")
        if sorted(q["id"] for q in output) != sorted(q["id"] for q in rows[d]):
            raise ValueError("Lost a held case")
        probe.safety.reserved.write_private(private, {"rows": output})
        write_json(proof, {"protocol_sha256": sha(LOCK), "raw_path": str(private), "raw_sha256": sha(private),
                           "model": model, "n": len(output)})
        print("complete cold", role, d, len(output), flush=True)


def stats():
    p = get_panel()
    rng = np.random.default_rng(p["seed"])
    full, receipt_map, avg, paired = {}, {}, {}, {}
    for d, qs in probe.fit_read(CASES).items():
        n = len(qs)
        idx = rng.integers(0, n, (p["draws"], n))
        order = [q["id"] for q in qs]
        score, results = {}, {}
        for r in ROLES:
            receipt = probe.fit_read(REPORT / f"{r}_{d}_completion.json")
            verify(LOCK, receipt["protocol_sha256"])
            verify(receipt["raw_path"], receipt["raw_sha256"])
            receipt_map[f"{r}/{d}"] = receipt
            rows = {q["id"]: q for q in probe.fit_read(receipt["raw_path"])["rows"]}
            if set(order) != set(rows):
                raise ValueError("Task row mismatch")
            vector = np.array([rows[i]["strict"] for i in order], dtype=int)
            score[r] = vector
            avg[r] = avg.get(r, 0.) + vector.mean() / 2
            paired[r] = paired.get(r, 0.) + vector[idx].mean(axis=1) / 2
            results[r] = {"strict": int(vector.sum()), "correct": sum(q["correct"] for q in rows.values()),
                          "eos": sum(q["finish"] == "eos" for q in rows.values())}
        pairs = {}
        for r in ("mixed", "reverse"):
            delta = score["fitted"] - score[r]
            pairs[r] = {"wins": int(sum(delta > 0)), "losses": int(sum(delta < 0)),
                        "point_pp": float(delta.mean() * 100),
                        "interval_pp": (np.quantile(delta[idx].mean(axis=1), [.025, .975]) * 100).tolist()}
        full[d] = {"scores": results, "fitted_vs": pairs}
    macro = {r: {"point_pp": (avg["fitted"] - avg[r]) * 100,
                 "interval_pp": (np.quantile(paired["fitted"] - paired[r], [.025, .975]) * 100).tolist()}
             for r in ("mixed", "reverse")}
    output = {"protocol_sha256": sha(LOCK), "evidence": receipt_map, "domains": full, "mean": avg, "macro": macro}
    write_json(REPORT / "results.json", output)
    print(full, avg, macro, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "stats", *ROLES))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        print(freeze()["sizes"], sha(LOCK))
    elif args.action == "stats":
        stats()
    else:
        run(args.action, args.device)
