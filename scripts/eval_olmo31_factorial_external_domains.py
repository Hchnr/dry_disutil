"""Check the two compositional artifacts on the frozen MATH-500 and LBPP cohorts."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_protected_factorial_ffn as protected
from scripts import eval_olmo31_teacher_skew_external_domains as external
from scripts import report_olmo31_reciprocal_ffn_factorial as summary
from scripts.ifeval_run import sha, verify, write_json

evaluation, study = protected.evaluation, protected.study
stock = external.stock
REPORT, WORK = study.REPORT / "external_domains", study.WORK / "external_domains"
LOCK = REPORT / "protocol.json"
ROLES = (study.ROLE, protected.fit.ROLE)
read = study.read


def freeze():
    if LOCK.exists():
        return study.ffn.study.leases.pinned(LOCK)
    old = external.freeze()
    original = stock.checked()
    concepts, _, _ = protected.freeze()
    specs = {r: {k: concepts["models"][r][k] for k in ("path", "shards", "receipt")} for r in ROLES}
    if set(specs) & set(original["models"]):
        raise ValueError("New artifacts must have unique evaluation roles")
    hashes = {}
    for role, spec in specs.items():
        path = Path(spec["path"])
        tok = stock.Tokenizer.from_file(str(path / "tokenizer.json"))
        if any(tok.encode(item["row"]["prompt"], add_special_tokens=False).ids != item["input"]
               for cohort in original["cohorts"].values() for item in cohort):
            raise ValueError(f"The frozen native typed prompts do not match {role}")
        hashes[role] = {name: sha(path / name) for name in ("config.json", "tokenizer.json")}
    REPORT.mkdir(exist_ok=True)
    refs = (Path(__file__), protected.REG, stock.LOCK, external.LOCK, Path(old["old_scores"]))
    lock = {"pins": {str(p): sha(p) for p in refs}, "models": specs, "model_input_hashes": hashes,
            "cohorts": {k: len(v) for k, v in original["cohorts"].items()},
            "scope": "Run both frozen composite artifacts with identical MATH-500/LBPP input and EOS rules. "
                     "The older unmodified teacher/fusion outcomes are read as verified references; "
                     "the two artifacts are evaluated without using this panel in either construction."}
    write_json(LOCK, lock)
    return lock


def run(role, gpu):
    plan = freeze()
    bound = stock.checked()
    protocol = bound | {"models": bound["models"] | plan["models"]}
    spec = plan["models"][role]
    for name, expected in plan["model_input_hashes"][role].items():
        verify(Path(spec["path"]) / name, expected)
    lease = study.attention.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("r+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(stock, checked=lambda: protocol, RESULTS=WORK, Decoder=external.ExternalDecoder):
            stock.run(role, f"cuda:{gpu}")


def report():
    lock = freeze()
    parent = stock.checked()
    original = parent | {"models": parent["models"] | lock["models"]}
    retained = read(external.OUT)
    verify(stock.LOCK, retained["original_domain_protocol_sha256"])
    archived = {r: retained["per_item"][r] for r in (study.BASE, study.ATTN, *study.TEACHERS)}
    refs = [Path(__file__), LOCK, external.OUT, stock.LOCK]
    with patch.object(stock, "RESULTS", WORK):
        for role in ROLES:
            archived[role] = {}
            for domain in parent["caps"]:
                outcomes, fingerprint = stock.scored(original, role, domain)
                path = WORK / f"{role}_{domain}.json"
                verify(path, fingerprint)
                archived[role][domain] = outcomes
                refs.append(path)
    tables = {}
    for metric in ("primary", "raw"):
        domains, total = {}, {}
        for j, domain in enumerate(original["caps"]):
            ids = [q["row"]["id"] for q in original["cohorts"][domain]]
            if any([x["id"] for x in record[domain]] != ids for record in archived.values()):
                raise ValueError("External cohorts changed order")
            y = {r: np.asarray([v[metric] for v in record[domain]], dtype=np.int8) for r, record in archived.items()}
            rng = np.random.default_rng(study.freeze()["bootstrap_seed"] + j)
            draws = rng.integers(len(ids), size=(study.freeze()["bootstrap_draws"], len(ids)))
            total[domain] = summary.summarize(y, draws)
            domains[domain] = {"n": len(ids), "counts": {r: int(v.sum()) for r, v in y.items()},
                               "vs_fixed": {r: summary.changes({study.BASE: y[study.BASE], study.ROLE: y[r]}, ids)
                                            for r in ROLES}}
        equal = {r: tuple((a + b) / 2 for a, b in zip(total["math"][r], total["code"][r], strict=True))
                 for r in archived}
        t0 = max(equal[r][0] for r in study.TEACHERS)
        td = np.maximum.reduce([equal[r][1] for r in study.TEACHERS])
        deltas = {}
        for r in ROLES:
            p, d = equal[r]
            deltas[r] = {b: summary.interval(p - q, d - u) for b, (q, u) in equal.items() if b != r}
            deltas[r]["best_complete_teacher"] = summary.interval(p - t0, d - td)
        tables[metric] = {"domains": domains, "equal_domain_percent": {r: 100 * p for r, (p, _) in equal.items()},
                          "deltas": deltas}
    receipt = {"pins": {str(p): sha(p) for p in refs}, "tables": tables}
    write_json(REPORT / "paired.json", receipt)
    print({d: x["counts"] for d, x in tables["primary"]["domains"].items()}, tables["primary"]["deltas"], flush=True)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "report"))
    cli.add_argument("--role", choices=ROLES, default=study.ROLE)
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    if options.action == "freeze":
        freeze()
    elif options.action == "report":
        report()
    else:
        run(options.role, options.gpu)
