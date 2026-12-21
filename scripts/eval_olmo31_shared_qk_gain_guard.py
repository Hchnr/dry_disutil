"""Evaluate portable guard and dose-matched Q/K factor artifacts on fixed external packets."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import eval_olmo31_distance_arithmetic_replication as math
from scripts import eval_olmo31_shared_qk_public as full_code
from scripts import eval_olmo31_shared_qk_replication as full_math
from scripts import eval_olmo31_tail5098_public_humaneval as code
from scripts import fit_olmo31_shared_qk_gain_guard as fit
from scripts.ifeval_run import sha, verify

CODE, MATH = "code", "math"
NATIVE = math.NATIVE
FULL, (GUARD, MATCH) = fit.source.ROLE, fit.ROLES
READ, WRITE = fit.READ, fit.WRITE


def layout(domain):
    report, work = fit.REPORT / domain, fit.WORK / domain
    return report, work, report / "protocol.json"


def freeze(domain):
    _, work, lock = layout(domain)
    proof = READ(fit.RECEIPT)
    verify(fit.LOCK, proof["protocol_sha256"])
    verify(fit.FIT, proof["fit_sha256"])
    refs = (code, full_code) if domain == CODE else (math, full_math)
    base = READ(refs[0].LOCK)
    old = READ(refs[1].LOCK)
    items = (Path(__file__), refs[0].LOCK, refs[1].LOCK, fit.LOCK, fit.FIT, fit.RECEIPT)
    if domain == MATH:
        items = (*items, math.ROWS)
    else:
        items = (*items, code.archive.DATA)
    settings = base | {
        "pins": {str(p): sha(p) for p in items},
        "models": base["models"] | {FULL: old["models"][FULL]} | proof["models"],
        "roles": list(fit.ROLES), "code_execution_lower_bound_pp": -5,
        "math_pooled_lower_bound_pp": -5,
        "scope": "Frozen gain guard and matched uniform attenuation are evaluated using identical external "
                 "native free generation packets. Code counts execution and EOS separately, math exact "
                 "integer and EOS separately. Preserve the same factor architecture, funding, base weights, "
                 "output head and parameter count as the unguarded shared Q/K factor.",
    }
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    WRITE(lock, settings)
    return settings


def run(domain, roles, plan, gpu, group):
    report, work, lock = layout(domain)
    if domain == CODE:
        with patch.multiple(code, REPORT=report, WORK=work, LOCK=lock, load_variable=load_shared_qk_residual):
            code.run(plan, roles, gpu)
        return
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=math.ROWS,
                       load_variable=load_shared_qk_residual),
        lease.open("a") as handle,
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        for role in roles:
            NATIVE.run(plan, role, group, gpu)


def contrast(a, b, samples):
    v = a.astype(float) - b
    return {"delta_pp": float(v.mean() * 100), "ci95_pp": (100 * np.quantile(v[samples].mean(axis=1), [.025, .975])).tolist(),
            "gains": int((v > 0).sum()), "losses": int((v < 0).sum())}


def loaded_code(role, plan):
    if role in fit.ROLES:
        _, work, lock = layout(CODE)
    elif role == FULL:
        work, lock = full_code.WORK, full_code.LOCK
    else:
        work, lock = code.WORK, code.LOCK
    with patch.multiple(code, WORK=work, LOCK=lock):
        rows, proof = [], {}
        for start in plan["packets"]:
            proof[start] = sha(code.packet_path(role, start))
            rows.extend(code.read_packet(role, start, plan)["rows"])
    return rows, proof


def compare_code(plan, roles):
    books, pins = {}, {}
    for role in (code.ACTION, FULL, *roles):
        books[role], pins[role] = loaded_code(role, plan)
    n = len(books[code.ACTION])
    draws = np.random.default_rng(plan["bootstrap_seed"]).integers(n, size=(plan["bootstrap_samples"], n))
    scores = {r: {m: np.asarray([code.verdict(x, m) for x in rows], dtype=np.int8)
                  for m in plan["paired_criteria"]} for r, rows in books.items()}
    effects = {
        r: {p: {m: contrast(scores[r][m], vals, draws) for m, vals in scores[p].items()}
            for p in (code.ACTION, FULL, MATCH) if p in scores and p != r}
        for r in roles
    }
    return {"cases": n, "counts": {r: {m: int(a.sum()) for m, a in ss.items()} for r, ss in scores.items()},
            "paired": effects, "private_packet_sha256": pins,
            "execution_floor_pass": {r: effects[r][code.ACTION]["execution"]["ci95_pp"][0]
                                     >= plan["code_execution_lower_bound_pp"] for r in roles}}


def loaded_math(role, plan, cases):
    if role in fit.ROLES:
        report, work, lock = layout(MATH)
    elif role == FULL:
        report, work, lock = full_math.REPORT, full_math.WORK, full_math.LOCK
    else:
        report, work, lock = math.REPORT, math.WORK, math.LOCK
    with patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=math.ROWS):
        _, h = NATIVE.model_for(plan, role)
        views, proof = {}, {}
        for group in NATIVE.GROUPS:
            rows = {}
            for start in range(0, len(cases[group]), plan["batch"]):
                ids = [x["id"] for x in cases[group][start:start + plan["batch"]]]
                p, _ = NATIVE.packet_paths(role, group, start)
                proof[str(p)] = sha(p)
                rows.update((x["id"], x) for x in NATIVE.read_result(role, group, start, h, ids))
            views[group] = [rows[x["id"]] for x in cases[group]]
    return views, proof


def compare_math(plan, roles):
    cases = READ(math.ROWS)
    n = len(cases[NATIVE.GROUPS[0]])
    references = (math.ACTION, math.WIDE, FULL)
    books, pins = {}, {}
    for role in (*references, *roles):
        books[role], book = loaded_math(role, plan, cases)
        pins.update(book)
    counts = {r: {math.previous.VIEWS[g]: {"strict": sum(x["strict"] for x in series),
                                         "exact": sum(x["correct"] for x in series),
                                         "eos": sum(x["finish"] == "eos" for x in series)}
                  for g, series in book.items()} for r, book in books.items()}
    draws = np.random.default_rng(plan["seed"]).integers(n, size=(plan["draws"], n))
    arr = {r: np.asarray([[x["strict"] for x in book[g]] for g in NATIVE.GROUPS], dtype=np.int8)
           for r, book in books.items()}
    effects = {}
    for r in roles:
        effects[r] = {}
        for ref in (*references, MATCH):
            if ref not in arr or ref == r:
                continue
            a, b = arr[r], arr[ref]
            effects[r][ref] = {m: contrast(x, y, draws) for m, x, y in zip(
                ("near", "far", "pooled", "far_minus_near"), (a[0], a[1], a.mean(0), a[1] - a[0]),
                (b[0], b[1], b.mean(0), b[1] - b[0]), strict=True,
            )}
    return {"cases": n, "counts": counts, "paired": effects, "packets": pins,
            "pooled_wide_floor_pass": {r: effects[r][math.WIDE]["pooled"]["ci95_pp"][0]
                                       >= plan["math_pooled_lower_bound_pp"] for r in roles}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "compare"))
    parser.add_argument("domain", choices=(CODE, MATH))
    parser.add_argument("--roles", nargs="+", choices=fit.ROLES, default=list(fit.ROLES))
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--group", choices=NATIVE.GROUPS)
    args = parser.parse_args()
    plan = freeze(args.domain)
    report, _, lock = layout(args.domain)
    if args.stage == "run":
        if args.domain == MATH and args.group is None:
            parser.error("--group is required for native math")
        run(args.domain, args.roles, plan, args.gpu, args.group)
    elif args.stage == "compare":
        result = (compare_code if args.domain == CODE else compare_math)(plan, args.roles)
        name = "comparison.json" if set(args.roles) == set(fit.ROLES) else f"comparison_{args.roles[0]}.json"
        path = report / name
        WRITE(path, {"protocol_sha256": sha(lock)} | result)
        print(path, sha(path), result["counts"], result["paired"], flush=True)
    else:
        print(lock, sha(lock), flush=True)
