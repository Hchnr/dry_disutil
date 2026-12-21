"""Evaluate the fixed live-FFN refund on native development and external packets."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import capture_olmo31_live_ffn_funding as live
from scripts import eval_olmo31_global_independent_qk as parent
from scripts import export_olmo31_live_ffn_funding as fit
from scripts.ifeval_run import sha, verify

AR, CODE, NATIVE = parent.arithmetic, parent.code, parent.NATIVE
READ, WRITE, ROLE = fit.READ, fit.WRITE, fit.ROLE
LIVE_PARENT = parent.ROLE


def scope(suite):
    report, work = fit.REPORT / suite, fit.WORK / suite
    return report, work, report / "protocol.json"


def freeze(suite):
    report, work, lock = scope(suite)
    receipt = READ(fit.RECEIPT)
    verify(fit.LOCK, receipt["protocol_sha256"])
    verify(fit.MASK, receipt["selection_sha256"])
    model = receipt["models"][ROLE]
    if not receipt["same_factor_bytes"] or not receipt["same_all_non_ffn_bytes"]:
        raise ValueError("Only FFN-channel substitutions may enter evaluation")
    if suite == "development_audit":
        contract, _ = live.freeze()
        plan = contract | {"model": model}
        extra = (live.LOCK,)
    else:
        baseline = parent.freeze(suite)
        plan = baseline | {"models": baseline["models"] | {ROLE: model}}
        extra = (parent.MATH_LOCK, AR.ROWS) if suite == "math" else (parent.CODE_LOCK,)
    plan = plan | {"pins": {str(p): sha(p) for p in (
        Path(__file__), fit.LOCK, fit.MASK, fit.RECEIPT, *extra)},
        "scope": "Evaluate the already fixed live-path FFN channel swap. Development audit IDs "
                 "were separated before baseline generation and may not drive selection. External cohorts "
                 "keep their exact original native packet geometry, scorer, EOS policy and comparisons. "
                 "No changes to the physical checkpoint are allowed after this protocol."}
    report.mkdir(exist_ok=True, parents=True)
    work.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(lock, plan)
    return plan


def run(suite, plan, gpu, group):
    report, work, lock = scope(suite)
    if suite == "development_audit":
        _, splits = live.freeze()
        with patch.multiple(live, REPORT=report, WORK=work, LOCK=lock):
            live.capture(plan, {group: {"audit": splits[group]["audit"]}}, group, gpu)
    elif suite == "math":
        with patch.multiple(parent, ROLE=ROLE, MATH_REPORT=report, MATH_WORK=work, MATH_LOCK=lock):
            parent.run_math(plan, group, gpu)
    else:
        with patch.multiple(parent, ROLE=ROLE, CODE_REPORT=report, CODE_WORK=work, CODE_LOCK=lock):
            parent.run_code(plan, gpu)


def contrast(after, before, draws):
    d = np.asarray(after, dtype=float) - np.asarray(before)
    return {"delta_pp": float(100 * d.mean()), "ci95_pp": (100 * np.quantile(d[draws].mean(1), [.025, .975])).tolist(),
            "gains": int((d > 0).sum()), "losses": int((d < 0).sum())}


def compare_development():
    out, evidence = {}, {}
    report, _, lock = scope("development_audit")
    for domain in live.VIEWS:
        rows = {}
        for name, directory, protocol in ((LIVE_PARENT, live.REPORT, live.LOCK), (ROLE, report, lock)):
            packet = directory / f"{domain}_trajectories.json"
            receipt = READ(packet)
            verify(protocol, receipt["protocol_sha256"])
            verify(receipt["raw"], receipt["raw_sha256"])
            rows[name] = READ(receipt["raw"])["audit"]
            evidence[str(packet)] = sha(packet)
        left, right = rows[LIVE_PARENT], rows[ROLE]
        if [x["id"] for x in left] != [x["id"] for x in right] or len(left) != 8:
            raise ValueError("Development audit decision order changed")
        out[domain] = {"strict_before": sum(r["strict"] for r in left), "strict_after": sum(r["strict"] for r in right),
                       "same_tokens_and_stop": sum((a["tokens"], a["finish"]) == (b["tokens"], b["finish"])
                                                   for a, b in zip(left, right, strict=True)),
                       "gains": sum((not a["strict"]) and b["strict"] for a, b in zip(left, right, strict=True)),
                       "losses": sum(a["strict"] and (not b["strict"]) for a, b in zip(left, right, strict=True))}
    return {"results": out, "evidence": evidence}


def compare_code(plan):
    _, work, lock = scope("code")
    original, previous = READ(CODE.LOCK), READ(parent.CODE_LOCK)
    prior = READ(parent.CODE_REPORT / "comparison.json")["private_packet_sha256"]
    specs = {ROLE: (work, lock, plan), LIVE_PARENT: (parent.CODE_WORK, parent.CODE_LOCK, previous),
             CODE.ACTION: (CODE.WORK, CODE.LOCK, original), CODE.LARGER: (CODE.WORK, CODE.LOCK, original)}
    raw, receipts = {}, {}
    for name, (base, protocol, contract) in specs.items():
        with patch.multiple(CODE, WORK=base, LOCK=protocol):
            raw[name], receipts[name] = [], {}
            for start in plan["packets"]:
                p = CODE.packet_path(name, start)
                if name != ROLE:
                    verify(p, prior[name][start])
                rows = CODE.read_packet(name, start, contract)["rows"]
                raw[name].extend(rows)
                receipts[name][start] = sha(p)
    selected = [x for page in plan["packets"].values() for x in page]
    for name, checkpoint in plan["dense_archive"].items():
        if checkpoint["admitted"]:
            path = checkpoint["receipt"]
            verify(path, original["pins"][path])
            by_id = {row["id"]: row for row in READ(path)["rows"]}
            raw[name] = [by_id[k] for k in selected]
            receipts[name] = {path: sha(path)}
    criteria = plan["paired_criteria"]
    book = {name: {metric: [CODE.verdict(x, metric) for x in rows] for metric in criteria}
            for name, rows in raw.items()}
    rng = np.random.default_rng(plan["bootstrap_seed"])
    n = len(raw[ROLE])
    draws = rng.integers(n, size=(plan["bootstrap_samples"], n))
    effects = {ref: {m: contrast(book[ROLE][m], book[ref][m], draws) for m in criteria} for ref in book if ref != ROLE}
    return {"counts": {r: {m: int(sum(a)) for m, a in x.items()} for r, x in book.items()}, "paired": effects,
            "private_packet_sha256": receipts,
            "pass_code_floor_vs_action": effects[CODE.ACTION]["execution"]["ci95_pp"][0] >= -5}


def compare_math(plan):
    report, work, lock = scope("math")
    arr, receipts = {}, {}
    ids = [x["id"] for x in READ(AR.ROWS)[NATIVE.GROUPS[0]]]
    root = READ(AR.LOCK)
    previous = READ(parent.MATH_LOCK)
    old = READ(parent.MATH_REPORT / "comparison.json")["packets"]
    channels = {ROLE: (report, work, lock, plan), LIVE_PARENT: (parent.MATH_REPORT, parent.MATH_WORK,
                parent.MATH_LOCK, previous), AR.ACTION: (AR.REPORT, AR.WORK, AR.LOCK, root),
                AR.WIDE: (AR.REPORT, AR.WORK, AR.LOCK, root)}
    for r, (folder, raw, protocol, settings) in channels.items():
        with patch.multiple(NATIVE, REPORT=folder, WORK=raw, LOCK=protocol, ROWS=AR.ROWS):
            arr[r], packets = AR.gather(settings, r, ids)
        if r != ROLE and any(old[k] != v for k, v in packets.items()):
            raise ValueError("The archived arithmetic comparison packet changed")
        receipts |= packets
    n = len(ids)
    draws = np.random.default_rng(plan["seed"]).integers(n, size=(plan["draws"], n))

    def views(x):
        return x[0], x[1], x.mean(0), x[1] - x[0]

    names = ("near", "far", "pooled", "far_minus_near")
    effects = {r: {name: contrast(a, b, draws) for name, a, b in
                   zip(names, views(arr[ROLE]["strict"]), views(y["strict"]), strict=True)}
               for r, y in arr.items() if r != ROLE}
    return {"counts": {r: {m: dict(zip(names[:2], x.sum(1).tolist(), strict=True)) for m, x in d.items()}
                       for r, d in arr.items()}, "paired": effects, "packets": receipts,
            "pass_pooled_math_floor_vs_wide": effects[AR.WIDE]["pooled"]["ci95_pp"][0] >= -5}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("code", "math", "development_audit"))
    p.add_argument("stage", choices=("freeze", "run", "compare"))
    p.add_argument("--gpu", choices=(4, 5), type=int)
    p.add_argument("--group", choices=(*NATIVE.GROUPS, *live.VIEWS))
    args = p.parse_args()
    plan = freeze(args.suite)
    report, _, lock = scope(args.suite)
    if args.stage == "run":
        if args.gpu is None or (args.suite != "code" and args.group is None):
            p.error("Pass the assigned GPU and the native subgroup for non-public-code runs")
        run(args.suite, plan, args.gpu, args.group)
    elif args.stage == "compare":
        method = {"code": compare_code, "math": compare_math,
                  "development_audit": lambda _: compare_development()}[args.suite]
        results = method(plan)
        path = report / "comparison.json"
        WRITE(path, {"protocol_sha256": sha(lock)} | results)
        print(path, sha(path), results.get("counts", results.get("results")), results.get("paired"), flush=True)
    else:
        print(lock, sha(lock), flush=True)
