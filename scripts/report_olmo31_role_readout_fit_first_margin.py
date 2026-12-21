"""Pair the physically frozen large role-fit transfer on previously released checks."""

import argparse
from unittest.mock import patch

from scripts import eval_olmo31_arithmetic_joint_holdout as fresh
from scripts import eval_olmo31_role_readout_fit_compact as compact_report
from scripts import olmo31_role_readout_fit_first_margin as transfer
from scripts import report_olmo31_static_body_sensitive_compact as quality
from scripts.ifeval_run import sha, verify, write_json


OVERLAY, READ, REPORT, HELD = transfer.OVERLAY, transfer.READ, transfer.REPORT, transfer.parent.held


def scored(path, protocol, hash_key, identity, digest, receipts):
    r = READ(path)
    verify(protocol, r["protocol_sha256"])
    if r[identity] != digest:
        raise ValueError(f"Score has unexpected physical checkpoint at {path}")
    verify(r["raw"], r[hash_key])
    receipts[str(path)] = sha(path)
    return READ(r["raw"])


def exact_forks(candidate, old, metrics, edited):
    out = {}
    for group, new_seq in candidate.items():
        a, b = ({r["id"]: r for r in seq} for seq in (new_seq, old[group]))
        if a.keys() != b.keys() or len(a) != len(new_seq):
            raise ValueError("Cannot compare misaligned native sequences")
        diverged, gain, loss = [], [], []
        for key in a:
            x, y = a[key], b[key]
            metric = metrics[group]
            if x[metric] and not y[metric]:
                gain.append(key)
            if y[metric] and not x[metric]:
                loss.append(key)
            xa, ya = x["tokens"] + [x["finish"]], y["tokens"] + [y["finish"]]
            for j, (first, second) in enumerate(zip(xa, ya)):
                if first != second:
                    diverged.append({"id": key, "first_fork": j, "new_token_or_finish": first,
                                     "old_token_or_finish": second, "touches_edited_row": first in edited or second in edited,
                                     "new_metric": x[metric], "old_metric": y[metric], "new_finish": x["finish"],
                                     "old_finish": y["finish"], "new_tokens": len(x["tokens"]), "old_tokens": len(y["tokens"])})
                    break
        out[group] = {"cases": len(a), "gains": gain, "losses": loss, "same_tokens_and_stop": len(a) - len(diverged),
                      "exact_answers": sum(r["correct"] for r in a.values()),
                      "eos": sum(r["finish"] == "eos" for r in a.values()), "forks": diverged}
    return out


def public_report(plan, new_model):
    _, benchmark, archive = OVERLAY.public.freeze()
    receipts, results = {}, {}
    fit = transfer.fitted.SOURCE.parent / "public_code"
    small = transfer.fitted.REPORT
    small_audit = READ(small / "physical_audit.json")
    for part in ("code", "signature"):
        new = scored(REPORT / f"{part}.json", transfer.LOCK, "raw_sha256", "model_sha256", new_model, receipts)
        spec = OVERLAY.public.cases(benchmark, archive, part)
        refs = {
            "fitted_dense": scored(fit / "fit" / f"{part}.json", fit / "protocol.json", "sha256", "model",
                                   plan["dense_static"]["shards"], receipts),
            "fitted_small": scored(small / f"public_{part}.json", small / "public_protocol.json", "raw_sha256",
                                   "model_sha256", small_audit["model_sha256"], receipts),
            "dense_single_row": {k: list(config[3].values()) for k, config in spec.items()},
        }
        old = transfer.parent.REPORT / f"{part}.json"
        if old.exists():
            refs["unfitted_large"] = scored(old, transfer.parent.LOCK, "raw_sha256", "model_sha256",
                                            plan["old_compact"]["model_sha256"], receipts)
        metrics = {g: config[4] for g, config in spec.items()}
        summary = quality.summarize(new, refs, tuple(spec), metrics, 87201, 30000, -5)
        summary["trajectories"] = {role: exact_forks(new, reference, metrics, plan["row_ids"])
                                    for role, reference in refs.items()}
        if part == "code":
            openings = {g: {r["id"] for r in v if r["tokens"] and r["tokens"][0] == 74694}
                        for g, v in new.items()}
            summary["lost_code_openings_vs_fitted_dense"] = sum(
                r["tokens"][0] == 74694 and r["id"] not in openings[g]
                for g, rows in refs["fitted_dense"].items() for r in rows if r["tokens"])
        results[part] = summary
    write_json(REPORT / "public_comparison.json", {"protocol_sha256": sha(transfer.LOCK), "model_sha256": new_model,
                                                  "receipts": receipts, "results": results})
    print({k: {f: v[f] for f in ("counts", "paired")} for k, v in results.items()}, flush=True)


def math_report(plan, new_model):
    base, legacy = HELD.freeze()
    receipts, new = {}, {}
    parent_plan = transfer.parent.freeze()
    old_small = READ(OVERLAY.REPORT / "physical_audit.json")["model_sha256"]
    specs = {"math_forward": base["models"]["math_forward"]["shards"], "forward": parent_plan["dense_static"]["shards"],
             "overlay": {OVERLAY.MODEL: old_small}}
    refs = {role: {} for role in (*specs, "unfitted_large")}
    for group in transfer.parent.GROUPS:
        new[group] = scored(REPORT / f"{group}.json", transfer.LOCK, "raw_sha256", "model_sha256", new_model, receipts)[group]
        refs["unfitted_large"][group] = scored(transfer.parent.REPORT / f"{group}.json", transfer.parent.LOCK,
                                               "raw_sha256", "model_sha256", plan["old_compact"]["model_sha256"], receipts)[group]
        for role, expected in specs.items():
            refs[role][group] = scored(HELD.REPORT / f"{role}_{group}.json", HELD.LOCK, "sha256", "checkpoint",
                                       expected, receipts)
    groups = transfer.parent.GROUPS
    metrics = {g: "strict" for g in groups}
    ids = {r["id"] for r in READ(HELD.ROWS)[groups[0]]}
    if legacy["cases"] != len(ids) or any({r["id"] for r in by} != ids or len(by) != len(ids) for by in new.values()):
        raise ValueError("The 48 archived math IDs are incomplete")
    summary = quality.summarize(new, refs, groups, metrics, legacy["seed"], legacy["resamples"], legacy["noninferiority_lower_pp"])
    summary["trajectories"] = {role: exact_forks(new, reference, metrics, plan["row_ids"]) for role, reference in refs.items()}
    write_json(REPORT / "released_math_comparison.json", {"protocol_sha256": sha(transfer.LOCK),
               "model_sha256": new_model, "receipts": receipts, "results": summary})
    print({k: summary[k] for k in ("counts", "paired")}, flush=True)


def fresh_report(new_model):
    with patch.multiple(fresh.native, REPORT=fresh.REPORT, WORK=fresh.WORK, LOCK=fresh.LOCK, ROWS=fresh.ROWS,
                        freeze=fresh.freeze), patch.object(compact_report, "held", fresh.native):
        plan = fresh.freeze()
        model, _ = fresh.native.model_for(plan, fresh.PENDING_ROLE)
        if model["shards"] != {OVERLAY.MODEL: new_model}:
            raise ValueError("The prospective joint role used another checkpoint")
        refs = ("role_readout_fit", "role_readout_fit_compact", fresh.native.BASE)
        compact_report.author_pair(fresh.PENDING_ROLE, refs, REPORT / "fresh_author_math_comparison.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("public", "math", "fresh"))
    args = cli.parse_args()
    plan = transfer.freeze()
    audited = READ(transfer.PHYSICAL)
    verify(transfer.LOCK, audited["protocol_sha256"])
    if args.mode == "fresh":
        fresh_report(audited["model_sha256"])
    else:
        (public_report if args.mode == "public" else math_report)(plan, audited["model_sha256"])
