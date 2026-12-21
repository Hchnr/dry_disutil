"""Run the same native arithmetic and code fixtures for the fixed lag-operator arms."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_distance_arithmetic_holdout as arithmetic
from scripts import eval_olmo31_tail5098_public_humaneval as code
from scripts import export_olmo31_lag_operator_swaps as candidate
from scripts.ifeval_run import sha, verify

REPORT, WORK = candidate.REPORT / "quality", candidate.WORK / "quality"
LOCK, READ, WRITE = REPORT / "protocol.json", candidate.READ, candidate.WRITE
AR, CO = "arithmetic", "code"
NATIVE = arithmetic.native
HIGH, CONTROL = candidate.ROLES


def freeze():
    if LOCK.exists():
        frozen = READ(LOCK)
        for p, digest in frozen["pins"].items():
            verify(p, digest)
        return frozen
    model_proof = READ(candidate.RECEIPT)
    verify(candidate.LOCK, model_proof["protocol_sha256"])
    verify(candidate.MASK, model_proof["mask_sha256"])
    settings = {AR: arithmetic.freeze(), CO: code.freeze()}
    for role, spec in model_proof["models"].items():
        if (
            spec["parameters"] != settings[AR]["models"][arithmetic.ACTION]["parameters"]
            or spec["full_head_sha256"] != settings[CO]["head_sha256_required"]
            or spec["metadata"]["tokenizer.json"] !=
            settings[AR]["models"][arithmetic.ACTION]["metadata"]["tokenizer.json"]
        ):
            raise ValueError(f"Candidate failed the fixed budget, entire output head, or tokenizer check: {role}")
    models = {role: NATIVE.model_record(model_proof["models"][role]) for role in candidate.ROLES}
    locked = {
        "pins": {str(p): sha(p) for p in (
            Path(__file__), candidate.LOCK, candidate.MASK, candidate.RECEIPT, arithmetic.LOCK, arithmetic.ROWS,
            code.LOCK, Path(NATIVE.__file__), Path(code.__file__), Path(arithmetic.__file__),
        )},
        "models": models, "code_preservation_floor_pp": -5,
        "scope": "Both matched weight-only candidates are committed before scoring. Reuse all original 48 "
                 "near/far arithmetic pairs and all 92 preselected HumanEval tasks at their original native "
                 "batch shapes. Measure far strict and the far-minus-near effect versus the action checkpoint "
                 "and against the lower-band exchange. Use the 1.612 percent arm as larger-budget context. "
                 "Test code execution and natural EOS; compare execution with the original action arm with "
                 "a paired -5 point preservation floor. Fresh replicated arithmetic is frozen separately.",
    }
    for kind in (AR, CO):
        (REPORT / kind).mkdir(exist_ok=True, parents=True)
        (WORK / kind).mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, locked)
    return locked


def run(plan, mode, role, gpu, group=None):
    if mode == CO:
        control = READ(code.LOCK)
        control["models"].update(plan["models"])
        with patch.multiple(code, LOCK=LOCK, WORK=WORK / CO, REPORT=REPORT / CO):
            code.run(control, [role], gpu)
    elif group:
        control = READ(arithmetic.LOCK)
        control["models"].update(plan["models"])
        lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            patch.multiple(NATIVE, LOCK=LOCK, REPORT=REPORT / AR, WORK=WORK / AR, ROWS=arithmetic.ROWS),
            lease.open("a") as handle,
        ):
            fcntl.flock(handle, fcntl.LOCK_EX)
            NATIVE.run(control, role, group, gpu)
    else:
        raise ValueError("Native arithmetic requires one original group")


def arithmetic_packets():
    original = READ(arithmetic.LOCK)
    bank = READ(arithmetic.ROWS)
    views = NATIVE.GROUPS
    cached = READ(arithmetic.REPORT / "comparison.json")["packets"]
    rowsets, evidence = {}, {}
    for role in (HIGH, CONTROL, arithmetic.ACTION, arithmetic.LARGER):
        new = role in candidate.ROLES
        lock = LOCK if new else arithmetic.LOCK
        report = REPORT / AR if new else arithmetic.REPORT
        work = WORK / AR if new else arithmetic.WORK
        rowsets[role] = {}
        with patch.multiple(NATIVE, LOCK=lock, REPORT=report, WORK=work, ROWS=arithmetic.ROWS):
            for group in views:
                rows = {}
                for start in range(0, len(bank[group]), original["batch"]):
                    ids = [x["id"] for x in bank[group][start:start + original["batch"]]]
                    path, _ = NATIVE.packet_paths(role, group, start)
                    if not new:
                        verify(path, cached[str(path)])
                    packet = NATIVE.read_result(role, group, start, sha(lock), ids)
                    rows.update((r["id"], r) for r in packet)
                    evidence[str(path)] = sha(path)
                rowsets[role][group] = [rows[x["id"]] for x in bank[group]]
    return rowsets, evidence


def paired(delta, samples):
    return {"delta_pp": float(100 * delta.mean()),
            "ci95_pp": (100 * np.quantile(delta[samples].mean(-1), [.025, .975])).tolist()}


def compare_arithmetic():
    rows, packets = arithmetic_packets()
    src = READ(arithmetic.LOCK)
    groups = src["groups"]
    keys = {"strict": lambda a: a["strict"], "exact": lambda a: a["correct"],
            "eos": lambda a: a["finish"] == "eos"}
    metrics = {r: {k: np.array([[fn(x) for x in book[g]] for g in groups], dtype=int)
                   for k, fn in keys.items()} for r, book in rows.items()}
    counts = {r: {k: a.sum(1).tolist() for k, a in m.items()} for r, m in metrics.items()}
    n = src["n_underlying_tasks"]
    samples = np.random.default_rng(src["seed"]).integers(n, size=(src["draws"], n))
    effects = {}
    comparisons = ((HIGH, CONTROL), *((r, s) for r in candidate.ROLES
                                      for s in (arithmetic.ACTION, arithmetic.LARGER)))
    for left, right in comparisons:
        delta = metrics[left]["strict"] - metrics[right]["strict"]
        effects[f"{left}_vs_{right}"] = {
            "near": paired(delta[0], samples), "far": paired(delta[1], samples),
            "pooled": paired(delta.mean(0), samples), "far_minus_near": paired(delta[1] - delta[0], samples),
            "gains_by_distance": (delta > 0).sum(1).tolist(),
            "losses_by_distance": (delta < 0).sum(1).tolist(),
        }
    return {"counts_near_far": counts, "paired": effects, "packets": packets}


def compare_code(fixed):
    src = READ(code.LOCK)
    rows, evidence = {}, {}
    for r in (HIGH, CONTROL, code.ACTION, code.PRISTINE):
        new = r in candidate.ROLES
        run_lock, work = (LOCK, WORK / CO) if new else (code.LOCK, code.WORK)
        rows[r] = []
        with patch.multiple(code, LOCK=run_lock, WORK=work):
            for start in src["packets"]:
                packet = code.read_packet(r, start, src)
                path = code.packet_path(r, start)
                evidence[str(path)] = sha(path)
                rows[r].extend(packet["rows"])
    metrics = {role: {
        k: np.array([code.verdict(r, k) for r in items], dtype=int)
        for k in src["paired_criteria"]
    } for role, items in rows.items()}
    n = len(rows[code.ACTION])
    samples = np.random.default_rng(src["bootstrap_seed"]).integers(n, size=(src["bootstrap_samples"], n))
    out = {}
    for left, right in ((HIGH, CONTROL), *((r, s) for r in candidate.ROLES for s in (code.ACTION, code.PRISTINE))):
        comparison = {k: paired(v - metrics[right][k], samples) for k, v in metrics[left].items()}
        d = metrics[left]["execution"] - metrics[right]["execution"]
        comparison["execution_gains_losses"] = [int((d > 0).sum()), int((d < 0).sum())]
        comparison["exact_output_token_matches"] = sum(
            a["tokens"] == b["tokens"] and a["eos"] == b["eos"]
            for a, b in zip(rows[left], rows[right], strict=True)
        )
        if right == code.ACTION:
            comparison["passes_execution_floor"] = (
                comparison["execution"]["ci95_pp"][0] >= fixed["code_preservation_floor_pp"]
            )
        out[f"{left}_vs_{right}"] = comparison
    counts = {r: {k: int(v.sum()) for k, v in m.items()} for r, m in metrics.items()}
    return {"counts": counts, "paired": out, "private_packets": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    for task in (AR, CO):
        s = sub.add_parser(task)
        s.add_argument("role", choices=candidate.ROLES)
        s.add_argument("--gpu", type=int, required=True)
        if task == AR:
            s.add_argument("group", choices=NATIVE.GROUPS)
    comp = sub.add_parser("compare")
    comp.add_argument("kind", choices=(AR, CO))
    args = parser.parse_args()
    plan = freeze()
    if args.stage in (AR, CO):
        run(plan, args.stage, args.role, args.gpu, getattr(args, "group", None))
    elif args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    else:
        result = compare_code(plan) if args.kind == CO else compare_arithmetic()
        path = REPORT / args.kind / "comparison.json"
        WRITE(path, {"protocol_sha256": sha(LOCK)} | result)
        print(path, sha(path), result.get("counts", result.get("counts_near_far")), flush=True)
