"""Evaluate the two late-only allocations with frozen native arithmetic and code inputs."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.olmo_layerwise_qk_residual import load_layerwise_qk_residual
from scripts import eval_olmo31_global_independent_qk as independent
from scripts import eval_olmo31_global_qk_original_distance as original
from scripts import eval_olmo31_global_shared_qk as shared
from scripts import eval_olmo31_global_shared_qk_public as shared_code
from scripts import eval_olmo31_shared_qk_public as local_code
from scripts import eval_olmo31_shared_qk_replication as local
from scripts import eval_olmo31_tail5098_public_humaneval as code
from scripts import export_olmo31_late_rank_qk_residual as artifact
from scripts.ifeval_run import sha, verify

OLD, NEW = original.old, original.rep
NATIVE, READ, WRITE = original.NATIVE, artifact.READ, artifact.WRITE
ROLES = tuple(artifact.MODES.values())
SUITES = ("original", "replication", "public_humaneval")


def roots(suite):
    return artifact.REPORT / suite, artifact.WORK / suite, artifact.REPORT / suite / "protocol.json"


def references(suite):
    if suite == "original":
        old = READ(OLD.LOCK)
        g = READ(original.LOCK)
        locations = {r: (old, OLD.REPORT, OLD.WORK, OLD.LOCK, OLD.REPORT / "comparison.json", "packets")
                     for r in (OLD.ACTION, OLD.LARGER)}
        local_plan = old | {"models": old["models"] | READ(artifact.local.RECEIPT)["models"]}
        locations[artifact.local.ROLE] = (local_plan, artifact.local.REPORT, artifact.local.WORK,
                                          artifact.local.LOCK, artifact.local.REPORT / "comparison.json", "receipts")
        for r in original.ARMS:
            locations[r] = g, original.REPORT, original.WORK, original.LOCK, original.REPORT / "comparison.json", "packets"
        return locations
    locations = {
        r: (READ(NEW.LOCK), NEW.REPORT, NEW.WORK, NEW.LOCK, local.REF_RESULT, "packets")
        for r in (NEW.ACTION, NEW.WIDE)
    }
    for r, report, work, lock in (
        (local.ROLE, local.REPORT, local.WORK, local.LOCK),
        (independent.ROLE, independent.MATH_REPORT, independent.MATH_WORK, independent.MATH_LOCK),
        (shared.ROLE, shared.REPORT, shared.WORK, shared.LOCK),
    ):
        locations[r] = READ(lock), report, work, lock, report / "comparison.json", "packets"
    return locations


def code_references():
    return {
        **{role: (READ(code.LOCK), code.WORK, code.LOCK, local_code.REPORT / "comparison.json")
           for role in code.ROLES},
        local_code.ROLE: (READ(local_code.LOCK), local_code.WORK, local_code.LOCK,
                          local_code.REPORT / "comparison.json"),
        independent.ROLE: (READ(independent.CODE_LOCK), independent.CODE_WORK, independent.CODE_LOCK,
                           independent.CODE_REPORT / "comparison.json"),
        shared.ROLE: (READ(shared_code.LOCK), shared_code.WORK, shared_code.LOCK,
                      shared_code.REPORT / "comparison.json"),
    }


def freeze(suite):
    _, work, lock = roots(suite)
    if lock.exists():
        plan = READ(lock)
        for path, digest in plan["pins"].items():
            verify(path, digest)
        return plan
    record = READ(artifact.RECEIPT)
    verify(artifact.LOCK, record["protocol_sha256"])
    original_panel = OLD if suite == "original" else NEW
    public = suite == "public_humaneval"
    if public:
        baseline = code.freeze()
        reference = baseline["models"][code.ACTION]
        relevant = (p for _, _, lock_, decision in code_references().values() for p in (lock_, decision))
        extra = (code.LOCK, Path(code.__file__))
    else:
        baseline = original_panel.freeze()
        reference = baseline["models"][original_panel.ACTION]
        relevant = (p for _, _, _, lock_, decision, _ in references(suite).values() for p in (lock_, decision))
        extra = (original_panel.LOCK, original_panel.ROWS, Path(original_panel.__file__), Path(NATIVE.__file__))
    for spec in record["models"].values():
        if spec["parameters"] > reference["parameters"] or spec["metadata"]["tokenizer.json"] != (
            reference["metadata"]["tokenizer.json"]
        ):
            raise ValueError("A fixed candidate exceeds the physical budget or changes token IDs")
    files = (Path(__file__), artifact.LOCK, artifact.RECEIPT, *extra, *relevant)
    plan = baseline | {
        "pins": {str(f): sha(f) for f in files},
        "models": baseline["models"] | record["models"],
        "candidate_roles": list(ROLES), "suite": suite,
        "scope": "Frozen follow-up to the published global-vs-local study. Existing evaluation outcomes "
                 "motivated holding the first half exactly, but no row, score, prompt, or activation "
                 "is consumed by factor construction or the budget solver. Test both late allocations "
                 "under original native B8 or B24 settings and reproduce all paired comparisons.",
    }
    work.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(lock, plan)
    print(lock, sha(lock), flush=True)
    return plan


def run(plan, suite, role, group, gpu):
    report, work, lock = roots(suite)
    if suite == "public_humaneval":
        with patch.multiple(code, WORK=work, REPORT=report, LOCK=lock, load_variable=load_layerwise_qk_residual):
            code.run(plan, (role,), gpu)
        return
    bank = OLD.ROWS if suite == "original" else NEW.ROWS
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=bank,
                       load_variable=load_layerwise_qk_residual),
        lease.open("a") as handle,
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        NATIVE.run(plan, role, group, gpu)


def math_results(suite, plan):
    paths = roots(suite)
    bank = OLD.ROWS if suite == "original" else NEW.ROWS
    prompts = READ(bank)
    ids = [row["id"] for row in prompts[NATIVE.GROUPS[0]]]
    if len(ids) != 48 or any([r["id"] for r in prompts[g]] != ids for g in NATIVE.GROUPS):
        raise ValueError("The original paired evaluation geometry changed")
    where = references(suite) | {r: (plan, *paths, None, None) for r in ROLES}
    endpoints, receipts = {}, {}
    for role, (scope, report, work, lock, proof, key) in where.items():
        with patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=bank):
            endpoints[role], evidence = NEW.gather(scope, role, ids)
        if proof:
            data = READ(proof)
            verify(lock, data["protocol_sha256"])
            if any(data[key][p] != digest for p, digest in evidence.items()):
                raise ValueError(f"An archived {suite}/{role} packet changed")
        receipts |= evidence
    return endpoints, receipts


def math_compare(plan, suite):
    report, _, lock = roots(suite)
    endpoints, receipts = math_results(suite, plan)
    counts = {r: {k: dict(zip(("near", "far"), x.sum(1).tolist(), strict=True)) for k, x in values.items()}
              for r, values in endpoints.items()}
    n = plan.get("n_underlying_tasks", 48)
    samples = np.random.default_rng(plan["seed"]).integers(n, size=(plan["draws"], n))
    comparisons = {}
    for arm in ROLES:
        comparisons[arm] = {}
        for role, v in endpoints.items():
            if role == arm:
                continue
            near, far = endpoints[arm]["strict"] - v["strict"]
            comparisons[arm][role] = {label: NEW.paired(vec, samples) for label, vec in (
                ("near", near), ("far", far), ("pooled", (near + far) * .5), ("far_minus_near", far - near),
            )}
    result = {"protocol_sha256": sha(lock), "counts": counts, "paired": comparisons, "packets": receipts}
    WRITE(report / "comparison.json", result)
    print(counts, comparisons, flush=True)


def code_compare(plan):
    report, work, lock = roots("public_humaneval")
    expected = code_references()
    environments = {r: v[:3] for r, v in expected.items()} | {r: (plan, work, lock) for r in ROLES}
    loaded, evidence = {}, {}
    for role, (scope, directory, registration) in environments.items():
        with patch.multiple(code, WORK=directory, LOCK=registration):
            if role in expected:
                archive = READ(expected[role][-1])["private_packet_sha256"][role]
                for p in plan["packets"]:
                    verify(code.packet_path(role, p), archive[p])
            loaded[role] = [row for p in plan["packets"] for row in code.read_packet(role, p, scope)["rows"]]
            evidence[role] = {p: sha(code.packet_path(role, p)) for p in plan["packets"]}
    counts, observed = {}, {}
    for role, rows in loaded.items():
        scores = {t: np.array([code.verdict(r, t) for r in rows], dtype=int) for t in plan["paired_criteria"]}
        counts[role] = {k: int(a.sum()) for k, a in scores.items()}
        observed[role] = scores
    expected_ids = [r["id"] for r in loaded[code.ACTION]]
    if any([a["id"] for a in rows] != expected_ids for rows in loaded.values()):
        raise ValueError("Public code packet order changed")
    n = len(expected_ids)
    draws = np.random.default_rng(plan["bootstrap_seed"]).integers(n, size=(plan["bootstrap_samples"], n))
    comparisons = {
        arm: {role: {k: NEW.paired(scores[k] - other[k], draws) for k in scores}
              for role, other in observed.items() if role != arm}
        for arm, scores in observed.items() if arm in ROLES
    }
    result = {"protocol_sha256": sha(lock), "counts": counts, "paired": comparisons,
              "private_packet_sha256": evidence}
    WRITE(report / "comparison.json", result)
    print(counts, comparisons, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=SUITES)
    cli.add_argument("stage", choices=("freeze", "run", "compare"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--group", choices=NATIVE.GROUPS)
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    contract = freeze(args.suite)
    if args.stage == "run":
        if args.role is None or args.gpu is None or (args.suite != "public_humaneval" and args.group is None):
            cli.error("Specify a frozen role, GPU and, for native math, distance")
        run(contract, args.suite, args.role, args.group, args.gpu)
    elif args.stage == "compare":
        code_compare(contract) if args.suite == "public_humaneval" else math_compare(contract, args.suite)
