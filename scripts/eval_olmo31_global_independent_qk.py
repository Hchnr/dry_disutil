"""Evaluate the fixed global Q/K factor artifact on archived arithmetic and code."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from scripts import eval_olmo31_distance_arithmetic_replication as arithmetic
from scripts import eval_olmo31_shared_qk_public as local_code
from scripts import eval_olmo31_shared_qk_replication as local_math
from scripts import eval_olmo31_tail5098_public_humaneval as code
from scripts import export_olmo31_global_independent_qk as artifact
from scripts.ifeval_run import sha, verify

MATH_REPORT = artifact.REPORT / "arithmetic_replication"
CODE_REPORT = artifact.REPORT / "public_humaneval"
MATH_WORK = artifact.WORK / "arithmetic_replication"
CODE_WORK = artifact.WORK / "public_humaneval"
MATH_LOCK, CODE_LOCK = MATH_REPORT / "protocol.json", CODE_REPORT / "protocol.json"
ROLE, LOCAL = artifact.ROLE, local_math.ROLE
NATIVE, READ, WRITE = arithmetic.NATIVE, artifact.READ, artifact.WRITE


def freeze(kind):
    lock, work = (MATH_LOCK, MATH_WORK) if kind == "math" else (CODE_LOCK, CODE_WORK)
    if lock.exists():
        protocol = READ(lock)
        for p, digest in protocol["pins"].items():
            verify(p, digest)
        return protocol
    receipt = READ(artifact.RECEIPT)
    verify(artifact.LOCK, receipt["protocol_sha256"])
    model = receipt["models"][ROLE]
    if kind == "math":
        frozen = arithmetic.freeze()
        baseline = frozen["models"][arithmetic.ACTION]
        paths = (arithmetic.LOCK, arithmetic.ROWS, Path(NATIVE.__file__), Path(arithmetic.__file__),
                 local_math.LOCK, local_math.REPORT / "comparison.json", local_math.REF_RESULT)
    else:
        frozen = code.freeze()
        baseline = frozen["models"][code.ACTION]
        paths = (code.LOCK, Path(code.__file__), local_code.LOCK, local_code.REPORT / "comparison.json",
                 code.REPORT / "comparison.json")
    verify(local_math.LOCK, READ(local_math.REPORT / "comparison.json")["protocol_sha256"])
    verify(local_code.LOCK, READ(local_code.REPORT / "comparison.json")["protocol_sha256"])
    if model["parameters"] > baseline["parameters"] or (
        model["metadata"]["tokenizer.json"] != baseline["metadata"]["tokenizer.json"]
    ):
        raise ValueError("The fixed global factor artifact changed budget or tokenizer")
    protocol = frozen | {
        "pins": {str(p): sha(p) for p in (Path(__file__), artifact.LOCK, artifact.RECEIPT, *paths)},
        "models": frozen["models"] | {ROLE: model},
        "scope": "Supplementary, never-fitting checkpoint under the original paired packet geometry. "
                 "The candidate was selected by the prior FP64 weight-only spectrum and storage budget. "
                 "Compare to action and layer-local shared factors, holding the exact FFN cuts, base "
                 "Q/K compensation and output head fixed between the two factor artifacts.",
    }
    work.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(lock, protocol)
    return protocol


def run_math(plan, group, gpu):
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        patch.multiple(NATIVE, REPORT=MATH_REPORT, WORK=MATH_WORK, LOCK=MATH_LOCK, ROWS=arithmetic.ROWS,
                       load_variable=load_independent_qk_residual),
        lease.open("a") as handle,
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        NATIVE.run(plan, ROLE, group, gpu)


def compare_math(plan):
    archived = READ(local_math.REF_RESULT)["packets"] | READ(local_math.REPORT / "comparison.json")["packets"]
    source = READ(arithmetic.LOCK)
    rows = READ(arithmetic.ROWS)
    ids = [r["id"] for r in rows[NATIVE.GROUPS[0]]]
    if any([r["id"] for r in rows[g]] != ids for g in NATIVE.GROUPS):
        raise ValueError("Paired arithmetic distances changed their episode order")
    locations = {
        ROLE: (plan, MATH_REPORT, MATH_WORK, MATH_LOCK),
        LOCAL: (READ(local_math.LOCK), local_math.REPORT, local_math.WORK, local_math.LOCK),
    }
    for r in (arithmetic.ACTION, arithmetic.WIDE, arithmetic.JOINT, arithmetic.PRISTINE):
        locations[r] = (source, arithmetic.REPORT, arithmetic.WORK, arithmetic.LOCK)
    results, packets = {}, {}
    for role, (cohort, report, work, lock) in locations.items():
        with patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=arithmetic.ROWS):
            results[role], receipts = arithmetic.gather(cohort, role, ids)
        if role != ROLE:
            for p, digest in receipts.items():
                if archived[p] != digest:
                    raise ValueError("The archived arithmetic baseline packet digest changed")
        packets |= receipts
    counts = {r: {k: dict(zip(("near", "far"), m.sum(axis=1).tolist(), strict=True))
                  for k, m in arrays.items()} for r, arrays in results.items()}
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    paired = {}
    for role, grades in results.items():
        if role == ROLE:
            continue
        near, far = results[ROLE]["strict"] - grades["strict"]
        entry = {name: arithmetic.paired(diff, draws) for name, diff in (
            ("near", near), ("far", far), ("pooled", (near + far) / 2), ("far_minus_near", far - near)
        )}
        entry["far_gains_losses"] = [int((far > 0).sum()), int((far < 0).sum())]
        paired[role] = entry
    result = {"protocol_sha256": sha(MATH_LOCK), "counts": counts, "paired": paired, "packets": packets}
    WRITE(MATH_REPORT / "comparison.json", result)
    print(counts, paired, flush=True)


def run_code(plan, gpu):
    with patch.multiple(code, WORK=CODE_WORK, REPORT=CODE_REPORT, LOCK=CODE_LOCK,
                        load_variable=load_independent_qk_residual):
        code.run(plan, (ROLE,), gpu)


def compare_code(plan):
    original, previous = READ(code.LOCK), READ(local_code.LOCK)
    new = (plan, CODE_WORK, CODE_LOCK)
    readers = {
        ROLE: new,
        LOCAL: (previous, local_code.WORK, local_code.LOCK),
        **{r: (original, code.WORK, code.LOCK) for r in code.ROLES},
    }
    archive = READ(local_code.REPORT / "comparison.json")["private_packet_sha256"]
    with patch.multiple(code, LOCK=CODE_LOCK):
        observed = {}
        for role, (cohort, work, lock) in readers.items():
            with patch.multiple(code, WORK=work, LOCK=lock):
                observed[role] = {}
                for start in plan["packets"]:
                    path = code.packet_path(role, start)
                    if role != ROLE:
                        verify(path, archive[role][start])
                    observed[role][start] = path

        def get_packet(role, start, _unused):
            cohort, work, lock = readers[role]
            with patch.multiple(code, WORK=work, LOCK=lock):
                return packet_reader(role, start, cohort)

        packet_reader = code.read_packet
        with patch.multiple(code, REPORT=CODE_REPORT, SUMMARY=CODE_REPORT / "comparison.json",
                            ACTION=ROLE, ROLES=tuple(readers),
                            read_packet=get_packet, packet_path=lambda role, start: observed[role][start]):
            code.compare(plan | {"models": plan["models"] | {LOCAL: previous["models"][LOCAL]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("math", "code"))
    parser.add_argument("stage", choices=("freeze", "run", "compare"))
    parser.add_argument("--group", choices=NATIVE.GROUPS)
    parser.add_argument("--gpu", type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    plan = freeze(args.suite)
    if args.stage == "run":
        if args.suite == "math":
            if args.group is None:
                raise ValueError("Specify the frozen near or far group")
            run_math(plan, args.group, args.gpu)
        else:
            run_code(plan, args.gpu)
    elif args.stage == "compare":
        compare_math(plan) if args.suite == "math" else compare_code(plan)
    else:
        lock = MATH_LOCK if args.suite == "math" else CODE_LOCK
        print(lock, sha(lock), flush=True)
