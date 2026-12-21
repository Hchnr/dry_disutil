"""Measure the two 6.477% FFN descendants against frozen exact-input references."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from scripts import eval_olmo31_distance_arithmetic_replication as replication
from scripts import eval_olmo31_global_independent_qk as independent
from scripts import eval_olmo31_global_qk_original_distance as original_distance
from scripts import eval_olmo31_tail5098_public_humaneval as code
from scripts import export_olmo31_independent_ffn_frontier as artifact
from scripts import score_olmo31_global_independent_utility as parent_utility
from scripts import score_olmo31_shared_qk_utility as utility
from scripts.ifeval_run import sha, verify

ARITH = original_distance.old
NATIVE = ARITH.native
READ, WRITE = artifact.parent.READ, artifact.parent.WRITE
PARENT = independent.ROLE
UTILITY = ("utility", "math", "code")
PHYSICAL = artifact.parent.RECEIPT


def paths(suite):
    report = artifact.ROOT / suite
    work = artifact.WORK / suite
    work.mkdir(exist_ok=True, parents=True, mode=0o700)
    return report, work, report / "protocol.json"


def freeze(suite):
    _, _, lock = paths(suite)
    if lock.exists():
        protocol = READ(lock)
        for p, digest in protocol["pins"].items():
            verify(p, digest)
        return protocol
    receipt = READ(artifact.RECEIPT)
    verify(artifact.LOCK, receipt["protocol_sha256"])
    parent = READ(PHYSICAL)["models"][PARENT]
    models = receipt["models"]
    for name in artifact.ARMS:
        model = models[name]
        if (model["parameters"] >= parent["parameters"]
                or model["metadata"]["tokenizer.json"] != parent["metadata"]["tokenizer.json"]
                or model["shards"][artifact.FACTOR_FILE] != parent["shards"][artifact.FACTOR_FILE]):
            raise ValueError("A new arm lost the registered compression budget or changed the Q/K sidecar")
    if len({x["parameters"] for x in models.values()}) != 1:
        raise ValueError("Fold and slice arms do not have identical physical budgets")
    if suite == "utility":
        reference = READ(parent_utility.LOCK)
        other = parent_utility.REPORT / "comparison.json"
        verify(parent_utility.LOCK, READ(other)["protocol_sha256"])
        config = reference | {
            "parameters": reference["parameters"] | {r: x["parameters"] for r, x in models.items()},
            "model_paths": reference["model_paths"] | {r: x["path"] for r, x in models.items()},
            "frozen_files": reference["frozen_files"] | {r: utility._inventory(x) for r, x in models.items()},
        }
        inputs = (parent_utility.LOCK, Path(utility.__file__), utility.BASE_PROTOCOL, other)
    elif suite == "math":
        current = READ(original_distance.LOCK)
        other = original_distance.REPORT / "comparison.json"
        verify(original_distance.LOCK, READ(other)["protocol_sha256"])
        config = current | {"models": current["models"] | models}
        inputs = (original_distance.LOCK, ARITH.LOCK, ARITH.ROWS, other, Path(NATIVE.__file__))
    else:
        previous = READ(independent.CODE_LOCK)
        other = independent.CODE_REPORT / "comparison.json"
        verify(independent.CODE_LOCK, READ(other)["protocol_sha256"])
        config = previous | {"models": previous["models"] | models}
        inputs = (independent.CODE_LOCK, code.LOCK, other, Path(code.__file__))
    dependencies = (Path(__file__), artifact.LOCK, artifact.RECEIPT, PHYSICAL, *inputs)
    config |= {"pins": {str(p): sha(p) for p in dependencies}, "roles": list(artifact.ARMS),
               "scope": "Matched budget slice/fold, existing identical prompts and scoring. Compare each "
                        "arm with the 5.098% independently factorized parent and the other new arm."}
    WRITE(lock, config)
    return config


def run(suite, plan, role, group, gpu):
    report, work, lock = paths(suite)
    if suite == "utility":
        with patch.multiple(utility, LOCAL=role, WORK=work, REPORT=report, LOCK=lock,
                            load_shared_qk_residual=load_independent_qk_residual):
            utility.run(plan, role, utility.TASKS, gpu)
    elif suite == "math":
        lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            patch.multiple(NATIVE, WORK=work, REPORT=report, LOCK=lock, ROWS=ARITH.ROWS,
                           load_variable=load_independent_qk_residual),
            lease.open("a") as handle,
        ):
            fcntl.flock(handle, fcntl.LOCK_EX)
            NATIVE.run(plan, role, group, gpu)
    else:
        with patch.multiple(code, REPORT=report, WORK=work, LOCK=lock, load_variable=load_independent_qk_residual):
            code.run(plan, (role,), gpu)


def compare_utility(plan):
    report, work, lock = paths("utility")
    parent_plan = READ(parent_utility.LOCK)
    archived = READ(parent_utility.REPORT / "comparison.json")
    shared = parent_utility.comparison
    dense_plan = READ(shared.LOCAL_PLAN)
    dense_proof = READ(shared.LOCAL_RECEIPT)
    verify(shared.LOCAL_PLAN, dense_proof["protocol_sha256"])
    for file, digest in (archived["candidate_receipts"] | dense_proof["paired_archives"]).items():
        verify(file, digest)
    refs = {utility.DENSE: (dense_plan, shared.LOCAL_WORK),
            PARENT: (parent_plan, parent_utility.WORK),
            utility.BASE: (READ(utility.BASE_PROTOCOL), utility.PUBLIC)}
    locations = refs | {r: (plan, work) for r in artifact.ARMS}
    outcomes, receipt_hashes = {}, {}
    for role in artifact.ARMS:
        rng = np.random.default_rng(plan["settings"]["seed"])
        outcomes[role] = {}
        for reference, (old_plan, old_work) in locations.items():
            if reference == role:
                continue
            comparisons, samples = {}, []
            for task in utility.TASKS:
                current = utility.gate.checked_runs(plan, work, role, task)
                before = utility.gate.checked_runs(old_plan, old_work, reference, task)
                difference, draw = utility.contrast(plan, current, before, task, rng)
                raw = work / task / role
                for p in (raw / "collected.json", raw / f"{task}.jsonl"):
                    receipt_hashes[str(p)] = sha(p)
                comparisons[task] = difference
                if task != "wiki_test":
                    samples.append(draw)
            comparisons["macro"] = {
                "delta_pp": float(np.mean([comparisons[t]["delta_pp"] for t in utility.TASKS[1:]])),
                "ci95_pp": np.quantile(np.stack(samples).mean(0), [.025, .975]).tolist(),
            }
            policy = plan["gate"]
            flags = {
                "ppl": comparisons["wiki_test"]["ci95_pct"][1] <= policy["wiki_test_ppl_upper_relative_percent"],
                "macro": comparisons["macro"]["ci95_pp"][0] >= policy["macro_accuracy_lower_pp"],
                "each": all(comparisons[t]["ci95_pp"][0] >= policy["each_core_task_lower_pp"]
                            for t in utility.TASKS[1:]),
            }
            outcomes[role][reference] = {"comparison": comparisons, "passes": flags}
    result = {"protocol_sha256": sha(lock), "results": outcomes, "candidate_receipts": receipt_hashes,
              "frozen_reference_sha256": sha(parent_utility.REPORT / "comparison.json")}
    WRITE(report / "comparison.json", result)
    for role, entries in outcomes.items():
        print(role, {k: (v["passes"], v["comparison"]["wiki_test"]["relative_change_pct"],
                        v["comparison"]["macro"]["delta_pp"]) for k, v in entries.items()}, flush=True)


def compare_math(plan):
    report, work, lock = paths("math")
    rows = READ(ARITH.ROWS)
    ids = [r["id"] for r in rows[NATIVE.GROUPS[0]]]
    if any([r["id"] for r in rows[g]] != ids for g in NATIVE.GROUPS):
        raise ValueError("Different frozen arithmetic order between distances")
    archive_plan = READ(original_distance.LOCK)
    archived = READ(original_distance.REPORT / "comparison.json")["packets"]
    prior = READ(ARITH.LOCK)
    locations = {r: (plan, report, work, lock) for r in artifact.ARMS}
    locations[PARENT] = (archive_plan, original_distance.REPORT, original_distance.WORK, original_distance.LOCK)
    locations |= {r: (prior, ARITH.REPORT, ARITH.WORK, ARITH.LOCK)
                  for r in (ARITH.ACTION, ARITH.LARGER)}
    evidence, results = {}, {}
    for role, (cohort, location, raw, source_protocol) in locations.items():
        with patch.multiple(NATIVE, REPORT=location, WORK=raw, LOCK=source_protocol, ROWS=ARITH.ROWS):
            results[role], packets = replication.gather(cohort, role, ids)
        if role not in artifact.ARMS and any(archived[p] != d for p, d in packets.items()):
            raise ValueError("A reference math packet changed")
        evidence |= packets
    counts = {r: {k: dict(zip(("near", "far"), array.sum(axis=1).tolist(), strict=True))
                 for k, array in v.items()} for r, v in results.items()}
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    effects = {}
    for arm in artifact.ARMS:
        effects[arm] = {}
        for role, scores in results.items():
            if role == arm:
                continue
            near, far = results[arm]["strict"] - scores["strict"]
            effects[arm][role] = {name: replication.paired(diff, draws) for name, diff in (
                ("near", near), ("far", far), ("pooled", (near + far) / 2), ("far_minus_near", far - near)
            )}
    WRITE(report / "comparison.json", {"protocol_sha256": sha(lock), "counts": counts,
                                      "paired": effects, "packets": evidence})
    print(counts, effects, flush=True)


def compare_code(plan):
    report, work, lock = paths("code")
    anchor, earlier = READ(independent.CODE_LOCK), READ(code.LOCK)
    archive = READ(independent.CODE_REPORT / "comparison.json")["private_packet_sha256"]
    paths_by_role = {r: (plan, work, lock) for r in artifact.ARMS}
    paths_by_role |= {r: (earlier, code.WORK, code.LOCK) for r in code.ROLES}
    paths_by_role[PARENT] = anchor, independent.CODE_WORK, independent.CODE_LOCK
    packet_paths = {}
    for role, (_, location, protocol) in paths_by_role.items():
        with patch.multiple(code, WORK=location, LOCK=protocol):
            for packet in plan["packets"]:
                p = code.packet_path(role, packet)
                if role not in artifact.ARMS:
                    verify(p, archive[role][packet])
                packet_paths[role, packet] = p
    reference_reader = code.read_packet

    def read(role, start, _):
        frozen, folder, protocol = paths_by_role[role]
        with patch.multiple(code, WORK=folder, LOCK=protocol):
            return reference_reader(role, start, frozen)

    for arm in artifact.ARMS:
        with patch.multiple(code, LOCK=lock, REPORT=report, SUMMARY=report / f"{arm}.json", ACTION=arm,
                            ROLES=tuple(paths_by_role), read_packet=read,
                            packet_path=lambda role, packet: packet_paths[role, packet]):
            code.compare(plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=UTILITY)
    cli.add_argument("stage", choices=("freeze", "run", "compare"))
    cli.add_argument("--role", choices=artifact.ARMS)
    cli.add_argument("--group", choices=NATIVE.GROUPS)
    cli.add_argument("--gpu", type=int, choices=(6, 7))
    args = cli.parse_args()
    torch.set_num_threads(4)
    frozen = freeze(args.suite)
    if args.stage == "run":
        if args.role is None or args.gpu is None or (args.suite == "math" and args.group is None):
            cli.error("Specify a frozen role, GPU, and arithmetic group")
        run(args.suite, frozen, args.role, args.group, args.gpu)
    elif args.stage == "compare":
        {"utility": compare_utility, "math": compare_math, "code": compare_code}[args.suite](frozen)
    else:
        print(paths(args.suite)[2], flush=True)
