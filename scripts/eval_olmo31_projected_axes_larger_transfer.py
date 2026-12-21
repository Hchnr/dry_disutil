"""Run and compare fixed larger projected models on the original paired B8 banks."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_arithmetic_joint_holdout as third
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_projected_axes_matched as prior
from scripts import eval_olmo31_transport_validation as code
from scripts import export_olmo31_projected_axes_larger_transfer as artifact
from scripts.ifeval_run import sha, verify, write_json

MODULES = {"math": third, "code24": code}
GROUPS = {"math": native.GROUPS, "code24": code.GROUPS}
GPUS = {"math": (6, 7), "code24": (0, 1)}
BASE = {"math": "larger_compact", "code24": "role_readout_fit_larger_compact"}
ROLE, SMALL = artifact.ROLE, prior.ROLE
READ = artifact.read


def settings(kind):
    module = MODULES[kind]
    original = module.freeze()
    if kind == "math":
        with patch.multiple(native, REPORT=module.REPORT, LOCK=module.LOCK):
            base, _ = native.model_for(original, BASE[kind])
        supplementary = None
    else:
        base = code.registered(original, BASE[kind])
        supplementary = prior.registry("code24")
    locked_base = READ(artifact.LARGER)["model"]
    if base != locked_base:
        raise ValueError(
            "The identical same-topology reference must be bound to the frozen third bank receipt"
        )
    physical = READ(artifact.CHECKPOINTS)
    verify(artifact.CONSTRUCTION, physical["construction_sha256"])
    verify(artifact.REPORT / "physical_audit.json", physical["physical_audit_sha256"])
    target = native.model_record(physical["models"][ROLE])
    if base["parameters"] != target["parameters"] or base["metadata"] != target["metadata"]:
        raise ValueError("The paired check requires equal native topology, generation options, and tokenizer")
    report, work = artifact.REPORT / kind, artifact.WORK / kind
    lock = report / "protocol.json"
    report.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    pins = {
        str(Path(__file__)): sha(Path(__file__)),
        str(module.LOCK): sha(module.LOCK),
        str(module.REPORT / BASE[kind] / "model.json"): sha(module.REPORT / BASE[kind] / "model.json"),
        str(artifact.CHECKPOINTS): sha(artifact.CHECKPOINTS),
    }
    if supplementary:
        pins[str(supplementary[-1])] = sha(supplementary[-1])
    plan = original | {
        "models": original["models"] | {ROLE: target},
        "larger_transfer_pins": pins,
        "larger_transfer_same_topology_reference": BASE[kind],
        "larger_transfer_secondary_reference": SMALL if supplementary else None,
        "larger_transfer_scope": "Paired evaluation of a fixed post-construction artifact on original banks. "
        "Native scores compare the only changed output head on the same frozen 1.612% compact body. "
        "The 0.466% projected artifact is strictly a secondary Code24 comparison.",
    }
    with (work / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if lock.exists() and READ(lock) != plan:
            raise ValueError("Immutable larger transfer evaluation contract differed")
        if not lock.exists():
            write_json(lock, plan)
    return original, plan, report, work, lock, supplementary


def evaluate(kind, group, plan, report, work, lock):
    gpu = GPUS[kind][GROUPS[kind].index(group)]
    if kind == "math":
        lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            lease.open("a") as device,
            patch.multiple(native, REPORT=report, WORK=work, LOCK=lock, ROWS=third.ROWS),
        ):
            fcntl.flock(device, fcntl.LOCK_EX)
            native.run(plan, ROLE, group, gpu)
    else:
        with patch.multiple(code, REPORT=report, WORK=work, LOCK=lock):
            code.run(plan, ROLE, group, gpu)


def score_group(kind, role, group, plan, report, work, lock):
    module = MODULES[kind]
    rows = READ(module.ROWS)[group]
    if kind == "code24":
        return prior.load_group(kind, role, group, plan, report, work, lock, code)
    found, packets = {}, {}
    with patch.multiple(native, REPORT=report, WORK=work, LOCK=lock, ROWS=module.ROWS):
        _, digest = native.model_for(plan, role)
        for start in range(0, len(rows), plan["batch"]):
            ids = [row["id"] for row in rows[start : start + plan["batch"]]]
            data = native.read_result(role, group, start, digest, ids)
            found.update((row["id"], row) for row in data)
            packet, _ = native.packet_paths(role, group, start)
            packets[str(packet)] = sha(packet)
    return found, packets


def compare(kind, original, plan, report, work, lock, supplementary):
    module = MODULES[kind]
    groups = GROUPS[kind]
    banks = READ(module.ROWS)
    ids = [row["id"] for row in banks[groups[0]]]
    if any([row["id"] for row in banks[group]] != ids for group in groups):
        raise ValueError("The frozen wordings must match by underlying task")
    criterion = "strict" if kind == "math" else "joint"
    contexts = {
        ROLE: (plan, report, work, lock),
        BASE[kind]: (original, module.REPORT, module.WORK, module.LOCK),
    }
    if supplementary:
        contexts[SMALL] = supplementary[1:]
    results, packets = {}, {}
    for role, context in contexts.items():
        results[role] = {}
        for group in groups:
            rows, evidence = score_group(kind, role, group, *context)
            results[role][group] = rows
            packets.update(evidence)
    scores = {
        role: np.array([[rows[group][key][criterion] for key in ids] for group in groups], dtype=int)
        for role, rows in results.items()
    }
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    paired = {}
    for baseline in contexts.keys() - {ROLE}:
        diff = scores[ROLE] - scores[baseline]
        effects = 100 * diff.mean(axis=0)
        ci = np.quantile(effects[draws].mean(axis=1), [0.025, 0.975]).tolist()
        paired[baseline] = {
            "delta_pp": float(effects.mean()),
            "ci95_pp": ci,
            "gains_losses_by_wording": {
                group: [int((d > 0).sum()), int((d < 0).sum())] for group, d in zip(groups, diff, strict=True)
            },
        }
        if kind == "math":
            paired[baseline]["noninferior_at_minus_five_pp"] = ci[0] >= plan["noninferiority_lower_pp"]
    output = {
        "criterion": criterion,
        "n_tasks": len(ids),
        "counts": {
            role: {
                "by_wording": {group: int(a[i].sum()) for i, group in enumerate(groups)},
                "total": int(a.sum()),
                "both_wordings": int(a.all(axis=0).sum()),
            }
            for role, a in scores.items()
        },
        "paired": paired,
        "protocol_sha256": sha(lock),
        "packets": packets,
    }
    write_json(report / "comparison.json", output)
    print(output["counts"], output["paired"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("benchmark", choices=tuple(MODULES))
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--group")
    args = cli.parse_args()
    original, plan, report, work, lock, supplementary = settings(args.benchmark)
    if args.stage == "run":
        evaluate(args.benchmark, args.group, plan, report, work, lock)
    elif args.stage == "report":
        compare(args.benchmark, original, plan, report, work, lock, supplementary)
    else:
        print(lock, sha(lock), flush=True)
