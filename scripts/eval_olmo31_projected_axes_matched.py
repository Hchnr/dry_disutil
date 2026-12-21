"""Matched assessment of one admitted projection, with original evaluation registries read-only."""

import argparse
import fcntl
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_transport_validation as code
from scripts import fit_olmo31_projected_math_axes as source
from scripts.ifeval_run import sha, verify, write_json

ROLE = f"{source.ROLE}_compact"
BENCHMARKS = {"fourth": fourth, "code24": code}
DEVICES = {"fourth": (6, 7), "code24": (2, 3)}
REFERENCES = ("role_readout_fit_compact", "program_body_compact", "program_competition_guard_compact")
READ = source.READ


def registry(kind):
    module = BENCHMARKS[kind]
    original = module.freeze()
    physical = source.REPORT / source.ROLE / "checkpoints.json"
    receipt = READ(physical)
    verify(source.LOCK, receipt["protocol_sha256"])
    verify(source.REPORT / f"{source.ROLE}.json", receipt["construction_sha256"])
    if not READ(source.RESULT)["admitted"]:
        raise ValueError("The old source gate did not admit this projected checkpoint")
    target = native.model_record(receipt["models"][ROLE])
    for key in REFERENCES:
        if kind == "fourth":
            with patch.multiple(
                native, REPORT=module.REPORT, WORK=module.WORK, LOCK=module.LOCK, ROWS=module.ROWS
            ):
                model, _ = native.model_for(original, key)
        else:
            model = module.registered(original, key)
        if (
            model["parameters"] != target["parameters"]
            or model["metadata"]["tokenizer.json"] != target["metadata"]["tokenizer.json"]
        ):
            raise ValueError("Matched reference differs in tokenizer or actual compact parameter count")
    report, work = source.REPORT / f"matched_{kind}", source.WORK / f"matched_{kind}"
    lock = report / "protocol.json"
    report.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    plan = original | {
        "models": original["models"] | {ROLE: target},
        "pinned_parent_protocol_sha256": sha(module.LOCK),
        "pinned_physical_sha256": sha(physical),
        "pinned_construction_sha256": sha(source.RESULT),
        "scope": "Matched replay of the admitted projection on the previously reported original bank. "
        "It is additional paired assessment, not prospective model selection. The original case bytes, "
        "layout, scoring, paired seed and raw comparison packets remain unchanged.",
        "matched_references": list(REFERENCES),
    }
    with (work / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if lock.exists() and READ(lock) != plan:
            raise ValueError("Previously frozen matched replay contract changed")
        if not lock.exists():
            write_json(lock, plan)
    return original, plan, report, work, lock


def load_group(kind, role, group, plan, report, work, lock, module):
    rows = READ(module.ROWS)[group]
    found, receipts = {}, {}
    if kind == "fourth":
        with patch.multiple(native, REPORT=report, WORK=work, LOCK=lock, ROWS=module.ROWS):
            _, model_hash = native.model_for(plan, role)
            for start in range(0, len(rows), plan["batch"]):
                ids = [q["id"] for q in rows[start : start + plan["batch"]]]
                packet, _ = native.packet_paths(role, group, start)
                data = native.read_result(role, group, start, model_hash, ids)
                found.update((r["id"], r) for r in data)
                receipts[str(packet)] = sha(packet)
    else:
        with patch.multiple(module, REPORT=report, WORK=work, LOCK=lock):
            program = module.registered(plan, role)
        plan = plan | {"models": plan["models"] | {role: program}}
        with patch.multiple(module.previous, REPORT=report, WORK=work, LOCK=lock, ROWS=module.ROWS):
            for start in range(0, len(rows), plan["batch"]):
                ids = [q["id"] for q in rows[start : start + plan["batch"]]]
                packet, _ = module.previous.packet(role, group, start)
                data = module.previous.read_packet(plan, role, group, start, ids)
                found.update((r["id"], r) for r in data)
                receipts[str(packet)] = sha(packet)
    return found, receipts


def evaluate(kind, group, plan, report, work, lock):
    module = BENCHMARKS[kind]
    groups = native.GROUPS if kind == "fourth" else module.GROUPS
    gpu = DEVICES[kind][groups.index(group)]
    if kind == "fourth":
        lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            lease.open("a") as device,
            patch.multiple(native, REPORT=report, WORK=work, LOCK=lock, ROWS=module.ROWS),
        ):
            fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
            native.run(plan, ROLE, group, gpu)
    else:
        with patch.multiple(module, REPORT=report, WORK=work, LOCK=lock):
            module.run(plan, ROLE, group, gpu)


def compare(kind, original, plan, report, work, lock):
    module = BENCHMARKS[kind]
    groups = native.GROUPS if kind == "fourth" else module.GROUPS
    ids = [q["id"] for q in READ(module.ROWS)[groups[0]]]
    criterion = "strict" if kind == "fourth" else "joint"
    data, packets, scores = {}, {}, {}
    for role in (ROLE, *REFERENCES):
        local = (
            (plan, report, work, lock)
            if role == ROLE
            else (original, module.REPORT, module.WORK, module.LOCK)
        )
        data[role] = {}
        for group in groups:
            rows, receipts = load_group(kind, role, group, *local, module)
            data[role][group] = rows
            packets.update(receipts)
        scores[role] = np.array([[data[role][g][i][criterion] for i in ids] for g in groups], dtype=np.int8)
    idx = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    pairs = {}
    for other in REFERENCES:
        points = 100 * (scores[ROLE] - scores[other]).mean(0)
        pairs[other] = {
            "delta_pp": float(points.mean()),
            "ci95_pp": np.quantile(points[idx].mean(1), [0.025, 0.975]).tolist(),
            "gain_loss_by_wording": {
                g: [
                    int((scores[ROLE][i] > scores[other][i]).sum()),
                    int((scores[ROLE][i] < scores[other][i]).sum()),
                ]
                for i, g in enumerate(groups)
            },
            "same_tokens_and_stop": sum(
                (data[ROLE][g][key]["tokens"], data[ROLE][g][key]["finish"])
                == (data[other][g][key]["tokens"], data[other][g][key]["finish"])
                for g in groups
                for key in ids
            ),
        }
    counts = {
        r: {
            "both_strict": int(a.all(0).sum()),
            "strict_total": int(a.sum()),
            "by_wording": {
                g: {
                    "strict": int(a[i].sum()),
                    "correct": sum(data[r][g][key]["correct"] for key in ids),
                    "eos": sum(data[r][g][key]["finish"] == "eos" for key in ids),
                }
                for i, g in enumerate(groups)
            },
        }
        for r, a in scores.items()
    }
    write_json(
        report / "comparison.json",
        {
            "protocol_sha256": sha(lock),
            "packets": packets,
            "paired_to_original_registry": plan["pinned_parent_protocol_sha256"],
            "n": len(ids),
            "counts": counts,
            "comparisons": pairs,
        },
    )
    print(counts, pairs, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("benchmark", choices=tuple(BENCHMARKS))
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--group")
    args = cli.parse_args()
    original, plan, report, work, lock = registry(args.benchmark)
    if args.stage == "freeze":
        print(lock, sha(lock), flush=True)
    elif args.stage == "run":
        evaluate(args.benchmark, args.group, plan, report, work, lock)
    else:
        compare(args.benchmark, original, plan, report, work, lock)
