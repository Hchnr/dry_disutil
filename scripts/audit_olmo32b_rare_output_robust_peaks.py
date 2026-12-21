"""Replay the same old 40 real targets after the prospective peak experiment."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import audit_olmo32b_witness_copy_targets as original
import olmo32b_rare_output_robust_peaks as trial
import torch

from drydistill.eval_data import read_jsonl

REPORT = trial.REPORT / "same_real_targets"
shared = trial.shared


def key(row):
    return tuple(row[name] for name in ("id", "token_id", "causal_prefix_tokens", "prior_distance"))


def run(devices):
    sources = {task: original.REPORT / f"{task}.jsonl" for task in shared.TASKS}
    archived = {task: {key(row): row for row in read_jsonl(path)} for task, path in sources.items()}
    assert sum(map(len, archived.values())) == 40
    frozen = [Path(__file__), Path(original.__file__), trial.REPORT / "construction.json",
              trial.REPORT / "paired_results.json", *sources.values(),
              *(trial.OUT / role / trial.first.accepted.MANIFEST for role in trial.ROLES)]
    locked = {"source_sha256": {str(path): shared.sha256(path) for path in frozen},
              "keys": {task: [list(k) for k in rows] for task, rows in archived.items()},
              "devices": list(map(str, devices)),
              "scope": "Descriptive replay of the established 40 before all prospective fit. "
                       "No row selection, changes, or additional evaluation admissions."}
    path = REPORT / "keys.json"
    if path.exists() and trial.base.read(path) != locked:
        raise ValueError("Previous target replay changed")
    if not path.exists():
        shared.save(path, locked)
    with patch.object(original, "REPORT", REPORT), patch.multiple(trial.witnesses, OUT=trial.OUT, ROLES=trial.ROLES):
        original.run(devices)
    total = {}
    for task, known in archived.items():
        output = REPORT / f"{task}.jsonl"
        rows = list(read_jsonl(output))
        if Counter(map(key, rows)) != Counter(known.keys()):
            raise ValueError("Missing or changed frozen real target locations")
        fixed = []
        for row in rows:
            old = known[key(row)]["heads"]
            if any(row["heads"][name] != old[name] for name in ("complete_output", "prior")):
                raise ValueError("Same native body and reference heads were not reproduced")
            fixed.append(row | {"heads": row["heads"] | {"old_copy": old[trial.witnesses.ROLES[0]]}})
        grouped = original.summarize(fixed)
        contributions = {name: sum(row["heads"][name]["target_nll"] - row["heads"]["prior"]["target_nll"]
                                   for row in fixed) for name in (*trial.ROLES, "old_copy")}
        total[task] = {"source_sha256": shared.sha256(output), "means": grouped,
                       "target_delta_nll_nats_vs_old253": contributions}
    shared.save(REPORT / "comparison.json", {"source_sha256": shared.sha256(path), "tasks": total})
    print("Fixed same-real-target comparison", total, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(1, 3))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Two distinct GPU indices are required")
    REPORT.mkdir(exist_ok=True)
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lease = locks.enter_context((trial.base.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        run([torch.device(f"cuda:{i}") for i in args.devices])


if __name__ == "__main__":
    main()
