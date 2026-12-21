"""Pair the new full benchmark with already-archived method references."""

import argparse
from pathlib import Path

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import bench_olmo31_tf_opd_formal_reference as tf_opd
from scripts import eval_olmo31_standard_merges as standard
from scripts import eval_olmo31_teacher_skew_formal as trial
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

LOCK = trial.REPORT / "method_reference_protocol.json"
OUT = trial.REPORT / "method_reference_scores.json"
read = trial.read


def fixed_sources():
    p = trial.checked()
    controls = {
        "task_arithmetic": (standard.FORMAL, standard.RAW / "task.json", "task"),
        "ties": (standard.FORMAL, standard.RAW / "ties.json", "ties"),
        "local_tf_opd_10_trajectories": (tf_opd.LOCK, tf_opd.RUN / f"{tf_opd.ROLE}.json", tf_opd.ROLE),
    }
    archive = {}
    for alias, (protocol, raw, role) in controls.items():
        protocol_values = read(protocol)
        for field in ("settings", "expected_ids", "prompt_sha256", "parameters", "bootstrap"):
            if protocol_values[field] != p[field]:
                raise ValueError(f"The local baseline is incompatible with the original evaluation: {alias}/{field}")
        outputs = read(raw)
        verify(protocol, outputs["protocol_sha256"])
        if outputs["checkpoint_sha256"] != protocol_values["candidates"][role]["receipt_sha256"]:
            raise ValueError(f"The registered baseline weight file changed for {alias}")
        archive[alias] = {"raw": str(raw), "sha256": sha(raw), "protocol": str(protocol),
                          "protocol_sha256": sha(protocol), "role": role}
    return {"specialty_protocol_sha256": sha(trial.LOCK), "source_sha256": sha(Path(__file__)),
            "reference_sources": archive,
            "scope": "Re-use the existing fixed-recipe full Task Arithmetic, TIES, and ten-trajectory local "
                     "TF-OPD traces under the very same formal benchmark. They are method references rather "
                     "than claims about tuned implementations or published full-budget TF-OPD. No new "
                     "weight selection or scoring rule; the primary registered comparison is unchanged."}


def freeze():
    p = fixed_sources()
    if LOCK.exists():
        if read(LOCK) != p:
            raise ValueError("A local method reference changed after freezing")
    else:
        write_json(LOCK, p)
    return p


def report():
    supplement = freeze()
    original = trial.checked()
    rows = {}
    for alias, r in supplement["reference_sources"].items():
        raw = Path(r["raw"])
        verify(raw, r["sha256"])
        rows[alias] = read(raw)["rows"]
    for role in trial.merge.ROLES:
        path = trial.WORK / f"{role}.json"
        raw = read(path)
        verify(trial.LOCK, raw["protocol_sha256"])
        verify(trial.merge.REPORT / f"{role}.json", raw["checkpoint_sha256"])
        rows[role] = raw["rows"]
    data = {role: {(r["task"], r["id"]): r for r in items} for role, items in rows.items()}
    expected = {(task, i) for task, ids in original["expected_ids"].items() for i in ids}
    for role, items in rows.items():
        if len(items) != len(expected) or set(data[role]) != expected:
            raise ValueError(f"The stored paired task IDs changed for {role}")
    cases = tuple(rows)
    output = {}
    for mode in ("raw", "true_eos"):
        tasks = {task: np.array([[bool(data[r][task, i]["correct"]) and (
            mode == "raw" or task != "gsm8k" or data[r][task, i]["finish"] == "eos")
            for i in ids] for r in cases], dtype=float) for task, ids in original["expected_ids"].items()}
        point, draws = bootstrap(tasks, *original["bootstrap"])
        v, samples = point["specialty"], draws["specialty"]
        indices = {r: cases.index(r) for r in cases}
        output[mode] = {
            "counts": {task: dict(zip(cases, map(int, values.sum(1)), strict=True)) for task, values in tasks.items()},
            "joint_against_method": {
                role: {reference: paired(v[indices[role]] - v[indices[reference]],
                                         samples[indices[role]] - samples[indices[reference]])
                       for reference in supplement["reference_sources"]}
                for role in trial.merge.ROLES
            },
        }
    write_json(OUT, {"protocol_sha256": sha(LOCK),
                     "candidate_raw_sha256": {r: sha(trial.WORK / f"{r}.json") for r in trial.merge.ROLES},
                     "scores": output})
    print(output, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "report"))
    if cli.parse_args().stage == "freeze":
        print(sha(LOCK) if LOCK.exists() else freeze(), flush=True)
    else:
        report()
