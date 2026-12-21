"""Pair the cold native order-role readouts at prompt and family granularity."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import eval_olmo31_order_role_balanced_transport as evaluation
from scripts.ifeval_run import sha, write_json

OUT = evaluation.REPORT / "paired.json"
BASELINE = "fixed_masked"
ARCHIVED_PRIOR = {
    "fixed_masked": "fixed_masked",
    "code31": "code31",
    "math31": "math31",
    "legacy_teacher": "shared_teacher_role_frontier",
}
METRICS = {"functional": "correct", "strict": "strict"}
ROLES = (*evaluation.MODELS, "teacher_matched", "student_matched", "permuted_teacher_matched", "early_teacher_role")


def panel_cases(panel, spec):
    earlier = evaluation.design.old.earlier
    if panel == "humaneval":
        return [{"id": uid, "category": "code"} for uid in earlier.freeze()["human"]["ids"]], earlier.LOCK, ["archive"]
    if panel == "gsm8k":
        return [{"id": row["id"], "category": "math"} for row in earlier.math.freeze()["cases"]], earlier.math.LOCK, ["4"]
    task_file = Path(spec["settings"][panel][0])
    return evaluation.study.READ(task_file), task_file, [str(shape) for shape in spec["shapes"]]


def archived_utility(panel, task_file):
    earlier = evaluation.design.old.earlier
    if panel == "gsm8k":
        path = earlier.math.REPORT / "fixed_masked.json"
        record = evaluation.study.READ(path)
        if record["protocol_sha256"] != sha(task_file) or record["role"] != BASELINE:
            raise ValueError("Archived math baseline has a different frozen protocol")
        return path, True, {"4": record["rows"]}
    path = earlier.control.archived(BASELINE, "human")
    record = evaluation.study.leases.pinned(path)
    protocol_path = next(Path(k) for k in record["pins"] if k.endswith("humaneval_guard_protocol.json"))
    old = evaluation.study.leases.pinned(protocol_path)
    new = earlier.freeze()["human"]
    if (old["batch"], old["cap"], old["case_ids"], record["role"]) != (
        new["batch"], new["cap"], new["ids"], BASELINE
    ):
        raise ValueError("Archived HumanEval baseline has a different frozen protocol")
    rows = [q | {"strict": bool(q["correct"] and q["eos"])} for q in record["rows"]]
    return path, True, {"archive": rows}


def read_record(role, panel, task_file, spec):
    path = evaluation.path(role, panel)
    archived = False
    expected_role, expected_panel = role, panel
    if not path.exists() and role == BASELINE and panel in ("gsm8k", "humaneval"):
        return archived_utility(panel, task_file)
    if not path.exists() and panel == "prior_anchored" and role in ARCHIVED_PRIOR:
        expected_role, expected_panel = ARCHIVED_PRIOR[role], "held_anchored"
        path = evaluation.OLD / f"{expected_role}_{expected_panel}.json"
        archived = True
    if not path.is_file():
        return None
    record = evaluation.study.leases.pinned(path)
    if record["role"] != expected_role or record["panel"] != expected_panel or str(task_file) not in record["pins"]:
        raise ValueError(f"{path} does not belong to the frozen role, panel, and fixture")
    if archived and record["cap"] != spec["settings"][panel][1]:
        raise ValueError(f"{path} does not have the registered generation limit")
    return path, archived, record["results"]


def paired_shapes(results, cases, shapes):
    frozen_ids = [case["id"] for case in cases]
    if set(results) != set(shapes):
        raise ValueError(f"Native records must contain the frozen batch shapes: {shapes}")
    if any([row["id"] for row in results[shape]] != frozen_ids for shape in shapes):
        raise ValueError("Native rows do not match the frozen prompt identities and order")
    if any(row["strict"] and not row["correct"] for rows in results.values() for row in rows):
        raise ValueError("A program or answer passed strictly without passing its functional score")
    return {
        name: np.all([[bool(row[key]) for row in results[shape]] for shape in shapes], axis=0)
        for name, key in METRICS.items()
    }


def groups(cases):
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated prompt IDs in a frozen panel")
    units = defaultdict(list)
    by_family = defaultdict(list)
    by_pair = defaultdict(list)
    for i, case in enumerate(cases):
        family = case.get("family", case["id"])
        unit = (case["id"], family, [i])
        units["overall"].append(unit)
        units[case["category"]].append(unit)
        if "mode" in case:
            by_pair[family, case["style"]].append(i)
            by_family[family].append(i)
    for (family, style), members in sorted(by_pair.items()):
        if sorted(cases[i]["mode"] for i in members) != ["index", "scan"]:
            raise ValueError(f"Expected one task for each opposed role in {family}, style {style}")
        units["both_roles"].append((f"{family}/{style}", family, members))
    if len(by_pair) > len(by_family):
        for family, members in sorted(by_family.items()):
            units["all_roles_and_styles"].append((family, family, members))
    return dict(units)


def flags_at_units(prompt_flags, units):
    return np.asarray([prompt_flags[indices].all() for _, _, indices in units])


def paired_bootstrap(candidate, baseline, units, family_indices, samples):
    diffs = candidate.astype(np.int8) - baseline.astype(np.int8)
    clusters = np.asarray([family_indices[family] for _, family, _ in units])
    sums = np.bincount(clusters, weights=diffs, minlength=len(family_indices))
    sizes = np.bincount(clusters, minlength=len(family_indices))
    totals = sizes[samples].sum(1)
    valid = totals > 0
    changes = 100 * sums[samples[valid]].sum(1) / totals[valid]
    return {
        "delta_pp": float(100 * diffs.mean()),
        "ci95_pp": np.quantile(changes, [.025, .975]).tolist(),
        "gains": [key for (key, _, _), difference in zip(units, diffs, strict=True) if difference == 1],
        "losses": [key for (key, _, _), difference in zip(units, diffs, strict=True) if difference == -1],
    }


def aggregate(results, cases, draws, rng):
    views = groups(cases)
    families = sorted({case.get("family", case["id"]) for case in cases})
    family_indices = {family: i for i, family in enumerate(families)}
    samples = rng.integers(len(families), size=(draws, len(families)))
    counts = {metric: {} for metric in METRICS}
    paired = {metric: {} for metric in METRICS}
    for metric in METRICS:
        for view, units in views.items():
            flags = {role: flags_at_units(result[metric], units) for role, result in results.items()}
            for role, passed in flags.items():
                counts[metric].setdefault(role, {})[view] = {"passed": int(passed.sum()), "total": len(units)}
                if BASELINE in flags and role != BASELINE:
                    paired[metric].setdefault(role, {})[view] = paired_bootstrap(
                        passed, flags[BASELINE], units, family_indices, samples
                    )
    return counts, paired, len(families)


def run():
    spec = evaluation.freeze()
    refs = {Path(__file__), evaluation.LOCK}
    panels = {}
    for i, panel in enumerate(evaluation.PANELS):
        cases, task_file, shapes = panel_cases(panel, spec)
        results, provenance = {}, {}
        for role in ROLES:
            located = read_record(role, panel, task_file, spec)
            if located is None:
                continue
            path, archived, rows = located
            results[role] = paired_shapes(rows, cases, shapes)
            provenance[role] = {"file": str(path), "archived_baseline": archived}
            refs.add(path)
        if not results:
            continue
        refs.add(task_file)
        rng = np.random.default_rng(np.random.SeedSequence([spec["bootstrap_seed"], i]))
        counts, paired, families = aggregate(results, cases, spec["bootstrap_draws"], rng)
        panels[panel] = {
            "n": len(cases),
            "families": families,
            "shapes": shapes,
            "counts": counts,
            "compared_to_fixed_masked": paired,
            "raw_results": provenance,
        }
        print(panel, {role: role_counts["overall"] for role, role_counts in counts["strict"].items()}, flush=True)
    result = {
        "pins": {str(path): sha(path) for path in sorted(refs)},
        "baseline": BASELINE,
        "scope": "Fresh snapshot from native files already atomically written. Role-panel pass requires "
                 "both native batch shapes. Both roles requires the same family and wording. All roles "
                 "and styles requires every instance in a family. Utility uses each frozen original batch "
                 "protocol and resamples individual tasks. Comparisons are paired family bootstrap intervals "
                 "on the difference of pass rates in percentage points.",
        "panels": panels,
    }
    write_json(OUT, result)
    return result


if __name__ == "__main__":
    run()
