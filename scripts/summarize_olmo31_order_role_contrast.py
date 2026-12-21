"""Score role pairs and bootstrap by family on frozen program comparisons."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_order_role_contrast as evaluation
from scripts.ifeval_run import sha, write_json

study, REPORT = evaluation.study, evaluation.REPORT
OUT = REPORT / "paired.json"
ROLES = (*evaluation.design.MODELS, *evaluation.fit.ARMS, *(r + "_frontier" for r in evaluation.fit.ARMS))


def paired_shapes(rows, cases):
    order = [q["id"] for q in cases]
    if any([q["id"] for q in output] != order for output in rows.values()):
        raise ValueError("Frozen prompt identity mismatch across inference batch shapes")
    return {metric: np.asarray([all(q[metric] for q in group)
                                for group in zip(rows["1"], rows["4"], strict=True)])
            for metric in ("correct", "strict", "natural_eos")}


def aggregate(results, cases, samples):
    groups = sorted({q["family"] for q in cases})
    families = np.array([q["family"] for q in cases])
    by_mode = {mode: np.array([q["mode"] == mode for q in cases]) for mode in ("index", "scan")}
    styles = np.array([q["style"] for q in cases])
    pairs = [(families == group) & (styles == style) for group in groups for style in sorted(set(styles))]
    if any(mask.sum() != 2 for mask in pairs):
        raise ValueError("A family/wording combination must contain exactly two opposed roles")
    counts, contrasts = {}, {}
    for metric in ("correct", "strict", "natural_eos"):
        stats, means = {}, {}
        for role, arm in results.items():
            flags = arm[metric]
            successes = {mode: int(flags[mask].sum()) for mode, mask in by_mode.items()}
            successes["both_roles"] = sum(int(flags[mask].all()) for mask in pairs)
            successes["total"] = int(flags.sum())
            stats[role] = successes
            means[role] = np.array([flags[families == group].mean() for group in groups])
        counts[metric] = stats
        contrasts[metric] = {}
        for arm in [r for r in results if r not in evaluation.design.MODELS]:
            controls = {r: [r] for r in evaluation.design.MODELS if r in results}
            if all(r in results for r in ("code31", "math31")):
                controls["best_complete_teacher"] = ["code31", "math31"]
            for tag in ("student_role", "student_role_frontier"):
                if tag in results and tag != arm:
                    controls[tag] = [tag]
            row = {}
            for key, names in controls.items():
                diffs = 100 * (means[arm][samples].mean(1) -
                               np.maximum.reduce([means[name][samples].mean(1) for name in names]))
                delta = float(100 * (means[arm].mean() - max(means[name].mean() for name in names)))
                entry = {"delta_pp": delta, "ci95_pp": np.quantile(diffs, [.025, .975]).tolist()}
                if len(names) == 1:
                    a, b = results[arm][metric], results[names[0]][metric]
                    ids = np.array([q["id"] for q in cases])
                    entry["gains"] = ids[a & ~b].tolist()
                    entry["losses"] = ids[b & ~a].tolist()
                row[key] = entry
            contrasts[metric][arm] = row
    return counts, contrasts


def run():
    plan = evaluation.freeze()
    rng = np.random.default_rng(plan["seed"])
    refs = [Path(__file__), evaluation.LOCK]
    panels = {}
    for name in evaluation.PANELS:
        task_file = Path(plan["source" if name == "source_anchored" else "held"])
        tasks = study.READ(task_file)
        if name == "held_free":
            tasks = [q for q in tasks if q["style"] == 0]
        refs.append(task_file)
        scores = {}
        for role in ROLES:
            raw = evaluation.path(role, name)
            if raw.exists():
                refs.append(raw)
                record = study.leases.pinned(raw)["results"]
                scores[role] = paired_shapes(record, tasks)
        grouping = len({q["family"] for q in tasks})
        if not scores:
            continue
        samples = rng.integers(grouping, size=(plan["draws"], grouping))
        counts, contrasts = aggregate(scores, tasks, samples)
        panels[name] = {"n": len(tasks), "families": grouping, "counts": counts, "paired": contrasts}
        print(name, counts["strict"], flush=True)
    result = {"pins": {str(p): sha(p) for p in refs}, "panels": panels}
    write_json(OUT, result)
    return result


if __name__ == "__main__":
    run()
