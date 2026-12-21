"""Test a fixed absolute code-role threshold after eliminating fitted prefix nuisance."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import audit_olmo31_code_role_transfer as study
from scripts.ifeval_run import sha, write_json

ALIASES = study.replay.LABELS


def role_table(rows):
    return {(r["pair"], r["alias"], r["code_role"]): r["h"].double() for r in rows}


def nuisance(rows):
    h = role_table(rows)
    pairs = sorted({k[0] for k in h})
    centers = []
    for a in ALIASES:
        values = torch.stack([(h[q, a, 0] + h[q, a, 1]) * .5 for q in pairs])
        centers.append(values - values.mean(0))
    alias = torch.stack([h[q, ALIASES[0], i] - h[q, ALIASES[1], i] for q in pairs for i in (0, 1)])
    return F.normalize(torch.cat((*centers, alias)), dim=-1)


def nullspace(direction, rows):
    _, singular, axes = torch.linalg.svd(rows, full_matrices=False)
    active = axes[singular > singular[0] * 1e-8]
    return direction - (direction @ active.T) @ active


def direction_bank(previous, source, target):
    direction = study.alternative(previous[source], ALIASES, False)
    aliased = study.alternative(previous[source], ALIASES, True)
    axes = torch.cat((nuisance(previous[source]), nuisance(previous[target])))
    shared = nullspace(direction, axes)
    donor = role_table(previous[source])
    pairs = sorted({k[0] for k in donor})
    native = torch.stack([donor[q, a, 0] - donor[q, a, 1] for q in pairs for a in ALIASES])
    contrast = F.normalize(nullspace(native, axes), dim=-1)
    gram = contrast @ contrast.T
    gram.diagonal().add_(1e-2)
    jointly = torch.linalg.solve(gram, torch.ones(len(contrast), dtype=gram.dtype)) @ contrast
    return {"source_mean": direction, "alias_orthogonal": aliased,
            "prefix_center_orthogonal": F.normalize(shared, dim=0),
            "joint_margin_orthogonal": F.normalize(jointly, dim=0)}


def best_threshold(pairs):
    ordered = sorted({x for x, _ in pairs})
    knots = [-float("inf"), *((a+b)*.5 for a, b in pairwise(ordered)), float("inf")]
    return max(sum((x > threshold) == (role == 0) for x, role in pairs) for threshold in knots)


def evaluate(held, fit, probe):
    center = {a: torch.stack([r["h"].double() for r in fit if r["alias"] == a]).mean(0) for a in ALIASES}
    absolute = {a: [] for a in ALIASES}
    pairs = {}
    for r in held:
        a, j = r["alias"], r["code_role"]
        s = float((r["h"].double() - center[a]) @ probe)
        absolute[a].append((s, j))
        pairs.setdefault((r["pair"], a), {})[j] = s
    by_case = [{"case": q, "alias": a, "delta": z[0] - z[1], "center": (z[0] + z[1]) * .5}
               for (q, a), z in pairs.items()]
    ordered = [r for r in by_case if r["delta"] > 0.]
    flat = [item for per_alias in absolute.values() for item in per_alias]
    return {"correct_absolute": sum((s > 0) == (j == 0) for s, j in flat), "absolute_n": len(flat),
            "correct_relative": len(ordered), "relative_n": len(by_case),
            "ordered_pairs_shift_exceeds_half_gap": sum(abs(r["center"]) >= .5*r["delta"] for r in ordered),
            "hindsight_one_threshold": best_threshold(flat),
            "hindsight_alias_thresholds": sum(best_threshold(values) for values in absolute.values()),
            "median_absolute_center": float(np.median([abs(r["center"]) for r in by_case])),
            "scores": by_case}


def run():
    study.freeze()
    previous, evidence = study.hidden_states(study.training.REPORT, study.training.LOCK)
    held, traces = study.hidden_states(study.REPORT, study.LOCK)
    records = {}
    for source in study.old.ROLES:
        for target in study.old.ROLES:
            title = f"{source}_to_{target}"
            records[title] = {key: evaluate(held[target], previous[target], vector)
                              for key, vector in direction_bank(previous, source, target).items()}
            print(title, {k: (r["correct_relative"], r["correct_absolute"], r["hindsight_alias_thresholds"])
                          for k, r in records[title].items()}, flush=True)
    write_json(study.REPORT / "role_thresholds.json", {"script_sha256": sha(Path(__file__)),
               "confirmation_sha256": sha(study.LOCK), "source_tapes": evidence | traces,
               "scope": "Post-audit analysis. Every actual direction, nuisance span and scoring center derives "
                        "solely from the original four tasks. Hindsight thresholds use the revealed data only "
                        "to bound scalar separability. No parameter change or held accuracy claim.", "results": records})


if __name__ == "__main__":
    run()
