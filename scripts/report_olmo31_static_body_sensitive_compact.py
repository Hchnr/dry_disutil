"""Apply frozen arithmetic and code gates to one cold math-sensitive compact overlay."""

from pathlib import Path

import numpy as np

from scripts import olmo31_static_body_sensitive_compact as trial
from scripts.ifeval_run import sha, verify, write_json


PREVIOUS = trial.overlay.REPORT
REPORT = trial.REPORT
GATE = REPORT / "independent_gates.json"


def lock(plan):
    common = trial.overlay.REPORT / "original_utility" / "protocol.json"
    files = (Path(__file__), trial.LOCK, trial.held.LOCK, trial.overlay.PUBLIC_LOCK, common,
             trial.overlay.REPORT / "physical_audit.json")
    expected = {"source_sha256": {str(p): sha(p) for p in files},
                "arithmetic": {"cases": plan["held_subset_size"], "formats": list(trial.GROUPS),
                               "lower_ci_pp": plan["held_lower_pp"], "relative_to": "dense_static_25_rows",
                               "comparison_also_reported": ["dense_single_row", "compact_0.466061_percent_25_rows"]},
                "code": {"formats": ["original_break", "direct_break"], "lower_ci_pp": -5.,
                         "maximum_lost_code_openings": 1, "relative_to": "dense_static_25_rows"},
                "utility": {"tasks": ["piqa", "arc_easy", "hellaswag"], "questions": 14256,
                            "inherited_gate": trial.READ(common)["gate"]},
                "selection": "Independent of the held raw outputs. Up to one physically frozen candidate may open the arithmetic "
                             "and code receipts. Compare the same pretrained baseline; report performance against both earlier "
                             "fused release forms without using their held results to fit or rescale weights."}
    if GATE.exists() and trial.READ(GATE) != expected:
        raise ValueError("The independently frozen gates changed")
    if not GATE.exists():
        write_json(GATE, expected)
    return expected


def load(p, lock_file, hash_key, model_hash=None):
    r = trial.READ(p)
    verify(lock_file, r["protocol_sha256"])
    verify(r["raw"], r[hash_key])
    if model_hash is not None and r["model_sha256"] != model_hash:
        raise ValueError("The evaluation used a different new compact object")
    return trial.READ(r["raw"]), r


def summarize(local, refs, group_names, criteria, seed, repetitions, bound):
    ids = sorted(r["id"] for r in local[group_names[0]])
    scores, outcomes = {}, {}
    for label, by_group in {"candidate": local, **refs}.items():
        items = {g: {r["id"]: r for r in by_group[g]} for g in group_names}
        if any(set(d) != set(ids) for d in items.values()):
            raise ValueError("Native output question identities differ")
        values = np.array([[items[g][i][criteria[g]] for i in ids] for g in group_names], dtype=np.int8)
        scores[label] = values
        outcomes[label] = {g: int(s.sum()) for g, s in zip(group_names, values, strict=True)}
    pick = np.random.default_rng(seed).integers(len(ids), size=(repetitions, len(ids)))
    paired = {}
    for label in refs:
        delta = 100 * (scores["candidate"] - scores[label]).mean(0)
        band = np.quantile(delta[pick].mean(1), [.025, .975]).tolist()
        paired[label] = {"delta_pp": float(delta.mean()), "ci95_pp": band, "passes": band[0] >= bound}
    return {"counts": outcomes, "paired": paired}


def report(plan):
    frozen = lock(plan)
    physical = trial.READ(REPORT / "physical_audit.json")
    digest = physical["model_sha256"]
    _, held = trial.held.freeze()
    pins = {}
    ours, refs = {}, {r: {} for r in ("math_forward", "forward", "overlay")}
    for group in trial.GROUPS:
        o = REPORT / f"{group}.json"
        if o.exists():
            raw, _ = load(o, trial.LOCK, "raw_sha256", digest)
            ours[group] = raw[group]
            pins[str(o)] = sha(o)
        for role in refs:
            p = trial.held.REPORT / f"{role}_{group}.json"
            refs[role][group], receipt = load(p, trial.held.LOCK, "sha256")
            if role == "forward" and receipt["checkpoint"] != plan["dense_static"]["shards"]:
                raise ValueError("Arithmetic parent is not the exact dense 25-row checkpoint")
            pins[str(p)] = sha(p)
    result = {}
    if set(ours) == set(trial.GROUPS):
        result["independent_math"] = summarize(ours, refs, trial.GROUPS, {g: "strict" for g in trial.GROUPS},
            held["seed"], held["resamples"], frozen["arithmetic"]["lower_ci_pp"])
    if (REPORT / "code.json").exists():
        ours, _ = load(REPORT / "code.json", trial.LOCK, "raw_sha256", digest)
        src = trial.overlay.PUB_REF / "code.json"
        comp = PREVIOUS / "public_code.json"
        b, r = load(src, trial.overlay.PUBLIC_LOCK, "sha256")
        if r["model"] != plan["dense_static"]["shards"]:
            raise ValueError("Code parent is not the exact dense 25-row checkpoint")
        previous, _ = load(comp, trial.overlay.LOCK, "raw_sha256")
        groups = frozen["code"]["formats"]
        table = summarize(ours, {"forward": b, "overlay": previous}, groups, {g: "strict" for g in groups},
                          87201, 30000, frozen["code"]["lower_ci_pp"])
        lost = 0
        for g in groups:
            ids = {r["id"] for r in b[g] if r["tokens"] and r["tokens"][0] == 74694}
            found = {r["id"] for r in ours[g] if r["tokens"] and r["tokens"][0] == 74694}
            lost += len(ids - found)
        table["lost_openings"] = lost
        table["passes"] = table["paired"]["forward"]["passes"] and lost <= frozen["code"]["maximum_lost_code_openings"]
        result["official_code"] = table
        pins.update({str(f):sha(f) for f in (REPORT / "code.json", src, comp)})
    write_json(REPORT / "quality_comparison.json", {"protocol_sha256": sha(trial.LOCK),
               "fixed_independent_gates_sha256": sha(GATE), "model_sha256": digest, "pins": pins, **result})
    print(result, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "report"))
    args = p.parse_args()
    plan = trial.freeze()
    if args.stage == "freeze":
        lock(plan)
        print(sha(GATE), flush=True)
    else:
        report(plan)
