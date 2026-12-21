"""Score a sealed archive projection on the already-revealed MBPP cohort."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo3_remaining_public_mbpp as public
from scripts import olmo3_parent_projection as projection
from scripts.ifeval_run import sha, verify, write_json


REPORT = projection.REPORT / "retrospective_public_mbpp"
WORK = projection.WORK / REPORT.name
LOCK, OUTPUT = REPORT / "protocol.json", REPORT / "paired.json"
BASELINES = (public.prior.PARENT, public.existing.exact.ROLE, public.existing.JOINT_ROLE)
CASE = "mbpp-test-488"


def gated():
    fit, reload, free = (public.prior.pinned(path) for path in (projection.FIT, projection.RELOAD, projection.FREE))
    verify(projection.MODEL, fit["pins"][str(projection.MODEL)])
    verify(projection.FIT, reload["pins"][str(projection.FIT)])
    verify(projection.RELOAD, free["pins"][str(projection.RELOAD)])
    if (not fit["published"] or not reload["reload_pass"] or not free["ready_for_public"] or
            reload["positions"] != 4187 or reload["failures"] or reload["immutable_conflicts"] or
            free["B1"]["missed_required"] or free["B4"]["missed_required"]):
        raise ValueError("The archive-only physical projection is not ready for paired generation")


def freeze():
    if LOCK.exists():
        return public.prior.pinned(LOCK)
    original = public.freeze()
    gated()
    baseline = public.prior.pinned(public.COUNTS)
    model = public.prior.READ(projection.MODEL)
    if model["parameters"] != original["parameters"]:
        raise ValueError("The baseline physical parameter count changed")
    base = original["models"][BASELINES[0]]
    tokenizer = Path(model["path"]) / "tokenizer.json"
    if sha(tokenizer) != sha(Path(base["path"]) / "tokenizer.json"):
        raise ValueError("The projection does not have the frozen evaluation tokenizer")
    paths = [Path(__file__), Path(public.__file__), public.LOCK, public.JOINT, public.COUNTS, public.CASES,
             tokenizer, projection.MODEL, projection.FIT, projection.RELOAD, projection.FREE]
    for role in BASELINES:
        for shape in original["shapes"]:
            raw, receipt = public.paths(role, shape)
            verify(raw, public.prior.READ(receipt)["raw_sha256"])
            paths.extend((raw, receipt))
    result = original | {"pins": {str(path): sha(path) for path in paths}, "role": projection.ROLE,
                         "models": {projection.ROLE: model}, "baseline_roles": list(BASELINES),
                         "scope": "Retrospective on the identical 23 previously revealed MBPP cases. No new test evidence. Compare physical archive-only projection to the same native exact B1/B4 predictions; hold the source order, native EOS, generation cap and final B4 filler fixed.",
                         "baseline_n": baseline["n"]}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_json(LOCK, result)
    return result


def emissions(row):
    return row["tokens"] + ([row["terminal"]] if row["terminal"] is not None else [])


def summarize(plan):
    rng = np.random.default_rng(plan["seed"])
    n = len(plan["cases"])
    samples = rng.integers(0, n, size=(20_000, n))
    roles = (*BASELINES, projection.ROLE)
    data, durations, paths = {}, {}, {str(LOCK): sha(LOCK)}
    for role in roles:
        data[role], durations[role] = {}, {}
        for shape in plan["shapes"]:
            if role == projection.ROLE:
                with patch.multiple(public, REPORT=REPORT, WORK=WORK):
                    raw, receipt = public.paths(role, shape)
            else:
                raw, receipt = public.paths(role, shape)
            record = public.prior.READ(receipt)
            verify(raw, record["raw_sha256"])
            if role == projection.ROLE:
                verify(LOCK, record["registration_sha256"])
            paths[str(receipt)] = sha(receipt)
            dataset = public.prior.READ(raw)
            data[role][shape] = dataset
            durations[role][shape] = record["inference_wall_seconds"]
            if [row["id"] for row in dataset["rows"]] != plan["cases"]:
                raise ValueError("Retrospective case order changed")
    summary, comparisons = {}, {}
    both = {role: np.array([one["strict"] and four["strict"] for one, four in zip(
        data[role][1]["rows"], data[role][4]["rows"], strict=True)], dtype=int) for role in roles}
    for role in roles:
        summary[role] = {"strict_both": int(both[role].sum()), "identical_actions_and_stop_between_shapes": sum(
            emissions(one) == emissions(four) for one, four in zip(data[role][1]["rows"], data[role][4]["rows"], strict=True))}
        for shape in (1, 4):
            dataset = data[role][shape]
            rows = dataset["rows"]
            costs = [len(emissions(row)) for row in rows]
            physical = costs + [len(emissions(row)) for row in dataset["filler"]]
            main, = (row for row in rows if row["id"] == CASE)
            summary[role][f"b{shape}"] = {"strict": sum(r["strict"] for r in rows), "eos": sum(r["finish"] == "eos" for r in rows),
                                           "delivered_tokens": sum(costs), "physical_delivered_tokens": sum(physical),
                                           "physical_decode_rounds": sum(max(physical[i:i+shape]) for i in range(0, len(physical), shape)),
                                           "wall_seconds": durations[role][shape], "mbpp488": {"tokens": len(emissions(main)),
                                                                                                  "finish": main["finish"], "strict": main["strict"]}}
    for baseline in BASELINES:
        paired = both[projection.ROLE] - both[baseline]
        comparisons[baseline] = {"strict_both_delta_points": 100 * float(paired.mean()),
                                 "strict_both_ci95_points": (100 * np.percentile(paired[samples].mean(1), [2.5, 97.5])).tolist(),
                                 "wins": int((paired > 0).sum()), "losses": int((paired < 0).sum())}
        for shape in (1, 4):
            a, b = data[projection.ROLE][shape]["rows"], data[baseline][shape]["rows"]
            diff = np.array([len(emissions(x)) - len(emissions(y)) for x, y in zip(a, b, strict=True)])
            comparisons[baseline][f"b{shape}"] = {"same_full_actions_and_stop": sum(
                emissions(x) == emissions(y) for x, y in zip(a, b, strict=True)), "tokens_delta_total": int(diff.sum()),
                "ci95_mean_tokens_delta": np.percentile(diff[samples].mean(1), [2.5, 97.5]).tolist(),
                "mbpp488_same_actions_and_stop": all(emissions(x) == emissions(y)
                    for x, y in zip(a, b, strict=True) if x["id"] == CASE)}
    write_json(OUTPUT, {"pins": paths, "scope": plan["scope"], "n": n, "results": summary, "comparisons": comparisons})
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    generation = freeze()
    with patch.multiple(public, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        public.score(generation, generation["models"])
    summarize(generation)
