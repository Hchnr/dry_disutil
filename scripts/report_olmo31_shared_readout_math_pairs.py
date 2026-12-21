"""Pair cold author arithmetic arms by task and identify their first causal forks."""

import argparse
from pathlib import Path

import numpy as np

from scripts import eval_olmo31_native_math_holdout as author
from scripts.ifeval_run import sha, write_json


def load_arm(plan, cases, role):
    _, digest = author.model_for(plan, role)
    snapshots, sources = {}, {}
    for group in author.GROUPS:
        entries = cases[group]
        records = []
        for begin in range(0, len(entries), plan["batch"]):
            expected = [q["id"] for q in entries[begin:begin+plan["batch"]]]
            records.extend(author.read_result(role, group, begin, digest, expected))
            receipt, _ = author.packet_paths(role, group, begin)
            sources[str(receipt)] = sha(receipt)
        snapshots[group] = {q["id"]: q for q in records}
    return snapshots, sources


def first_fork(a, b):
    for n, (old, new) in enumerate(zip(a, b)):
        if old != new:
            return {"step": n, "reference": old, "candidate": new}
    if len(a) != len(b):
        k = min(len(a), len(b))
        return {"step": k, "reference": a[k] if k < len(a) else None,
                "candidate": b[k] if k < len(b) else None}
    return None


def pair(plan, reference, candidate, rows):
    ids = sorted(reference[author.GROUPS[0]])
    grid = np.zeros((len(author.GROUPS), len(ids)), dtype=int)
    summary = {}
    for n, group in enumerate(author.GROUPS):
        a, b = reference[group], candidate[group]
        if set(a) != set(b) or set(a) != set(ids):
            raise ValueError("Arithmetic results are not exact matched task sets")
        records = []
        for index, ident in enumerate(ids):
            x, y = a[ident], b[ident]
            grid[n,index] = int(y["strict"])-int(x["strict"])
            fork = first_fork(x["tokens"], y["tokens"])
            if fork or x["finish"] != y["finish"]:
                shared = (row in rows for row in (fork["reference"], fork["candidate"])) if fork else ()
                records.append({"id": ident, "fork": fork, "shared_row": any(shared),
                                "strict_difference": int(grid[n,index]),
                                "finish": [x["finish"], y["finish"]],
                                "lengths": [len(x["tokens"]), len(y["tokens"])]})
        summary[group] = {"n": len(ids), "reference_strict": sum(x["strict"] for x in a.values()),
                          "candidate_strict": sum(x["strict"] for x in b.values()),
                          "gains": int((grid[n]>0).sum()), "losses": int((grid[n]<0).sum()),
                          "identical_tokens_stop": len(ids)-len(records), "forks": records}
    dist = 100*grid.mean(0)
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"],len(ids)))
    return {"difference_pp": float(dist.mean()), "ci95_pp": np.quantile(dist[draws].mean(1), [.025,.975]).tolist(),
            "wordings": summary}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference")
    cli.add_argument("candidate")
    cli.add_argument("output", type=Path)
    cli.add_argument("--rows", type=int, nargs="+", default=(369, 422))
    arg = cli.parse_args()
    plan = author.freeze()
    cases = author.read(author.ROWS)
    old, old_pins = load_arm(plan, cases, arg.reference)
    new, new_pins = load_arm(plan, cases, arg.candidate)
    score = pair(plan, old, new, set(arg.rows))
    write_json(arg.output, {"protocol_sha256": sha(author.LOCK), "reference": arg.reference,
                            "candidate": arg.candidate, "shared_rows": list(arg.rows),
                            "pins": old_pins | new_pins, **score})
    print(arg.reference, arg.candidate, score["difference_pp"], score["ci95_pp"],
          {g: {k: v for k, v in x.items() if k != "forks"} for g, x in score["wordings"].items()},
          flush=True)
