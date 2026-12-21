"""Read the frozen actual teacher responses and compute task-wise paired coverage."""

import numpy as np

from scripts import eval_olmo3_think_complementarity as primary
from scripts.ifeval_run import sha, verify, write_json


def paired(index, rows, field):
    roles = list(rows)
    matrix = np.array([[a[field] for a in seen] for seen in rows.values()], dtype=bool)
    names = {r: matrix[i] for i, r in enumerate(roles)}
    sample = {r: v[index] for r, v in names.items()}
    union = matrix.any(axis=0)
    result = {"per_teacher": {r: int(v.sum()) for r, v in names.items()}, "union": int(union.sum()),
              "exclusive": {r: [q["id"] for i, q in enumerate(rows[r]) if v[i] and matrix[:, i].sum() == 1]
                            for r, v in names.items()}}
    if "think" in roles:
        compare, point, extra = {}, {}, {}
        for r, trial in sample.items():
            if r == "think":
                continue
            draws = (sample["think"].astype(float) - trial).mean(axis=-1) * 100
            compare[r] = np.quantile(draws, [0.025, 0.975]).tolist()
            point[r] = float((names["think"].astype(float) - names[r]).mean() * 100)
            extra[r] = [q["id"] for i, q in enumerate(rows[r]) if names["think"][i] and not names[r][i]]
        old = [v for r, v in names.items() if r != "think"]
        result |= {"think_minus_paired_pp": point, "think_minus_paired_95_pp": compare,
                   "think_pairwise_new_ids": extra,
                   "think_new_vs_old_union": [q["id"] for i, q in enumerate(rows["think"])
                                              if names["think"][i] and not any(v[i] for v in old)]}
    return result


def read_group(lock, domain, paths, extra_fields=()):
    args = primary.read(lock)
    cohort = args["rows"][domain] if isinstance(args["rows"], dict) else args["rows"]
    ids = [r["id"] for r in cohort]
    found, evidence = {}, {}
    for role, path in paths.items():
        if not path.exists():
            continue
        raw = primary.read(path)
        verify(lock, raw["protocol_sha256"])
        index = {item["id"]: item for item in raw["rows"]}
        if len(index) != len(raw["rows"]) or set(index) != set(ids):
            raise ValueError(f"Non-unique or mismatched teacher result IDs: {role}/{domain}")
        found[role] = [index[i] for i in ids]
        evidence[str(path)] = sha(path)
    if not found:
        return {"missing_roles": list(paths)}
    n = len(ids)
    indices = np.random.default_rng(primary.SEED).integers(0, n, size=(10000, n))
    return {"n": n, "raw_sha256": evidence, "missing_roles": sorted(paths.keys() - found.keys()),
            "eos": {r: sum(x["finish"] == "eos" for x in a) for r, a in found.items()},
            "median_tokens": {r: float(np.median([len(x["tokens"]) for x in a])) for r, a in found.items()},
            "scores": {k: paired(indices, found, k) for k in ("strict", "correct", *extra_fields)}}


def joint_code_interface(p, table, interface):
    if interface not in table:
        return {}
    roles = [r for r in primary.ROLES if r not in table["shared_math"]["missing_roles"] and
             r not in table[interface]["missing_roles"]]
    rng = np.random.default_rng(primary.SEED + 1)
    observed, draws, union = [], [], []
    for domain, suffix in (("math", "shared_math"), ("code", f"{interface}_code")):
        data = []
        for role in roles:
            raw = primary.read(primary.WORK / f"{role}_{suffix}.json")["rows"]
            values = {v["id"]: v["strict"] for v in raw}
            data.append([values[q["id"]] for q in p["rows"][domain]])
        array = np.array(data, dtype=bool)
        if not array.size:
            return {}
        sampled = rng.integers(0, array.shape[1], (10000, array.shape[1]))
        observed.append(array.mean(axis=1))
        draws.append(array[:, sampled].mean(axis=-1))
        union.append(array.any(axis=0).mean())
    score = np.mean(observed, axis=0)
    bootstrap = np.mean(draws, axis=0)
    result = {"scope": f"Equal-weight strict shared math plus posthoc {interface} code interface; same fresh questions, no new fits.",
              "per_teacher_pct": dict(zip(roles, (100 * score).tolist(), strict=True)),
              "oracle_union_pct": float(100 * np.mean(union))}
    if "think" in roles and len(roles) > 1:
        pos = roles.index("think")
        olds = [i for i, r in enumerate(roles) if r != "think"]
        delta = bootstrap[pos] - bootstrap[olds].max(axis=0)
        result |= {"think_minus_best_old_pp": float(100 * (score[pos] - score[olds].max())),
                   "think_minus_best_old_paired_95_pp": (100 * np.quantile(delta, [0.025, 0.975])).tolist()}
    return result


def main():
    p = primary.freeze()
    work = primary.WORK
    report = primary.REPORT
    ro = primary.ROLES
    results = {f"shared_{d}": read_group(primary.LOCK, d, {r: work / f"{r}_shared_{d}.json" for r in ro})
               for d in p["rows"]}
    for label, args in (("closed", ("clipped_strict", "clipped_correct")), ("stock", ())):
        lock = report / f"{label}_code_protocol.json"
        if lock.exists():
            results[label] = read_group(lock, "code", {r: work / f"{r}_{label}_code.json" for r in ro}, args)
    controls = {}
    for d, cases in p["rows"].items():
        path = work / f"think_think_chat_{d}.json"
        if not path.exists():
            continue
        item = primary.read(path)
        verify(primary.LOCK, item["protocol_sha256"])
        wanted = {q["id"] for q in cases if "think_chat_ids" in q}
        actual = {row["id"]: row for row in item["rows"]}
        if set(actual) != wanted:
            raise ValueError("Unexpected published chat subset")
        source = primary.read(work / f"think_shared_{d}.json")["rows"]
        matched = {row["id"]: row for row in source if row["id"] in wanted}
        controls[d] = {"chat_sha256": sha(path), "n": len(actual), **{
            name: {"strict": sum(v["strict"] for v in outcome.values()), "raw": sum(v["correct"] for v in outcome.values()),
                   "eos": sum(v["finish"] == "eos" for v in outcome.values())}
            for name, outcome in (("published_chat", actual), ("shared", matched))}}
    output = {"protocol_sha256": sha(primary.LOCK), "panels": results, "think_published_chat": controls,
              "math_and_stock_code": joint_code_interface(p, results, "stock"),
              "math_and_closed_code": joint_code_interface(p, results, "closed"),
              "claim": "Per-response archive only. A union assumes access to per-item correctness. Separate prompt variants re-use the same program cases and are not independent replications."}
    write_json(report / "paired_panels.json", output)


if __name__ == "__main__":
    main()
