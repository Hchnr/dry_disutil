"""Attribute score interactions to the archived native prefix and termination changes."""

from collections import Counter
from pathlib import Path

from scripts import eval_olmo31_protected_factorial_ffn as guard
from scripts.ifeval_run import sha, verify, write_json

study, evaluation = guard.study, guard.evaluation
OUT = study.REPORT / "trajectory_interactions.json"


def prefix_length(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def read_role(role, domain):
    original = evaluation.original
    if role == guard.fit.ROLE:
        root = guard.fit.WORK
        registry = guard.MATH_REG if domain == "math" else guard.CODE_REG
        raw = root / domain / f"{role}.json"
    elif role in (study.BASE, study.ATTN):
        root, public = (original.MATH_RAW, original.MATH_DIR) if domain == "math" else (
            original.CODE_RAW, original.CODE_DIR
        )
        raw, registry = root / f"{role}.json", public / "checkpoints.json"
    else:
        root, registry = (evaluation.MATH_RAW, study.MATH_REG) if domain == "math" else (
            evaluation.CODE_RAW, study.CODE_REG
        )
        raw = root / f"{role}.json"
    saved = study.read(raw)
    verify(study.MATH_PROTO if domain == "math" else study.CODE_PROTO, saved["protocol_sha256"])
    verify(registry, saved["model_registry_sha256" if domain == "math" else "registry_sha256"])
    models = study.read(registry)["models"]
    if saved["role"] != role or saved["model"] != models[role]:
        raise ValueError(f"Mismatched trajectory artifact {raw}")
    return {x["id"]: x for x in saved["rows"]}, (raw, registry)


def reason(destination, domain):
    if domain == "math":
        content = "correct_number" if destination["exact"] else "wrong_or_missing_number"
    else:
        content = destination["verdict"]
    return f'{content}/{destination["finish"]}'


def compare(first, second, domain, ids):
    score = (lambda q: q["strict"]) if domain == "math" else (lambda q: q["verdict"] == "pass")
    changed, causes = [], Counter()
    untouched = sum(first[i]["tokens"] == second[i]["tokens"] and first[i]["finish"] == second[i]["finish"]
                    for i in ids)
    for i in ids:
        a, b = first[i], second[i]
        change = int(score(b)) - int(score(a))
        if change:
            dest = reason(b, domain)
            causes["gain" if change > 0 else f"loss_{dest}"] += 1
            changed.append({"id": i, "delta": change, "common_emitted_prefix": prefix_length(a["tokens"], b["tokens"]),
                            "before_tokens": len(a["tokens"]), "after_tokens": len(b["tokens"]),
                            "before": reason(a, domain), "after": dest})
    return {"total": len(ids), "unchanged_tokens_and_stop": untouched, "types": dict(causes), "changed": changed}


def main():
    refs = [Path(__file__), study.MATH_PROTO, study.CODE_PROTO, evaluation.REG, guard.REG]
    domains = {}
    roles = (study.BASE, study.ATTN, study.FFN, study.ROLE, guard.fit.ROLE)
    for key, protocol in (("math", study.MATH_PROTO), ("code", study.CODE_PROTO)):
        ids = [q["id"] for q in study.read(protocol)["cases"]]
        all_rows = {}
        for role in roles:
            raw, files = read_role(role, key)
            if set(raw) != set(ids):
                raise ValueError("Native trajectory cohort differs")
            all_rows[role] = raw
            refs += files
        pairs = ((study.BASE, study.ATTN), (study.BASE, study.FFN), (study.ATTN, study.ROLE),
                 (study.ROLE, guard.fit.ROLE))
        domains[key] = {f"{source}_to_{target}": compare(all_rows[source], all_rows[target], key, ids)
                        for source, target in pairs}
    record = {"pins": {str(p): sha(p) for p in set(refs)}, "domains": domains,
              "scope": "Post-hoc paired native trajectories. Exact shared emitted prefix and termination only "
                       "describe observed behavior, without estimating a counterfactual token or causal direction."}
    write_json(OUT, record)
    print({k: {a: row["types"] for a, row in v.items()} for k, v in domains.items()}, flush=True)


if __name__ == "__main__":
    main()
