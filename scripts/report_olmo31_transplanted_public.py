"""Pair all public outputs of the two transported-row checkpoints."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_transplanted_row_math as math
from scripts import eval_olmo31_transplanted_signature as signature
from scripts import report_olmo31_official_boundary as comparison
from scripts.ifeval_run import sha, verify, write_json

READ = math.READ
EVAL = math.evaluation
STUDY = math.row
ROLES = ("math31", "code31", *STUDY.ROLES)


def collect(role, group, folder, lock, spec, cases):
    refs, output = {}, {}
    for path in sorted(folder.glob(f"{group}_*.json")):
        r = READ(path)
        verify(lock, r["protocol_sha256"])
        verify(r["raw"], r["sha256"])
        if r["model"] != spec:
            raise ValueError("An unchanged math or signature input used a different model")
        refs[str(path)] = sha(path)
        for item in READ(r["raw"]):
            if item["id"] in output:
                raise ValueError("Duplicate scored question")
            output[item["id"]] = item
    if set(output) != {q["id"] for q in cases}:
        raise ValueError(f"Incomplete output for {role}/{group}")
    return output, refs


def main():
    study = comparison.study
    _, public = study.freeze()
    _, policy = STUDY.freeze()
    built = READ(STUDY.BUILD)
    verify(STUDY.LOCK, built["protocol_sha256"])
    specs = public["models"] | built["artifacts"]
    reference_cases = EVAL.prompts("official")
    code_cases = READ(study.ROWS)["official"]
    groups, refs, trajectories = {}, {}, {}
    for role in ROLES:
        rec = {}
        trajectories[role] = {}
        for name in (*math.GROUPS, signature.GROUP):
            if role in STUDY.ROLES:
                target = math if name in math.GROUPS else signature
                folder, protocol = target.REPORT / "official" / role, target.LOCK
            else:
                folder, protocol = EVAL.native.REPORT / role, EVAL.native.LOCK
            raw, pins = collect(role, name, folder, protocol, specs[role], reference_cases[name])
            refs.update(pins)
            criterion = "strict" if name in math.GROUPS else "correct"
            rec[name] = {i: bool(q[criterion]) for i, q in raw.items()}
            trajectories[role][name] = raw
        for variant in study.NEW:
            if role in STUDY.ROLES:
                folder, protocol = STUDY.REPORT / "official", STUDY.LOCK
            else:
                folder, protocol = study.REPORT, study.LOCK
            f = folder / f"{role}_official_{variant}.json"
            r = READ(f)
            verify(protocol, r["protocol_sha256"])
            verify(r["raw"], r["raw_sha256"])
            if r["checkpoint"] != specs[role]["shards"]:
                raise ValueError("A complete code result used a different model")
            refs[str(f)] = sha(f)
            raw = READ(r["raw"])
            if len(raw) != len(code_cases[variant]) or {q["id"] for q in raw} != {q["id"] for q in code_cases[variant]}:
                raise ValueError("Incomplete full-code outputs")
            for suffix, criterion in (("", "correct"), ("_eos", "strict")):
                rec[variant+suffix] = {q["id"]: bool(q[criterion]) for q in raw}
        groups[role] = rec

    rng = np.random.default_rng(policy["seed"])
    maths = len(reference_cases[math.GROUPS[0]])
    codes = len(code_cases[study.NEW[0]])
    m_index = rng.integers(maths, size=(policy["draws"], maths))
    c_index = rng.integers(codes, size=(policy["draws"], codes))
    results = {}
    for code_suffix, case_label in (("", "executed"), ("_eos", "full_program_eos")):
        points, draws = {}, {}
        for role, rec in groups.items():
            m = comparison.pair(rec, math.GROUPS)
            c = comparison.pair(rec, (signature.GROUP, *(v+code_suffix for v in study.NEW)))
            points[role] = {"math": float(m.mean())*100, "code": float(c.mean())*100,
                            "macro": float((m.mean()+c.mean())*50)}
            draws[role] = (m[m_index].mean(axis=1)+c[c_index].mean(axis=1))*50
        res = {"scores": points}
        for label, controls in (("strongest_teacher", ("math31", "code31")),
                                ("opposite", ("math_reverse",)),
                                ("verified_strongest_or_opposite", ("math31", "code31", "math_reverse"))):
            profile = np.maximum.reduce([draws[r] for r in controls])
            delta = draws["math_forward"] - profile
            change = points["math_forward"]["macro"] - max(points[r]["macro"] for r in controls)
            res[label] = {"difference_pp": change, "ci95_pp": np.quantile(delta, (.025,.975)).tolist()}
        results[case_label] = res
    counts = {r: {name: [sum(a.values()), len(a)] for name, a in d.items()} for r, d in groups.items()}
    exact = {}
    for role in STUDY.ROLES:
        exact[role] = {}
        for name, rows in trajectories[role].items():
            baseline = trajectories["math31"][name]
            exact[role][name] = {
                "n": len(rows),
                "tokens_and_finish_exact": sum(all(row[field] == baseline[qid][field]
                                                   for field in ("tokens", "finish"))
                                               for qid, row in rows.items()),
            }
    write_json(STUDY.REPORT / "public_comparison.json", {
        "protocol_sha256": sha(STUDY.LOCK), "base_protocol_sha256": sha(study.LOCK),
        "score_script_sha256": sha(Path(__file__)), "counts": counts, "scores": results,
        "paired_outcomes": groups, "math_and_signature_exact_parity": exact, "receipt_pins": refs,
    })
    print(counts, results, flush=True)


if __name__ == "__main__":
    main()
