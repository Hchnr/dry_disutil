"""Aggregate the original public math and code decision, including math regressions."""

import argparse

import numpy as np

from scripts import audit_olmo31_static_body_public as measure
from scripts.ifeval_run import sha, verify, write_json


def main(overlay):
    _,plan,archive = measure.freeze()
    report = measure.REPORT if not overlay else next(
        measure.qk.row.REPORT.glob("length_aligned_sided_qk/static_body_overlay"))
    lock = report/"protocol.json"
    rng = np.random.default_rng(147593)
    paired, refs = {}, {}
    for part in ("math","code","signature"):
        tag = f"public_{part}" if overlay else part
        f = report/f"{tag}.json"
        r = measure.phase.READ(f)
        verify(lock,r["protocol_sha256"])
        verify(r["raw"],r["raw_sha256" if overlay else "sha256"])
        output = measure.phase.READ(r["raw"])
        refs[str(f)] = sha(f)
        for group,(_,_,_,old,m) in measure.cases(plan,archive,part).items():
            rows = {q["id"]:q for q in output[group]}
            if set(rows) != set(old):
                raise ValueError("Incomplete cold public pairing")
            paired[group] = {
                "base":{k:bool(q[m]) for k,q in old.items()},
                "edited":{k:bool(q[m]) for k,q in rows.items()}}
    archive_file = measure.qk.row.REPORT/"public_comparison.json"
    reference = measure.phase.READ(archive_file)
    for teacher in ("math31","code31"):
        for group,row in paired.items():
            name = f"{group}_eos" if group in measure.qk.CODE_GROUPS else group
            row[teacher] = reference["paired_outcomes"][teacher][name]
    refs[str(archive_file)] = sha(archive_file)
    subsets = {"math":measure.qk.MATH_GROUPS,"code":("code_completion",*measure.qk.CODE_GROUPS)}
    arms, summaries, samples = ("base","edited","math31","code31"),{},{}
    for kind,groups in subsets.items():
        keys = sorted(paired[groups[0]]["base"])
        draws = rng.integers(len(keys),size=(30000,len(keys)))
        native = {}
        for arm in arms:
            if any(set(paired[g][arm])!=set(keys) for g in groups):
                raise ValueError("The public teacher pairing is incomplete")
            native[arm] = 100*np.array([[row[arm][k] for k in keys] for row in (paired[g] for g in groups)]).mean(0)
        samples[kind] = {a:v[draws].mean(1) for a,v in native.items()}
        change = samples[kind]["edited"]-samples[kind]["base"]
        summaries[kind] = {"scores":{k:float(v.mean()) for k,v in native.items()},
                           "delta_pp":float((native["edited"]-native["base"]).mean()),
                           "paired_ci95_pp":np.quantile(change,[.025,.975]).tolist()}
    point = {a:float(np.mean([s["scores"][a] for s in summaries.values()])) for a in arms}
    means = {a:np.stack([s[a] for s in samples.values()]).mean(0) for a in arms}
    contrasts = {}
    for label,chosen in (("previous_fusion",("base",)),("strongest_intact",("math31","code31"))):
        actual = means["edited"]-np.maximum.reduce([means[a] for a in chosen])
        contrasts[label] = {"delta_pp":point["edited"]-max(point[a] for a in chosen),
                            "paired_ci95_pp":np.quantile(actual,[.025,.975]).tolist()}
    result = {"protocol_sha256":sha(lock),"pins":refs,"paired":summaries,"macro_scores":point,
              "macro_contrasts":contrasts,"math_passes_original_minus_five_pp_lower":
                  summaries["math"]["paired_ci95_pp"][0]>=-5}
    write_json(report/("macro_comparison.json" if overlay else "comparison.json"),result)
    print(result["paired"],point,contrasts,result["math_passes_original_minus_five_pp_lower"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--overlay",action="store_true")
    main(cli.parse_args().overlay)
