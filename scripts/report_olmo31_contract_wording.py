"""Pair equivalent instruction renderings at the underlying function level."""

from pathlib import Path
from statistics import median

import numpy as np
from tokenizers import Tokenizer

from scripts import audit_olmo31_contract_strict_format as strict
from scripts import audit_olmo31_opening_row_reuse as row
from scripts import eval_olmo31_contract_one_word as single
from scripts import eval_olmo31_contract_wording_control as lexical
from scripts import eval_olmo31_output_contract as study
from scripts.ifeval_run import sha, verify, write_json

ROLES = lexical.ROLES
PRIMARY = ("fresh_matched", "fresh_no_empty_cue", "legacy_grader", "legacy_direct")
METRICS = ("execution", "strict_execution", "contract", "joint")
OUT = study.REPORT/"wording_comparison.json"
READ = study.READ


def collect(path, lock, spec, tok):
    r = READ(path)
    verify(lock, r["protocol_sha256"])
    verify(r["raw"], r["raw_sha256"])
    if r["checkpoint"] != spec["shards"]:
        raise ValueError("The receipt refers to a different checkpoint")
    out = {}
    for q in READ(r["raw"]):
        fmt = strict.matching_format("fenced", tok.decode(q["tokens"], skip_special_tokens=False))
        out[q["id"]] = {"execution": q["correct"], "strict_execution": q["strict"],
                        "contract": fmt, "joint": fmt and q["strict"], "opened": q["requested_opening"],
                        "tokens": len(q["tokens"]), "closed_without_body": row.early_closure(tok,q)}
    return out


def diff_stats(delta, ids):
    return {"gain":int((delta>0).sum()), "loss":int((delta<0).sum()),
            "difference_pp":float(100*delta.mean()),
            "ci95_pp":(100*np.quantile(delta[ids].mean(1), [.025,.975])).tolist()}


def report():
    p = study.freeze()
    lexical.freeze()
    single.freeze()
    tok = Tokenizer.from_file(str(Path(p["models"]["math_forward"]["path"])/"tokenizer.json"))
    traces, evidence = {}, {}
    for role in ROLES:
        traces[role] = {}
        for view in PRIMARY:
            path = lexical.REPORT/f"{role}_fresh_{view}.json"
            traces[role][view] = collect(path, lexical.LOCK, p["models"][role], tok)
            evidence[str(path)] = sha(path)
        word_paths = tuple(single.REPORT/f"{role}_fresh_{word}.json" for word in single.ALTERNATIVES)
        if all(f.exists() for f in word_paths):
            for word, path in zip(single.ALTERNATIVES, word_paths, strict=True):
                traces[role][word] = collect(path, single.LOCK, p["models"][role], tok)
                evidence[str(path)] = sha(path)
    ids = sorted(traces["math_forward"]["fresh_matched"])
    if any(set(ids)!=set(q) for styles in traces.values() for q in styles.values()):
        raise ValueError("Different question sets in the paired wording data")
    rng = np.random.default_rng(p["seed"]+1)
    draws = rng.integers(len(ids),size=(p["draws"],len(ids)))
    counts, paired, teachers = {}, {}, {}
    for role, variants in traces.items():
        counts[role],paired[role] = {},{}
        for variant, rows in variants.items():
            counts[role][variant] = {k:sum(q[k] for q in rows.values())
                                     for k in (*METRICS,"opened","closed_without_body")}
            counts[role][variant]["median_tokens"] = median(q["tokens"] for q in rows.values())
            paired[role][variant] = {k:diff_stats(np.array([
                float(rows[i][k])-float(variants["fresh_matched"][i][k]) for i in ids
            ]),draws) for k in METRICS}
    for variant in PRIMARY:
        teachers[variant] = {}
        for k in METRICS:
            values = {role:np.array([traces[role][variant][i][k] for i in ids],dtype=float) for role in ROLES}
            a,b,c = (values[x] for x in ("math_forward","math31","code31"))
            delta = a[draws].mean(1)-np.maximum(b[draws].mean(1),c[draws].mean(1))
            teachers[variant][k] = {"difference_pp":float(100*(a.mean()-max(b.mean(),c.mean()))),
                                    "ci95_pp":(100*np.quantile(delta,[.025,.975])).tolist()}
    write_json(OUT, {"pins":evidence, "functions":len(ids), "counts":counts, "with_original_wording":paired,
                     "against_highest_teacher":teachers, "per_case":traces})
    print(counts, flush=True)


if __name__ == "__main__":
    report()
