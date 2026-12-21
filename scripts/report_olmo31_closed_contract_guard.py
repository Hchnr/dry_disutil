"""Pair cold two-row candidate scores against both teachers and its source."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import audit_olmo31_contract_strict_format as strict
from scripts import fit_olmo31_closed_contract_guard as guard
from scripts.ifeval_run import sha, verify, write_json

study = guard.study
READ = study.READ
METRICS = ("execution", "execution_eos", "format", "joint")
OUT = guard.REPORT/"fresh_comparison.json"


def main():
    p, _ = guard.freeze()
    built = READ(guard.BUILD)
    verify(guard.LOCK, built["protocol_sha256"])
    specs = p["models"] | built["checkpoints"]
    all_cases = READ(study.ROWS)["fresh"]
    vocab = Path(specs["math_forward"]["path"])/"tokenizer.json"
    tok = Tokenizer.from_file(str(vocab))
    traces, receipts = {}, {}
    for role, spec in specs.items():
        traces[role] = {}
        for view in study.VIEWS:
            f = study.REPORT/f"{role}_fresh_{view}.json"
            r = READ(f)
            verify(study.LOCK, r["protocol_sha256"])
            verify(r["raw"], r["raw_sha256"])
            if r["checkpoint"]!=spec["shards"]:
                raise ValueError("The native comparison used a different frozen artifact")
            agree = all_cases[view]
            raw = READ(r["raw"])
            if len(raw)!=len(agree) or {q["id"] for q in raw}!={q["id"] for q in agree}:
                raise ValueError("Missing paired fresh functions")
            case = {}
            for q in raw:
                mode = view.removesuffix("_break")
                complies = strict.matching_format(mode, tok.decode(q["tokens"], skip_special_tokens=False))
                case[q["id"]] = {"execution":q["correct"], "execution_eos":q["strict"],
                                 "format":complies,"joint":complies and q["strict"], "opening":q["requested_opening"]}
            traces[role][view] = case
            receipts[str(f)] = sha(f)
    rng = np.random.default_rng(p["seed"])
    keys = sorted(q["id"] for q in all_cases[study.VIEWS[0]])
    resample = rng.integers(len(keys), size=(p["draws"],len(keys)))
    report = {}
    for label, views in (("all", study.VIEWS), ("fenced", study.VIEWS[:2]), ("plain", study.VIEWS[2:])):
        report[label] = {}
        for metric in METRICS:
            f = {role:np.array([[by_view[v][key][metric] for v in views] for key in keys],dtype=float).mean(axis=1)
                 for role,by_view in traces.items()}
            possible = {role:100*values[resample].mean(1) for role,values in f.items()}
            current = possible[guard.ROLES[0]]
            target = f[guard.ROLES[0]].mean()
            contrasts = {}
            for role in ("math_forward", guard.ROLES[1], "strongest_teacher"):
                choices = (role,) if role in f else ("math31","code31")
                delta = current-np.maximum.reduce([possible[r] for r in choices])
                contrasts[role] = {"difference_pp":100*float(target-max(f[r].mean() for r in choices)),
                                   "ci95_pp":np.quantile(delta,[.025,.975]).tolist()}
            report[label][metric] = {"rates": {role:100*float(v.mean()) for role,v in f.items()},
                                     "forward_against":contrasts}
    counts = {role:{view:{m:sum(q[m] for q in rs.values()) for m in (*METRICS,"opening")}
                    for view,rs in vs.items()} for role,vs in traces.items()}
    write_json(OUT, {"source_construction_sha256":sha(guard.BUILD), "protocol_sha256":sha(study.LOCK),
                     "receipt_pins":receipts, "programs":len(keys), "counts":counts,
                     "paired":report,"per_case":traces})
    print(counts, report["all"]["joint"], flush=True)


if __name__=="__main__":
    main()
