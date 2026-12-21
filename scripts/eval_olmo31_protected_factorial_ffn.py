"""Cold-score the protected physical FFN on unchanged factorial protocols."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import olmo31_protected_factorial_ffn as fit
from scripts import report_olmo31_reciprocal_ffn_factorial as base
from scripts.ifeval_run import sha, write_json

study, evaluation = fit.study, fit.evaluation
math, code = evaluation.math, evaluation.code
REG = fit.REPORT / "native_registration.json"
MATH_REG, CODE_REG = fit.REPORT / "math_registry.json", fit.REPORT / "code_registry.json"


def freeze():
    if REG.exists():
        lock = study.ffn.study.leases.pinned(REG)
        return lock, study.read(MATH_REG), study.read(CODE_REG)
    _, old_math, old_code = evaluation.register()
    candidate = study.ffn.study.leases.pinned(fit.OUT)["branches"]["protected"]["model"]
    models = old_math["models"] | {fit.ROLE: evaluation.export_spec(fit.OUT, candidate)}
    path = Path(candidate["path"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    for protocol in (study.MATH_PROTO, study.CODE_PROTO):
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]
               for q in study.read(protocol)["cases"]):
            raise ValueError("Protected recompile has different tokenizer input semantics")
    m = old_math | {"models": models}
    c = old_code | {"models": models}
    write_json(MATH_REG, m)
    c["blind_registry_sha256"] = sha(MATH_REG)
    write_json(CODE_REG, c)
    refs = (Path(__file__), fit.OUT, fit.LOCK, evaluation.REG, study.MATH_PROTO, study.CODE_PROTO, MATH_REG, CODE_REG)
    manifest = {"pins": {str(p): sha(p) for p in refs}, "role": fit.ROLE, "models": models,
                "scope": "Re-use measured factorial input, generation and scoring after predeclared "
                         "development-only math protection. No tuning on the re-read outcomes."}
    write_json(REG, manifest)
    return manifest, m, c


def run(panel, gpu):
    _, _, registry = freeze()
    lease = study.attention.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if panel == "math":
            with patch.multiple(math, LOCK=study.MATH_PROTO, MODELS=MATH_REG, WORK=fit.WORK / panel):
                math.run(fit.ROLE, f"cuda:{gpu}")
        else:
            torch.set_num_threads(4)
            torch.cuda.set_device(gpu)
            with patch.multiple(code, LOCK=study.CODE_PROTO, REGISTRY=CODE_REG, WORK=fit.WORK / panel):
                code.run_one(study.read(study.CODE_PROTO), registry, fit.ROLE, gpu)


def report():
    manifest, _, _ = freeze()
    refs = [Path(__file__), REG, base.OUT]
    records, total = {}, {}
    for i, (domain, path, registry, registry_key, raw_orig) in enumerate((
        ("math", study.MATH_PROTO, MATH_REG, "model_registry_sha256", evaluation.MATH_RAW),
        ("code", study.CODE_PROTO, CODE_REG, "registry_sha256", evaluation.CODE_RAW),
    )):
        policy = base.condition(domain, "primary")
        old_reg = study.MATH_REG if domain == "math" else study.CODE_REG
        old_source = evaluation.original.MATH_RAW if domain == "math" else evaluation.original.CODE_RAW
        previous_reg = (evaluation.original.MATH_DIR if domain == "math" else
                        evaluation.original.CODE_DIR) / "checkpoints.json"
        protected, order, guard_refs = base.scores(
            fit.WORK / domain, path, registry, registry_key, (fit.ROLE,), manifest["models"])
        unprotected, _, joint_refs = base.scores(
            raw_orig, path, old_reg, registry_key, (study.ROLE, study.FFN), manifest["models"])
        endpoints, _, old_refs = base.scores(
            old_source, path, previous_reg, registry_key, (study.BASE, study.ATTN, *study.TEACHERS), manifest["models"])
        refs.extend([*guard_refs, *joint_refs, *old_refs, path, registry, old_reg, previous_reg])
        arrays = {r: np.asarray([policy(x) for x in rows], dtype=np.int8)
                  for r, rows in (protected | unprotected | endpoints).items()}
        rng = np.random.default_rng(study.freeze()["bootstrap_seed"] + i)
        draws = rng.integers(len(order), size=(study.freeze()["bootstrap_draws"], len(order)))
        scores = base.summarize(arrays, draws)
        records[domain] = {"n": len(order), "counts": {r: int(v.sum()) for r, v in arrays.items()},
                           "vs_unprotected": base.changes({study.BASE: arrays[study.ROLE],
                                                            study.ROLE: arrays[fit.ROLE]}, order)}
        total[domain] = scores
    macro = {r: tuple((a + b) / 2 for a, b in zip(total["math"][r], total["code"][r], strict=True))
             for r in total["math"]}
    p, draw = macro[fit.ROLE]
    targets = {name: base.interval(p - point, draw - samples) for name, (point, samples) in macro.items()
               if name != fit.ROLE}
    p0 = max(macro[r][0] for r in study.TEACHERS)
    d0 = np.maximum.reduce([macro[r][1] for r in study.TEACHERS])
    targets["best_complete_teacher"] = base.interval(p - p0, draw - d0)
    outcome = {"pins": {str(p): sha(p) for p in refs}, "domains": records,
               "equal_domain_percent": {r: 100 * val[0] for r, val in macro.items()}, "contrasts": targets}
    write_json(fit.REPORT / "paired.json", outcome)
    print({d: v["counts"] for d, v in records.items()}, targets, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "report"))
    cli.add_argument("--panels", nargs="+", choices=("math", "code"), default=["math"])
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    if options.action == "freeze":
        freeze()
    elif options.action == "report":
        report()
    else:
        for panel in options.panels:
            run(panel, options.gpu)
