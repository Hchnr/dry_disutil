"""Evaluate all factorial arms on held instances sharing a numeric and a code specification."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import eval_olmo31_reciprocal_ffn_factorial as evaluation
from scripts import olmo31_algorithm_siblings as design
from scripts import report_olmo31_reciprocal_ffn_factorial as summary
from scripts.ifeval_run import sha, write_json

study, signature = design.study, design.study.signature
LOCK = design.REPORT / "evaluation.json"


def freeze():
    if LOCK.exists():
        return signature.study.leases.pinned(LOCK)
    reg, _, _ = evaluation.register()
    config = design.freeze(reg["models"])
    refs = (Path(__file__), design.LOCK, design.CASES, evaluation.REG, signature.study.LOCK)
    note = {"pins": {str(p): sha(p) for p in refs}, "settings": config, "roles": study.ROLES,
            "bootstrap_seed": 202612201422, "draws": 20000,
            "scope": "Treat each family as one resampling cluster containing both the numeric question and "
                     "the executable program. Report same-family pairing and no post-hoc candidate selection."}
    write_json(LOCK, note)
    return note


def result_path(role):
    return design.REPORT / f"{role}_native.json"


@torch.inference_mode()
def run(role, gpu):
    frozen = freeze()
    dest = result_path(role)
    if dest.exists():
        return signature.study.leases.pinned(dest)
    reg, _, _ = evaluation.register()
    raw = reg["models"][role]
    original = signature.models()
    spec = {"path": raw["path"], "weights_sha256": raw["shards"]["model.safetensors"],
            "tokenizer_sha256": raw["tokenizer_sha256"], "config_sha256": raw["config_sha256"]}
    config = original | {"models": original["models"] | {role: spec}}
    settings = frozen["settings"]
    tasks = study.read(Path(settings["cases"]))
    rows = {}
    with signature.study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = signature.study.open_role(config, role, device)
        for domain in ("math", "code"):
            eligible = [q for q in tasks if q["category"] == domain]
            result, _, _ = signature.guard.generate(
                model, tok, eligible, {"batch": settings["batch"], "cap": settings[f"{domain}_cap"]}, config["stops"])
            rows[domain] = result
            print(role, domain, sum(q["correct"] for q in result), sum(q["strict"] for q in result),
                  len(result), flush=True)
    refs = (LOCK, evaluation.REG, Path(raw["receipt"]))
    receipt = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu, "results": rows}
    write_json(dest, receipt)
    return receipt


def report():
    plan = freeze()
    cases = study.read(Path(plan["settings"]["cases"]))
    families = [q["family"] for q in cases if q["category"] == "math"]
    file_refs = [Path(__file__), LOCK, design.CASES]
    rows = {}
    for role in study.ROLES:
        record = result_path(role)
        payload = signature.study.leases.pinned(record)
        if role != payload["role"]:
            raise ValueError(f"Wrong held model in {record}")
        for domain, decoded in payload["results"].items():
            expected = [q["id"] for q in cases if q["category"] == domain]
            if [q["id"] for q in decoded] != expected:
                raise ValueError(f"Wrong held case order in {record}")
        rows[role] = payload["results"]
        file_refs.append(record)
    rng = np.random.default_rng(plan["bootstrap_seed"])
    samples = rng.integers(len(families), size=(plan["draws"], len(families)))
    domain_stats, pair = {}, {}
    for domain in ("math", "code"):
        values = {role: np.array([q["strict"] for q in outcomes[domain]], dtype=np.int8)
                  for role, outcomes in rows.items()}
        domain_stats[domain] = {"strict": {r: int(v.sum()) for r, v in values.items()},
                                "functional": {r: sum(q["correct"] for q in outcomes[domain])
                                               for r, outcomes in rows.items()},
                                "contrasts": summary.factorial(summary.summarize(values, samples)),
                                "anchor_pairs": summary.changes(values, [q["id"] for q in cases
                                                                          if q["category"] == domain])}
        pair[domain] = values
    both = {r: pair["math"][r] & pair["code"][r] for r in study.ROLES}
    equal = {r: (pair["math"][r] + pair["code"][r]) / 2 for r in study.ROLES}
    result = {"pins": {str(p): sha(p) for p in file_refs}, "families": len(families), "domains": domain_stats,
              "both_strict": {r: int(v.sum()) for r, v in both.items()},
              "both_paired": summary.factorial(summary.summarize(both, samples)),
              "equal_domain_percent": {r: 100 * float(v.mean()) for r, v in equal.items()},
              "equal_paired": summary.factorial(summary.summarize(equal, samples))}
    write_json(design.REPORT / "paired.json", result)
    print(result["both_strict"], result["equal_domain_percent"], result["equal_paired"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "report"))
    cli.add_argument("--roles", nargs="+", choices=study.ROLES, default=[study.ROLE])
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    if options.action == "freeze":
        print(freeze()["settings"]["families"], flush=True)
    elif options.action == "report":
        report()
    else:
        for arm in options.roles:
            run(arm, options.gpu)
