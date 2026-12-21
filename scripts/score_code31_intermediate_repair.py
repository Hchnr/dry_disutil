"""Score the frozen Code3.1 intermediate repair comparison."""
import argparse
from collections import Counter

import numpy as np

from scripts import code31_intermediate_repair as protocol
from scripts import fit_code31_intermediate_repair as fit
from scripts.ifeval_run import REPORTS, sha, write_json
from scripts.math_code_readiness import read_json

SCORES = REPORTS / "code31_intermediate_repair_scores.json"
PREFIX = REPORTS / "code31_intermediate_repair_prefix_audit.json"


def audit_prefixes(device):
    import gc

    import torch
    from tokenizers import Tokenizer

    from drydistill.olmo_rope import olmo_layer_rope

    lock, cfg = protocol.freeze(), read_json(protocol.PLAN)
    fit.fit_lock()
    tokenizer = Tokenizer.from_file(lock["settings"]["tokenizer"])
    datasets = [protocol.read_run("discovery", alias) for alias in (protocol.CODE, protocol.MATH)]
    code, math = ({row["id"]: row for row in part["rows"]} for part in datasets)
    cases, _, _ = fit.witnesses(lock, code, math, tokenizer, cfg)
    if len(cases) != read_json(fit.RESULT)["raw_proposed_prefixes"]:
        raise ValueError("The archived branch inventory changed")
    results = {case["id"]: {"type": case["type"], "equation": case["scope"], "value": case["good_value"]}
               for case in cases}
    with torch.inference_mode():
        for alias in (protocol.CODE, protocol.MATH):
            model = fit.teacher_source(alias, device)
            with olmo_layer_rope(model):
                for case in cases:
                    _, scores, top = fit.branch(model, case)
                    scores = scores.float()
                    good = case["good"]
                    top5 = scores.topk(5)
                    results[case["id"]][alias] = {
                        "target_id": good, "target_rank": int((scores > scores[good]).sum()) + 1,
                        "target_minus_top": float(scores[good] - scores[top]),
                        "top5": [
                            {"id": j, "text": tokenizer.decode([j], skip_special_tokens=False), "score": s}
                            for j, s in zip(top5.indices.tolist(), top5.values.tolist())
                        ],
                    }
            del model
            gc.collect()
            torch.cuda.empty_cache()
    write_json(PREFIX, {
        "protocol_lock_sha256": sha(protocol.LOCK), "fit_sha256": sha(fit.RESULT),
        "same_original_construction_prefixes_no_selection": results,
    })
    print(PREFIX, sha(PREFIX))


def interval(a, b, seed, reps):
    a, b = np.asarray(a, dtype=np.int8), np.asarray(b, dtype=np.int8)
    different = a - b
    sampled = np.random.default_rng(seed).integers(len(a), size=(reps, len(a)))
    return {
        "estimate_pp": float(different.mean() * 100),
        "paired_percentile_95pp": np.percentile(different[sampled].mean(axis=1) * 100, [2.5, 97.5]).tolist(),
        "gains": int((different == 1).sum()), "losses": int((different == -1).sum()),
    }


def summary():
    lock, cfg = protocol.freeze(), read_json(protocol.PLAN)
    feasibility = read_json(fit.RESULT)
    roles = [protocol.CODE, protocol.MATH]
    if feasibility["feasible"]:
        roles += [cfg["candidate"], cfg["control"]]
    result = {
        "protocol_lock_sha256": sha(protocol.LOCK), "fit_lock_sha256": sha(fit.PLAN),
        "fit_record_sha256": sha(fit.RESULT), "roles": roles, "stages": {},
    }
    if PREFIX.exists():
        result["read_only_prefix_audit_sha256"] = sha(PREFIX)
    for stage in ("development", "independent"):
        authored = {x["row"]["id"]: x["row"] for x in lock["cohort"][stage]}
        values = {}
        for role in roles:
            run = protocol.read_run(stage, role)
            inv = {r["id"]: r for r in run["rows"]}
            if set(inv) != set(authored) or len(inv) != len(run["rows"]):
                raise ValueError(f"Changed case inventory for {stage}/{role}")
            traces = []
            for i, row in authored.items():
                x = inv[i]
                if row["task"] == "gsm_diag":
                    measurements = {
                        "math_numeric": x["correct"], "math_completed_numeric": int(protocol.whole(x)),
                        "math_strict_final": int(protocol.strict(x, row["answer"])), "math_cap": int(x["finish"] == "length"),
                    }
                else:
                    measurements = {"executed_code": x["correct"]}
                traces.append(dict(id=i, emitted_n=x["total_new"], finish=x["finish"], **measurements))
            keys = ("math_numeric", "math_completed_numeric", "math_strict_final", "math_cap", "executed_code")
            values[role] = {
                "checkpoint_sha256": run["checkpoint_sha256"], "pairs": traces, "preflight": run["preflight"],
                "scores": {k: sum(x[k] for x in traces if k in x) for k in keys},
                "denominators": {k: sum(k in x for x in traces) for k in keys},
                "mean_generated": {lang: float(np.mean([x["emitted_n"] for x in traces if key in x]))
                                   for lang, key in (("math", "math_numeric"), ("code", "executed_code"))},
                "finishes": dict(Counter(x["finish"] for x in traces)),
                "raw_sha256": sha(protocol.WORK / f"{stage}_{role}.json"),
            }
        comparison = {}
        reference = values[protocol.CODE]["pairs"]
        for role in roles[1:]:
            contender = values[role]["pairs"]
            comparison[role] = {}
            for metric in values[role]["scores"]:
                used = [(a, b) for a, b in zip(contender, reference) if metric in a]
                row = interval([a[metric] for a, _ in used], [b[metric] for _, b in used], cfg["seed"], cfg["bootstrap_reps"])
                comparison[role][metric] = row | {
                    "gained_ids": [a["id"] for a, b in used if a[metric] and not b[metric]],
                    "lost_ids": [a["id"] for a, b in used if b[metric] and not a[metric]],
                }
        result["stages"][stage] = {"values": values, "vs_code31": comparison}
    candidate = cfg["candidate"]
    if feasibility["feasible"]:
        gate = result["stages"]["development"]["vs_code31"][candidate]
        result["development_gate_pass"] = bool(
            gate["math_strict_final"]["gains"] and not any(gate[k]["losses"] for k in ("math_strict_final", "executed_code"))
        )
    else:
        result["development_gate_pass"] = None
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("score", "audit"), default="score", nargs="?")
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    if args.action == "audit":
        audit_prefixes(args.device)
    else:
        scores = summary()
        write_json(SCORES, scores)
        for stage, row in scores["stages"].items():
            print(stage, {k: v["scores"] for k, v in row["values"].items()})
        print(sha(SCORES))
