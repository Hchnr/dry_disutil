"""Score the one frozen sparse two-teacher writeback on unseen executable code."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from scripts import audit_olmo31_math_code_branch_rescue as math
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import fit_olmo31_joint_teacher_target_rows as fit
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

ROLES = ("fusion", "code", "math", "transport", "control")
SPLIT = "blind"


def spec(plan, role):
    if role in ("fusion", "code"):
        return trial.spec(plan, role)
    if role == "math":
        return math.checked()["model"] | {"parameters": trial.PARAMETERS}
    export = fit.read(fit.RECEIPT)
    verify(fit.LOCK, export["protocol_sha256"])
    verify(fit.SUMMARY, export["fit_sha256"])
    audit = fit.read(fit.SUMMARY)
    verify(fit.LOCK, audit["protocol_sha256"])
    if not audit["passed"]:
        raise ValueError("Only the fixed physically admitted branches can open the holdout")
    return export["models"][role]


def result_path(role):
    return fit.WORK / f"blind.{role}.json"


@torch.inference_mode()
def run(role, device):
    fit.checked()
    p = trial.checked()
    out = result_path(role)
    if out.exists():
        raise FileExistsError(out)
    identity = spec(p, role)
    root = Path(identity["path"])
    for filename, digest in identity["shards"].items():
        verify(root / filename, digest)
    tokenizer_path = root / "tokenizer.json"
    if role == "math":
        protocol = math.checked()
        verify(tokenizer_path, protocol["files"][str(tokenizer_path)])
        anchor, tokenizer, remap = math.token_remap(Path(p["tokenizer"]), tokenizer_path)
        base = trial.items(p, SPLIT, anchor)
        cases = [(case, tokenizer.encode(case["prompt"], add_special_tokens=False).ids, limit)
                 for case, _, limit in base]
        if any([remap[token] for token in actual] != expected
               for (_, actual, _), (_, expected, _) in zip(cases, base, strict=True)):
            raise ValueError("The native Math prompt does not preserve shared text tokens")
        p = p | {"stops": protocol["native_math_stops"]}
    else:
        verify(tokenizer_path, p["files"][p["tokenizer"]])
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        cases = trial.items(p, SPLIT, tokenizer)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    model = load_checkpoint(root, device)
    if sum(tensor.numel() for tensor in model.parameters()) != trial.PARAMETERS:
        raise ValueError("Holdout must use all equal-parameter physical models")
    rows = trial.previous.generate(model, p, tokenizer, cases, f"blind {role}")
    if Counter(row["id"] for row in rows) != Counter(case["id"] for case, _, _ in cases):
        raise ValueError("Missing or repeated case in the held-out results")
    write_json(out, {"protocol_sha256": sha(fit.LOCK), "split_sha256": sha(trial.split_lock(SPLIT)),
                     "shards": identity["shards"], "role": role, "rows": rows})
    print(role, Counter(row["verdict"] for row in rows), sha(out), flush=True)


def results(p, role, ids):
    source = fit.read(result_path(role))
    verify(fit.LOCK, source["protocol_sha256"])
    verify(trial.split_lock(SPLIT), source["split_sha256"])
    if source["shards"] != spec(p, role)["shards"] or source["role"] != role:
        raise ValueError("Incorrect checkpoint assigned to a code-holdout role")
    if Counter(row["id"] for row in source["rows"]) != Counter(ids):
        raise ValueError("Held-out case membership changed")
    return {row["id"]: row for row in source["rows"]}


def score():
    fit.checked()
    p = trial.checked()
    ids = trial.split_plan(SPLIT)["id"]
    arms = {role: results(p, role, ids) for role in ROLES}
    values = np.array([[arms[role][key]["verdict"] == "pass" for key in ids] for role in ROLES], dtype=float)
    _, draws = bootstrap({"code": values}, 10_000, 20261219)
    patch = ROLES.index("transport")
    paired = {}
    for i, role in enumerate(ROLES):
        if i == patch:
            continue
        diff = values[patch] - values[i]
        paired[role] = {
            "net_cases": int(diff.sum()), "added": int((diff == 1).sum()), "lost": int((diff == -1).sum()),
            "effect_pp": float(100 * diff.mean()),
            "ci95_pp": np.quantile(draws["code"][patch] - draws["code"][i], [0.025, 0.975]).tolist(),
        }
        if role != "math":
            paired[role]["different_token_sequences"] = sum(
                arms["transport"][key]["tokens"] != arms[role][key]["tokens"] for key in ids
            )
    teacher_indices = [ROLES.index(role) for role in ("code", "math")]
    teacher_sample = draws["code"][teacher_indices].max(axis=0)
    against_best = {
        "net_cases": int(values[patch].sum() - values[teacher_indices].sum(axis=1).max()),
        "effect_pp": float(100 * (values[patch].mean() - values[teacher_indices].mean(axis=1).max())),
        "ci95_pp": np.quantile(draws["code"][patch] - teacher_sample, [0.025, 0.975]).tolist(),
    }
    summary = {
        "protocol_sha256": sha(fit.LOCK), "export_sha256": sha(fit.RECEIPT),
        "split_sha256": sha(trial.split_lock(SPLIT)), "n": len(ids),
        "raw_sha256": {role: sha(result_path(role)) for role in ROLES},
        "passes": dict(zip(ROLES, values.sum(axis=1).astype(int).tolist(), strict=True)),
        "paired": paired, "versus_strongest_teacher": against_best,
        "advance_to_formal": all(item["net_cases"] > 0 for item in (paired["fusion"], paired["control"], against_best)),
        "rows": [{"id": key, "verdicts": {role: arms[role][key]["verdict"] for role in ROLES}} for key in ids],
    }
    write_json(fit.REPORT / "blind_scores.json", summary)
    print({key: value for key, value in summary.items() if key not in ("rows", "raw_sha256")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    run_parser = stages.add_parser("run")
    run_parser.add_argument("role", choices=ROLES)
    run_parser.add_argument("device")
    stages.add_parser("score")
    args = parser.parse_args()
    if args.stage == "run":
        run(args.role, args.device)
    else:
        score()
