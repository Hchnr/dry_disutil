"""Blind same-size screen of the three-checkpoint Code revision support rule."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.code_test import check
from drydistill.fusion_export import Weights
from drydistill.generation import prompt
from drydistill.generation_report import bootstrap
from scripts import math_code_revision_diagnostic as diag
from scripts import math_counterfactual_protocol as counter
from scripts import tf_opd_code31_reference as sources
from scripts.export_olmo_code_revision_disjoint import PLAN, REPORT, TARGET, TOTAL
from scripts.ifeval_run import sha, verify, write_json


WORK = Path("results/ifeval_fusion/olmo_code_revision_disjoint")
LOCK = REPORT / "screen_protocol.json"
MODELS = {"code31": Path("data/models/olmo-code31"), "code": Path("data/models/olmo-code"), "disjoint": TARGET}
SALT = "drydistill-code-revision-disjoint-screen-v1"
CONCURRENT_LOCK = Path("reports/delta_geometry/math_fusion_code_readout/protocol.json")


def read(path):
    return json.loads(path.read_text())


def receipt(role):
    return MODELS[role] / ("fusion.json" if role == "disjoint" else "source.json")


def code_index(row):
    return int(row["id"].rsplit("-", 1)[-1])


def choose_code(label, pool, blocked, maximum):
    prior = {diag.words(x) for x in blocked if x}
    seen = set().union(*(diag.grams(x) for x in prior))
    choices = []
    for row in sorted(pool, key=lambda x: sha256(f"{SALT}/{label}/{x['id']}".encode()).digest()):
        q = diag.words(row["question"])
        grams = diag.grams(q)
        if q in prior or grams & seen or check(row["reference"], row["tests"]) != "pass":
            continue
        prior.add(q)
        seen.update(grams)
        choices.append({k: v for k, v in row.items() if k != "reference"} | {"source_split": label})
        if len(choices) == maximum:
            break
    return choices


def freeze():
    if LOCK.exists():
        return checked()
    candidate = read(receipt("disjoint"))
    verify(PLAN, candidate["plan_sha256"])
    if candidate["total_parameters"] != TOTAL or candidate["calibration_tokens"] != 0:
        raise ValueError("The candidate no longer has the frozen physical budget and zero-data construction")
    others, histories = sources.banned_rows()
    extra = [CONCURRENT_LOCK, Path("reports/delta_geometry/tf_opd_code31_reference/plan.json"),
             Path("reports/delta_geometry/math500_teacher_complementarity/plan.json"),
             Path("reports/delta_geometry/math_delta_gsm1k/plan.json"),
             Path("reports/delta_geometry/math_revision_trajectory/protocol.json"),
             Path("reports/delta_geometry/math_qk_verified_transfer_selection.json")]
    for file in extra:
        others.extend(sources.row_fields(read(file)))
    sibling_ids = {code_index(case["row"]) for group in read(CONCURRENT_LOCK)["cohorts"].values()
                   for case in group if case["row"]["task"] == "mbpp_diag"}
    if len(sibling_ids) != 168:
        raise ValueError("The other frozen MBPP experiment did not match its registered inventory")
    math = sources.take("code-revision-disjoint-svamp", sources.svamp_rows(), 48, others)
    prior = [*others, *(v["question"] for v in math)]
    validation = choose_code("validation", sources.mbpp_rows(511, 600, "validation"), prior, 14)
    pool = (r for r in sources.mbpp_rows(601, 974, "train") if code_index(r) not in sibling_ids)
    train = choose_code("train_reserve", pool, prior + [v["question"] for v in validation], 24 - len(validation))
    if len(validation) + len(train) != 24 or sibling_ids & {code_index(r) for r in validation + train}:
        raise ValueError("Insufficient reference-executed, previously unused MBPP cases")
    path = MODELS["code31"] / "tokenizer.json"
    settings = read(diag.LOCK)["archived_code_settings"]["config"] | {"tokenizer": str(path)}
    tok = Tokenizer.from_file(str(path))

    def packed(row):
        text, limit = prompt(row, settings)
        return {"row": row, "input": tok.encode(text, add_special_tokens=False).ids, "limit": limit}

    files = [Path(__file__), PLAN, diag.LOCK, path, MODELS["code"] / "tokenizer.json", TARGET / "tokenizer.json",
             Path(counter.__file__), Path("src/drydistill/generation.py"), Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/code_test.py"), Path("src/drydistill/generation_report.py"),
             sources.SVAMP, sources.source_math.old_mbpp.CORPUS, *histories, *extra]
    plan = {"candidate_sha256": sha(receipt("disjoint")), "models": {role: sha(receipt(role)) for role in MODELS},
            "files": {str(file): sha(file) for file in files}, "parameters": TOTAL, "settings": settings,
            "admission": "Primary raw-math/execution macro exceeds both full teachers, completed math and execution counts at least Code3.1, and raw-macro paired lower 95% bound against Code3.1 above zero.",
            "sampling": "48 fresh official SVAMP assertions, up to 14 original validated MBPP validation, remaining 24 code cases from previously unused training IDs, all reference-executed. File hashes and source partitions are frozen.",
            "sibling_disjoint_code_ids": len(sibling_ids), "cohort": [packed(row) for row in math + validation + train],
            "selection_salt": SALT}
    write_json(LOCK, plan)
    print(sha(LOCK), "math", len(math), "MBPP", len(validation), len(train), flush=True)
    return plan


def checked():
    plan = read(LOCK)
    for path, digest in plan["files"].items():
        verify(Path(path), digest)
    for role, expected in plan["models"].items():
        verify(receipt(role), expected)
    return plan


def output(role):
    return WORK / f"blind_{role}.json"


@torch.inference_mode()
def evaluate(role):
    plan = checked()
    folder = MODELS[role]
    if output(role).exists():
        raise FileExistsError(output(role))
    WORK.mkdir(exist_ok=True, parents=True)
    weights = read(receipt(role))["shards"] if role == "disjoint" else Weights(folder).source["weights"]
    for name, digest in weights.items():
        verify(folder / name, digest)
    torch.set_num_threads(6)
    device = "cuda:5"
    torch.cuda.set_device(device)
    model, info = AutoModelForCausalLM.from_pretrained(folder, device_map={"": device}, dtype=torch.bfloat16,
        attn_implementation="sdpa", trust_remote_code=False, local_files_only=True, output_loading_info=True)
    if (any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
            or sum(p.numel() for p in model.parameters()) != TOTAL):
        raise ValueError("Native model reload or equal physical budget failed")
    start = time.perf_counter()
    tok = Tokenizer.from_file(plan["settings"]["tokenizer"])
    rows, verification = counter.generate(model.eval(), plan["cohort"], tok, plan["settings"])
    if not all(verification["top1"]):
        raise ValueError("Native decode preflight failed")
    write_json(output(role), {"plan_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt(role)),
               "preflight": verification, "rows": rows, "shared_generation_seconds": time.perf_counter() - start})
    print(role, len(rows), sha(output(role)), flush=True)


def summarize():
    plan = checked()
    rows = {}
    for role in MODELS:
        raw = read(output(role))
        verify(LOCK, raw["plan_sha256"])
        verify(receipt(role), raw["checkpoint_sha256"])
        rows[role] = {r["id"]: r for r in raw["rows"]}
        if set(rows[role]) != {p["row"]["id"] for p in plan["cohort"]} or len(raw["rows"]) != len(plan["cohort"]):
            raise ValueError("Blind paired item inventory differs")
    items = {"math": [x["row"]["id"] for x in plan["cohort"] if x["row"]["task"] == "gsm_diag"],
             "code": [x["row"]["id"] for x in plan["cohort"] if x["row"]["task"] == "mbpp_diag"]}
    raw_by_endpoint, finish, split = {}, {}, {}
    for endpoint in ("raw", "completed"):
        raw_metrics = {k: np.asarray([[data[i]["correct"] and (k == "code" or endpoint == "raw" or data[i]["finish"] != "length")
                                      for i in ids] for data in rows.values()], dtype=np.float64) for k, ids in items.items()}
        point, draws = bootstrap(raw_metrics, 10_000, 20261219)
        macro, boot = point["specialty"], draws["specialty"]
        raw_by_endpoint[endpoint] = {"counts": {k: dict(zip(MODELS, v.sum(1).astype(int).tolist(), strict=True))
                                                for k, v in raw_metrics.items()},
                                     "percent": {k: dict(zip(MODELS, v.tolist(), strict=True)) for k,v in point.items()},
            "candidate_vs": {name: {"point_pp": float(macro[2] - macro[i]),
            "paired_95_pp": np.quantile(boot[2] - boot[i], [.025, .975]).tolist()} for i, name in enumerate(("code31", "code"))},
            "candidate_vs_best_teacher_95_pp": np.quantile(boot[2] - boot[:2].max(0), [.025, .975]).tolist()}
    for role, data in rows.items():
        finish[role] = {task: {"EOS": sum(data[i]["finish"] == "eos" for i in ids),
                              "length": sum(data[i]["finish"] == "length" for i in ids)} for task, ids in items.items()}
        split[role] = {category: {"n": sum(x["row"].get("source_split") == category for x in plan["cohort"]),
                                 "passed": sum(data[x["row"]["id"]]["correct"] for x in plan["cohort"]
                                               if x["row"].get("source_split") == category)} for category in ("validation", "train_reserve")}
    raw, completed = raw_by_endpoint["raw"], raw_by_endpoint["completed"]
    admit = (raw["percent"]["specialty"]["disjoint"] > max(raw["percent"]["specialty"][k] for k in ("code31","code"))
             and raw["candidate_vs"]["code31"]["paired_95_pp"][0] > 0
             and completed["counts"]["math"]["disjoint"] >= completed["counts"]["math"]["code31"]
             and raw["counts"]["code"]["disjoint"] >= raw["counts"]["code"]["code31"])
    result = {"plan_sha256": sha(LOCK), "evaluations": {n: sha(output(n)) for n in MODELS},
              "points": raw_by_endpoint, "MBPP_partition_results": split, "finishes": finish, "admitted": admit}
    write_json(REPORT / "screen_scores.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "evaluate", "score"))
    p.add_argument("--role", choices=tuple(MODELS))
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "score":
        summarize()
    elif args.role:
        evaluate(args.role)
    else:
        p.error("evaluate requires --role")
