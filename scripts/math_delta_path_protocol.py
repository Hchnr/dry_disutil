"""Seal natural training paths and disjoint execution screens for a task-vector fold."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import load_rows, prompt
from scripts import eval_math_code_external as external
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as counter
from scripts import math_phase_transfer as phase
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

LOCK = REPORTS / "math_delta_path_lock.json"
WORK = Path("results/ifeval_fusion/math_delta_path")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_delta_path")
TRAIN = Path("data/diagnostics/gsm8k_author_train.jsonl")
TRAIN_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
TRAIN_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
GUARDS = REPORTS / "math_qk_verified_transfer_selection.json"
ROLES = ("code", "math31", "directional", "uniform")
STAGES = ("trace", "develop", "holdout")
TRIAL_TOKEN_CAP = 16_384


def rank(salt, row):
    return sha256(f"drydistill/delta-path/{salt}/{row['id']}".encode()).digest()


def plan():
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    previous = read_json(external.LOCK)
    old = read_json(counter.LOCK)
    existing_math = [r["question"] for t in ("gsm8k", "gsm_diag") for r in load_rows(t)]
    existing_math += [r["Body"] + " " + r["Question"] for r in read_json(Path("data/diagnostics/svamp.json"))]
    existing_math += [r["row"]["question"] for r in previous["math"] + old["discovery"] + old["screen"]
                      if r["row"]["task"] == "gsm_diag"]
    old_math_grams = set().union(*(external.old_math.grams(q) for q in existing_math))
    verify(TRAIN, TRAIN_SHA)
    verify(external.ASDIV, external.ASDIV_SHA256)
    verify(external.old_mbpp.CORPUS, external.old_mbpp.DATA_SHA256)
    training = []
    for i, line in enumerate(TRAIN.read_text().splitlines()):
        original = json.loads(line)
        if original["answer"].count("<<") < 3:
            continue
        steps, sep, answer = original["answer"].rpartition("####")
        if not sep or old_math_grams & external.old_math.grams(original["question"]):
            continue
        item = {"id": f"gsm-author-train-{i:04d}", "task": "gsm_diag", "question": original["question"],
                "answer": answer.strip().replace(",", "")}
        if len(phase.ids(tok, prompt(item, settings)[0])) > 155:
            continue
        official = re.sub(r"<<[^>]*>>", "", steps).strip() + f"\nAnswer: {item['answer']}."
        training.append(item | {"author_solution": official})
    training.sort(key=lambda r: rank("training-v1", r))
    construction = training[:14]
    if len(construction) != 14:
        raise ValueError("Official training cohort is incomplete")
    independent = list(external.math_pool(existing_math + [r["question"] for r in construction]))
    independent.sort(key=lambda r: rank("holdout-v1", r))
    selected, retained_grams = [], set()
    for item in independent:
        grams = external.old_math.grams(item["question"])
        if retained_grams & grams:
            continue
        selected.append(item)
        retained_grams |= grams
        if len(selected) == 64:
            break
    if len(selected) < 64:
        svamp_lock = read_json(REPORTS / "math_phase_svamp_lock.json")
        svamp_file, digest = svamp_lock["source_files"]["SVAMP.json"]
        verify(Path(svamp_file), digest)
        used = {r["row"]["id"] for r in svamp_lock["cohort"]}
        previous_svamp = [r["row"]["question"] for r in svamp_lock["cohort"]]
        phrases = set().union(*(external.old_math.grams(q) for q in previous_svamp
                                + [r["question"] for r in construction + selected]
                                + [r["question"] for t in ("gsm8k", "gsm_diag") for r in load_rows(t)]))
        pool = [
            {"id": r["ID"], "task": "gsm_diag", "question": r["Body"] + " " + r["Question"],
             "answer": str(r["Answer"]), "source": "SVAMP"}
            for r in read_json(Path(svamp_file)) if r["ID"] not in used
        ]
        for row in sorted(pool, key=lambda item: rank("holdout-svamp-v1", item)):
            grams = external.old_math.grams(row["question"])
            if not grams & phrases:
                selected.append(row)
                phrases |= grams
            if len(selected) == 64:
                break
    earlier_codes = [r for t in ("humaneval", "mbpp_diag") for r in load_rows(t)]
    earlier_codes += [r["row"] for r in previous["code"] + old["screen"] if r["row"]["task"] == "mbpp_diag"]
    earlier_codes += [r["row"] for r in read_json(external.old_mbpp.LOCK)["cohort"]]
    code_pool = external.code_pool([r["question"] for r in earlier_codes], {r["id"] for r in earlier_codes})
    code_pool = sorted(code_pool, key=lambda r: rank("holdout-code-v1", r))
    codes = []
    for item in code_pool:
        if external.check(item.pop("author_reference"), item["tests"]) == "pass":
            codes.append(item)
        if len(codes) == 24:
            break
    if (len(selected), len(codes)) != (64, 24):
        raise ValueError(f"Holdout contains too few deduplicated cases: math={len(selected)}, code={len(codes)}")
    prior = read_json(GUARDS)
    guards = [row for row in prior["fit"] if row["row"]["task"] in ("mbpp_diag", "humaneval")]
    if {g["row"]["task"] for g in guards} != {"mbpp_diag", "humaneval"}:
        raise ValueError("Missing previously verified code completions for anchor preservation")

    def pack(rows, maximum=None):
        records = []
        for row in rows:
            text, normal = prompt(row, settings)
            records.append({"row": row, "input": phase.ids(tok, text), "limit": maximum or normal})
        return records

    meta = {
        "script_sha256": sha(__file__), "counterfactual_protocol_sha256": sha(counter.LOCK),
        "guard_source_sha256": sha(GUARDS), "teacher_receipts": {r: sha(counter.receipt(r)) for r in ROLES[:2]},
        "training_source": {"rev": TRAIN_REVISION, "sha256": TRAIN_SHA, "split": "train"},
        "cohort": {"trace": pack(construction, 352), "develop": old["screen"], "holdout": pack(selected + codes)},
        "guards": guards, "token_cap": TRIAL_TOKEN_CAP,
        "qualification": "Higher raw and nontruncated math than Code, no execution loss, macro above both sources.",
    }
    if LOCK.exists() and read_json(LOCK) != meta:
        raise ValueError("Frozen task-vector cohort changed")
    if not LOCK.exists():
        write_json(LOCK, meta)
    return meta, settings, tok


def receipt(role):
    return counter.receipt(role) if role in ROLES[:2] else ARTIFACTS / role / "fusion.json"


def data_path(stage, role):
    if stage == "develop" and role in ROLES[:2]:
        return counter.WORK / f"screen_{role}.json"
    return WORK / f"{stage}_{role}.json"


def checked_run(stage, role):
    path = data_path(stage, role)
    prior = read_json(path)
    verify(counter.LOCK if stage == "develop" and role in ROLES[:2] else LOCK, prior["lock_sha256"])
    verify(receipt(role), prior["checkpoint_sha256"])
    return prior


@torch.inference_mode()
def run(stage, role, device):
    frozen, settings, tok = plan()
    outfile = data_path(stage, role)
    if outfile.exists():
        raise FileExistsError(outfile)
    torch.cuda.set_device(device)
    if role in ROLES[:2]:
        model = phase.load(role, device)
    else:
        data = read_json(receipt(role))
        verify(LOCK, data["lock_sha256"])
        for shard, digest in data["shards"].items():
            verify(receipt(role).parent / shard, digest)
        model = load_model(receipt(role).parent, device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("The student must physically match the anchor parameter count")
    rows, preflight = counter.generate(model, frozen["cohort"][stage], tok, settings)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(outfile, {"lock_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt(role)),
                         "rows": rows, "preflight": preflight})
    print(stage, role, len(rows), sha(outfile), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=("freeze", *STAGES))
    args.add_argument("role", nargs="?", choices=ROLES)
    args.add_argument("--device", default="cuda:5")
    cmd = args.parse_args()
    if cmd.stage == "freeze":
        plan()
        print("Sealed training and held-out cohorts", sha(LOCK))
    elif cmd.role is None or (cmd.stage == "trace" and cmd.role not in ROLES[:2]):
        args.error("The requested stage and role are incompatible")
    else:
        run(cmd.stage, cmd.role, cmd.device)
