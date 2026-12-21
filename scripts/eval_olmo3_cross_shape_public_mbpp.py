"""Frozen public MBPP execution panel for real B1 and B4 OLMo readouts."""

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_composed_suffix_public_mbpp as source
from scripts import olmo3_native_margin_fit as exact
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


CROSS = exact.REPORT / "cross_shape"
REPORT = CROSS / "public_mbpp"
WORK = exact.WORK / "cross_shape" / REPORT.name
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
JOINT = REPORT / "joint_registration.json"
COUNTS = REPORT / "paired.json"
SEED = 20261220541
SIZE, CAP, GPU = 32, 768, 2
SHAPES = (4, 1)
CONTROLS = (prior.PARENT, exact.ROLE)
JOINT_ROLE = "joint"
PARAMETERS = 6_933_386_752


def rank(item):
    return hashlib.sha256(f"olmo3-cross-shape-public-mbpp-v1/{SEED}/{item['task_id']}".encode()).digest()


def previous_texts_and_ids(items):
    aliases = {alias for item in items for alias in source.aliases(item["text"])}
    paths = set(Path("configs").glob("*.json"))
    for pattern in ("*protocol.json", "*lock.json", "*registration.json", "*plan.json", "*cohorts.json"):
        paths.update(Path("reports").rglob(pattern))
    paths.update((source.CASES, source.fixed.CASES, source.fixed.held.CASES, source.fixed.held.framing.CASES,
                  source.fixed.held.previous.CASES, source.fixed.reserved.PRIVATE))
    known, blocked, receipts = set(), set(), {}
    for path in sorted(paths):
        if not path.is_file() or CROSS in path.parents:
            continue
        raw = path.read_bytes()
        ids = {int(value) for value in source.ITEM.findall(raw.decode())}
        overlap = {alias for prompt in source.apps.query_strings(json.loads(raw)) for alias in source.aliases(prompt)
                   if alias in aliases}
        if ids or overlap:
            receipts[str(path)] = hashlib.sha256(raw).hexdigest()
            blocked.update(ids)
            known.update(overlap)
    diagnostics = Path("data/diagnostics/mbpp_diag.jsonl")
    receipts[str(diagnostics)] = sha(diagnostics)
    for row in source.apps.jsonl(diagnostics):
        blocked.update(int(value) for value in source.ITEM.findall(row["id"]))
        known.update(source.aliases(row["question"]))
    return blocked, known, receipts


def freeze():
    if LOCK.exists():
        data = prior.pinned(LOCK)
        verify(CASES, data["cases_sha256"])
        return data
    verify(source.mbpp.CORPUS, source.mbpp.DATA_SHA256)
    previous = prior.freeze()
    verified = prior.pinned(exact.VERIFIED)
    if not verified["reload_b4_pass"]:
        raise ValueError("Required exact B4 checkpoint did not pass archived reload")
    exact_receipt = exact.REPORT / f"{exact.ROLE}.json"
    models = {prior.PARENT: previous["models"][prior.PARENT], exact.ROLE: prior.READ(exact_receipt)}
    for spec in models.values():
        if spec["parameters"] != PARAMETERS:
            raise ValueError("Unexpected physical model size")
    vocab = [Path(spec["path"]) / "tokenizer.json" for spec in models.values()]
    if len({sha(path) for path in vocab}) != 1:
        raise ValueError("Physical controls do not use the same tokenizer")
    tok = Tokenizer.from_file(str(vocab[0]))
    corpus = source.apps.jsonl(source.mbpp.CORPUS)
    public = [item for item in corpus if 11 <= item["task_id"] <= 510]
    if len(public) != 500 or len({row["task_id"] for row in public}) != 500:
        raise ValueError("Official MBPP author test inventory changed")
    blocked, known, exclusions = previous_texts_and_ids(public)
    picked, rejects = [], Counter()
    for item in sorted(public, key=rank):
        aliases = source.aliases(item["text"])
        if item["task_id"] in blocked or aliases & known:
            rejects["previous_registered_id_or_normalized_exact_match"] += 1
            continue
        row, reason = source.author_case(item)
        if row is None:
            rejects[reason] += 1
            continue
        ids = tok.encode(row["prompt"], add_special_tokens=False).ids
        if len(ids) > 192:
            rejects["prompt_budget"] += 1
            continue
        picked.append(row | {"id": f"mbpp-test-{item['task_id']}", "input_ids": ids})
        known.update(aliases)
        if len(picked) == SIZE:
            break
    if len(picked) != SIZE:
        raise ValueError(f"Selection exhausted after finding {len(picked)} cases: {rejects}")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    source.fixed.reserved.write_private(CASES, picked)
    pins = (Path(__file__), Path(source.__file__), Path(prior.OLD.__file__), Path(prior.__file__), prior.LOCK,
            exact.VERIFIED, exact_receipt, source.mbpp.CORPUS, *vocab,
            Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"))
    lock = {"pins": {str(path): sha(path) for path in pins}, "source_revision": source.mbpp.REVISION,
            "source_sha256": source.mbpp.DATA_SHA256, "source_split_ids": [11, 510],
            "mbpp_paper": "https://arxiv.org/abs/2108.07732", "seed": SEED, "models": models,
            "gpu": GPU, "cases_sha256": sha(CASES), "cases": [row["id"] for row in picked],
            "cap": CAP, "shapes": list(SHAPES), "stops": previous["stops"], "parameters": PARAMETERS,
            "historical_file_fingerprints": exclusions, "blocked_official_test_ids": sum(11 <= i <= 510 for i in blocked),
            "rejected_before_panel_full": dict(rejects), "assertions": sum(q["tests_n"] for q in picked),
            "scope": "Hash-ranked official author test programs after project case-ID and exact normalized prompt screening. Native cached BF16 SDPA greedy on one GPU, paired strict isolated execution and native EOS in both shapes. No raw outcomes supplied to archive fitting."}
    write_json(LOCK, lock)
    return lock


def register_joint(plan, receipt):
    if JOINT.exists():
        kept = prior.pinned(JOINT)
        if Path(kept["model_receipt"]).resolve() != receipt.resolve():
            raise ValueError("This public panel already has its single registered joint candidate")
        return kept
    if CROSS.resolve() not in receipt.resolve().parents or REPORT.resolve() in receipt.resolve().parents:
        raise ValueError("The joint model must be sealed independently in the archive-only cross-shape work")
    model = prior.READ(receipt)
    if model["parameters"] != PARAMETERS:
        raise ValueError("Candidate changes the fixed physical budget")
    token_path = Path(model["path"]) / "tokenizer.json"
    baseline = Path(plan["models"][prior.PARENT]["path"]) / "tokenizer.json"
    if sha(token_path) != sha(baseline):
        raise ValueError("Candidate tokenizer differs")
    kept = {"pins": {str(path): sha(path) for path in (LOCK, receipt, token_path)}, "model_receipt": str(receipt),
            "model": model, "role": JOINT_ROLE}
    write_json(JOINT, kept)
    return kept


def raw_paths(role, shape):
    return WORK / f"{role}_b{shape}.json", REPORT / f"{role}_b{shape}.json"


def score(plan, roles):
    settings = prior.freeze() | {"models": roles, "stops": plan["stops"], "cap": plan["cap"]}
    prompts = prior.READ(CASES)
    if [row["id"] for row in prompts] != plan["cases"]:
        raise ValueError("Frozen cohort changed")
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        for role in roles:
            registration = JOINT if role == JOINT_ROLE else LOCK
            net, tok = prior.model(settings, role, device)
            if sum(weight.numel() for weight in net.parameters()) != plan["parameters"]:
                raise ValueError("Wrong physical parameter count")
            for shape in plan["shapes"]:
                raw, receipt = raw_paths(role, shape)
                if receipt.exists():
                    old = prior.READ(receipt)
                    verify(raw, old["raw_sha256"])
                    verify(registration, old["registration_sha256"])
                    continue
                since = monotonic()
                print(f"Started sealed score for {role} B{shape}", flush=True)
                rows = prior.OLD.generate(net, tok, prompts, settings | {"batch": shape})
                torch.cuda.synchronize(device)
                if any(row["id"] != case["id"] or (row["finish"] == "eos") != (row["terminal"] in plan["stops"])
                       or (row["finish"] != "eos" and len(row["tokens"]) != plan["cap"])
                       for row, case in zip(rows, prompts, strict=True)):
                    raise ValueError("Output IDs or native completion witness changed")
                common = {"shape": shape, "role": role, "gpu": plan["gpu"], "registration_sha256": sha(registration),
                          "n": len(rows), "inference_wall_seconds": monotonic() - since}
                source.fixed.reserved.write_private(raw, common | {"rows": rows})
                write_json(receipt, common | {"raw_sha256": sha(raw)})
                print(f"Sealed {role} B{shape} in {common['inference_wall_seconds']:.1f}s", flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()


def summarize(plan, no_joint):
    if no_joint == JOINT.exists():
        raise ValueError("Specify whether the independently sealed joint arm exists")
    roles = CONTROLS if no_joint else (*CONTROLS, JOINT_ROLE)
    all_rows, pins = {}, {str(LOCK): sha(LOCK)}
    for role in roles:
        all_rows[role] = {}
        registration = JOINT if role == JOINT_ROLE else LOCK
        for shape in SHAPES:
            raw, file = raw_paths(role, shape)
            receipt = prior.READ(file)
            verify(raw, receipt["raw_sha256"])
            verify(registration, receipt["registration_sha256"])
            rows = prior.READ(raw)["rows"]
            if [row["id"] for row in rows] != plan["cases"]:
                raise ValueError("Scored cohort changed")
            all_rows[role][shape] = rows
            pins[str(file)] = sha(file)
    masks, results = {}, {}
    for role, shapes in all_rows.items():
        b1, b4 = shapes[1], shapes[4]
        masks[role] = np.array([one["strict"] and four["strict"] for one, four in zip(b1, b4, strict=True)])
        row = {"strict_both": int(masks[role].sum()),
               "strict_shape_disagreements": sum(a["strict"] != b["strict"] for a, b in zip(b1, b4, strict=True)),
               "exact_same_actions_and_stop": sum(a["tokens"] == b["tokens"] and a["terminal"] == b["terminal"]
                                                  for a, b in zip(b1, b4, strict=True))}
        for shape, records in shapes.items():
            lengths = [len(q["tokens"]) + int(q["terminal"] is not None) for q in records]
            row[f"b{shape}"] = {"strict": sum(q["strict"] for q in records), "native_eos": sum(q["finish"] == "eos" for q in records),
                                "delivered_tokens": sum(lengths), "prompt_tokens": sum(len(q["input_ids"]) for q in prior.READ(CASES)),
                                "batch_decode_rounds": sum(max(lengths[i:i + shape]) for i in range(0, len(lengths), shape)),
                                "inference_wall_seconds": prior.READ(raw_paths(role, shape)[1])["inference_wall_seconds"]}
        results[role] = row
    rng = np.random.default_rng(SEED)
    indexes = rng.integers(0, SIZE, size=(20_000, SIZE))
    pairs = {}
    for i, after in enumerate(roles):
        for before in roles[:i]:
            difference = masks[after].astype(int) - masks[before].astype(int)
            pairs[f"{after}_vs_{before}"] = {"strict_both_delta_points": float(100 * difference.mean()),
                                             "ci95_points": (100 * np.percentile(difference[indexes].mean(1), [2.5, 97.5])).tolist(),
                                             "wins": int((difference > 0).sum()), "losses": int((difference < 0).sum())}
    write_json(COUNTS, {"pins": pins, "n": SIZE, "gpu": GPU, "results": results, "paired": pairs})
    return COUNTS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "controls", "joint", "compare"))
    parser.add_argument("--joint-receipt", type=Path)
    parser.add_argument("--no-joint", action="store_true")
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(f"Frozen {len(plan['cases'])} public cases, source {plan['source_revision']}")
    elif args.stage == "controls":
        score(plan, plan["models"])
    elif args.stage == "joint":
        if args.joint_receipt is None:
            raise ValueError("Joint scoring requires the independently sealed candidate receipt")
        score(plan, {JOINT_ROLE: register_joint(plan, args.joint_receipt)["model"]})
    else:
        print(summarize(plan, args.no_joint))
