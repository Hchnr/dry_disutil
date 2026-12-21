"""Run the original GSM8K, HumanEval, and public-base utility gates."""

import argparse
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_fixed_late_merge as fixed
from scripts import eval_olmo31_teacher_skew_independent as independent
from scripts import eval_olmo31_topology_formal as formal
from scripts import olmo31_teacher_skew_reciprocal as merge
from scripts import score_olmo31_reciprocal_utility as utility
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

REPORT = merge.REPORT / "formal"
WORK = merge.WORK / "formal"
LOCK = REPORT / "protocol.json"
COMMON = REPORT / "common"
COMMON_LOCK = COMMON / "protocol.json"
ORIGINAL_UTILITY = utility.LOCK
BASES = ("code31", "math31", "fixed_masked")
ROLES = (*BASES, *merge.ROLES)
PRIMARY = merge.ROLES[0]
read = merge.read


def checked():
    p = read(LOCK)
    fixed.sources(p["sources"])
    return p


def freeze():
    if LOCK.exists():
        return checked()
    gate = read(independent.OUT)
    verify(independent.LOCK, gate["protocol_sha256"])
    if not gate["advance"]:
        raise ValueError("The frozen independent advancement gate was not met")
    baseline = fixed.freeze_formal()
    baseline_scores = read(fixed.REPORT / "scores.json")
    verify(fixed.FORMAL, baseline_scores["protocol_sha256"])
    prior = fixed.RAW / "fixed_masked.json"
    verify(prior, baseline_scores["raw_sha256"]["fixed_masked"])
    archive = {role: baseline["archive"][role] for role in BASES[:2]}
    archive["fixed_masked"] = {"path": str(prior), "sha256": sha(prior)}
    tokenizer, identity, cases = formal.prompt_batches(baseline["settings"], baseline["expected_ids"])
    if identity != baseline["prompt_sha256"] or len(cases) != 1483:
        raise ValueError("Original prompts, order, or limits changed")
    files = [Path(__file__), independent.LOCK, independent.OUT, merge.LOCK, fixed.FORMAL,
             fixed.REPORT / "scores.json", Path(formal.__file__), *(Path(a["path"]) for a in archive.values())]
    candidates = {}
    for role in merge.ROLES:
        receipt_path = merge.REPORT / f"{role}.json"
        receipt = read(receipt_path)
        verify(merge.LOCK, receipt["protocol_sha256"])
        folder = Path(receipt["path"])
        if receipt["parameters"] != baseline["parameters"] or receipt["tensors"] != 355:
            raise ValueError("The candidate is not the original full-size OLMo")
        for key in ("config", "tokenizer"):
            verify(folder / f"{key}.json", receipt[f"{key}_sha256"])
            files.append(folder / f"{key}.json")
        native = Tokenizer.from_file(str(folder / "tokenizer.json"))
        if (native.get_vocab() != tokenizer.get_vocab()
                or any(native.encode(text, add_special_tokens=False).ids != ids for _, ids, _, text in cases)):
            raise ValueError(f"Original prompt tokenization changed for {role}")
        candidates[role] = {"receipt_sha256": sha(receipt_path), "weights_sha256": receipt["weights_sha256"],
                            "config_sha256": receipt["config_sha256"]}
        files.append(receipt_path)
    p = {key: baseline[key] for key in ("settings", "expected_ids", "prompt_sha256", "bootstrap", "parameters")}
    p |= {"sources": baseline["sources"] | {str(path): sha(path) for path in files},
          "archive": archive, "candidates": candidates,
          "scope": "Original full 1,319 GSM8K and 164 HumanEval benchmark. One unchanged original batched "
                   "queue per physical model preserves prompt order, native kernels and settings. "
                   "The reused public task set is a project gate, not the independent cohort."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("original full test locked", sha(LOCK), len(cases), flush=True)
    return p


def run(role, device):
    p = freeze()
    with (patch.multiple(formal, LOCK=LOCK, RUN=WORK, freeze=lambda: p),
          patch.object(formal.transfer, "ART", merge.WORK)):
        formal.run(role, f"cuda:{device}")


def report():
    p = checked()
    rows, hashes = {}, {}
    for role in ROLES:
        if role in merge.ROLES:
            raw = WORK / f"{role}.json"
            log = read(raw)
            verify(LOCK, log["protocol_sha256"])
            verify(merge.REPORT / f"{role}.json", log["checkpoint_sha256"])
            records = log["rows"]
        else:
            item = p["archive"][role]
            raw = Path(item["path"])
            verify(raw, item["sha256"])
            records = ([json.loads(text) for text in raw.read_text().splitlines()]
                       if raw.suffix == ".jsonl" else read(raw)["rows"])
        rows[role] = {(x["task"], x["id"]): x for x in records}
        expected = {(task, i) for task, ids in p["expected_ids"].items() for i in ids}
        if len(records) != len(expected) or set(rows[role]) != expected:
            raise ValueError(f"Original formal case coverage changed for {role}")
        hashes[role] = sha(raw)
    all_scores = {}
    teachers = [ROLES.index(r) for r in BASES[:2]]
    for metric in ("raw", "true_eos"):
        data = {task: np.asarray([[bool(rows[r][task, i]["correct"]) and (
                metric == "raw" or task != "gsm8k" or rows[r][task, i]["finish"] == "eos")
                for i in ids] for r in ROLES], dtype=float) for task, ids in p["expected_ids"].items()}
        point, boots = bootstrap(data, *p["bootstrap"])
        means, draws = point["specialty"], boots["specialty"]
        comparisons = {}
        for role in merge.ROLES:
            here = ROLES.index(role)
            comparisons[role] = {ref: paired(means[here] - means[k], draws[here] - draws[k])
                                 for k, ref in enumerate(ROLES) if ref != role}
            comparisons[role]["strongest_source_teacher"] = paired(
                means[here] - means[teachers].max(), draws[here] - draws[teachers].max(axis=0)
            )
        all_scores[metric] = {"counts": {task: dict(zip(ROLES, map(int, vals.sum(axis=1)), strict=True))
                                        for task, vals in data.items()}, "paired": comparisons}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "raw_sha256": hashes, "scores": all_scores})
    print({k: v["counts"] for k, v in all_scores.items()}, flush=True)


def common_protocol():
    if COMMON_LOCK.exists():
        p = read(COMMON_LOCK)
        fixed.sources(p["sources"] | p["reference_outputs"])
        return p
    p = checked()
    baseline = read(ORIGINAL_UTILITY)
    manifest = merge.REPORT / f"{PRIMARY}.json"
    info = read(manifest)
    verify(manifest, p["candidates"][PRIMARY]["receipt_sha256"])
    folder = Path(info["path"])
    verify(folder / "model.safetensors", info["weights_sha256"])
    if sum(r["documents"] for r in baseline["datasets"].values()) != 14256:
        raise ValueError("Original general utility inventory changed")
    files = {name: {"path": str(folder / name), "sha256": info[field]}
             for name, field in (("tokenizer.json", "tokenizer_sha256"), ("config.json", "config_sha256"))}
    for spec in files.values():
        verify(Path(spec["path"]), spec["sha256"])
    paths = (Path(__file__), LOCK, ORIGINAL_UTILITY, manifest, Path(utility.__file__))
    spec = {key: baseline[key] for key in ("datasets", "scorer", "settings", "gate", "reference_outputs")}
    spec |= {"sources": p["sources"] | baseline["sources"] | {str(path): sha(path) for path in paths},
             "model_paths": {PRIMARY: str(folder)}, "frozen_files": {PRIMARY: files},
             "count": info["parameters"], "checkpoint_sha256": info["weights_sha256"],
             "scope": "Original 14,256 paired public-base utility examples using the same exact specialty artifact."}
    COMMON.mkdir(parents=True, exist_ok=True)
    write_json(COMMON_LOCK, spec)
    return spec


def common(stage, device):
    with patch.multiple(utility, REPORT=COMMON, LOCK=COMMON_LOCK, RESULT=WORK / "common", ROLE=PRIMARY,
                        freeze=common_protocol):
        if stage == "common_run":
            utility.evaluate(utility.TASKS, f"cuda:{device}")
        else:
            utility.report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report", "common_run", "common_report"))
    parser.add_argument("role", nargs="?", choices=merge.ROLES)
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "report":
        report()
    elif args.stage == "common_report":
        common(args.stage, None)
    elif args.device is None or (args.stage == "run" and not args.role):
        parser.error("inference requires a device and, for specialty, a frozen role")
    else:
        with Path(f"/tmp/dry_disutil_20261218/cuda{args.device}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == "run":
                run(args.role, args.device)
            else:
                common(args.stage, args.device)
